"""Load a layer's packaged YAML configuration into a validated pydantic model.

Every layer (backend, frontend, evals) ships a ``config.yaml`` with defaults for
all of its configurables and describes its shape with a pydantic model. This
module is the single, generic bridge between the two. It knows nothing about
any particular layer.

Contract
--------
``ConfigError``
    Raised for every configuration problem this module detects. The message
    always names the offending file(s) and summarises the problem in plain
    English; for validation failures it lists each pydantic error as
    ``<dotted.field.location>: <message>``. The original exception (OS error,
    YAML error, value error from building a YAML value, or
    ``pydantic.ValidationError``) is chained as ``__cause__``.

``deep_merge(base, override) -> dict[str, Any]``
    Pure function. Returns a *new* dictionary holding ``base`` with
    ``override`` laid on top:

    * a key present in both, whose values are both mappings, is merged
      recursively;
    * any other value in ``override`` (scalar, list, ``None``, or a mapping
      replacing a non-mapping) replaces the value in ``base`` wholesale; lists
      are never concatenated;
    * keys only in ``base`` or only in ``override`` are kept.

    Neither input is ever mutated, and the result shares no mutable objects
    with the inputs (values are deep-copied), so callers may freely modify it.

``load_yaml_config(model, default_path, override_path=None) -> model instance``
    1. Parses ``default_path`` with PyYAML's safe loader, extended to reject
       duplicate keys (see below).
    2. If ``override_path`` is given, parses it the same way and deep-merges
       it on top of the defaults (override wins).
    3. Validates the merged mapping with ``model.model_validate`` and returns
       the instance.

    Per file: an empty file (or one holding only comments) counts as ``{}``;
    any other top-level value must be a mapping.

    Duplicate keys: a key written twice in the same mapping, at any nesting
    level, is an error (the YAML spec requires unique keys; plain PyYAML
    silently keeps the last one, which hides copy-paste and merge mistakes).
    Keys are compared as written, after tag resolution, so ``retries`` twice
    is caught; differently spelled keys that build the same value (``1`` and
    ``0x1``) are not. Overriding a key pulled in by a YAML merge key
    (``<<: *defaults``) is legal and still works.

    Raises ``ConfigError`` when a file is missing or unreadable, cannot be
    parsed (syntax error, undecodable text, duplicate key, a value PyYAML
    cannot build such as the date ``2026-13-45``, ``!!int abc`` or
    ``!!bool maybe``, a Python-object tag, or nesting too deep to parse; in
    short, *any* exception raised while PyYAML loads the file), has a
    non-mapping top level, or when the merged data fails validation.

What this module deliberately does not do
-----------------------------------------
* It never reads environment variables or secrets. Credentials do not belong
  in YAML; the caller (for example a layer's ``settings.py``) combines the
  validated config with secrets from the environment itself.
* It does not cache, search for files, or guess paths: callers pass explicit
  ``Path`` objects (typically the packaged ``config.yaml`` next to their code).
* It never uses PyYAML's full or unsafe loaders: only plain data types are
  accepted, so a config file can never instantiate arbitrary Python objects.
"""

import copy
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ValidationError
from yaml.composer import ComposerError
from yaml.nodes import MappingNode, ScalarNode

# =============================================================================
# Errors
# =============================================================================


class ConfigError(Exception):
    """A configuration file could not be read, parsed or validated.

    The message names the file(s) involved and summarises the problem; the
    underlying exception, if any, is available as ``__cause__``.
    """


# =============================================================================
# Merging
# =============================================================================


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Return a new dict with ``override`` recursively merged on top of ``base``.

    Mappings present on both sides merge key by key; every other override
    value replaces the base value. Inputs are never mutated.
    """

    # Deep-copy so the result never aliases mutable objects held by the inputs:
    # a caller editing the merged config must not silently edit the defaults.
    merged: dict[str, Any] = copy.deepcopy(dict(base))

    for key, override_value in override.items():
        base_value = base.get(key)

        # Only a mapping laid over a mapping merges; anything else replaces.
        if isinstance(base_value, Mapping) and isinstance(override_value, Mapping):
            merged[key] = deep_merge(base_value, override_value)
        else:
            merged[key] = copy.deepcopy(override_value)

    return merged


# =============================================================================
# Loading
# =============================================================================


def load_yaml_config[ConfigModelT: BaseModel](
    model: type[ConfigModelT],
    default_path: Path,
    override_path: Path | None = None,
) -> ConfigModelT:
    """Read the default YAML, merge the optional override, and validate with ``model``.

    Raises:
        ConfigError: a file is missing or unreadable, is not valid YAML, does
            not hold a mapping at the top level, or the merged data does not
            validate against ``model``.
    """

    merged_data = _read_yaml_mapping(default_path)

    if override_path is not None:
        override_data = _read_yaml_mapping(override_path)
        merged_data = deep_merge(merged_data, override_data)

    try:
        return model.model_validate(merged_data)

    except ValidationError as validation_error:
        source_description = _describe_sources(default_path, override_path)
        error_summary = _summarise_validation_error(validation_error)

        raise ConfigError(
            f"Invalid configuration in {source_description} for {model.__name__}: {error_summary}"
        ) from validation_error


# =============================================================================
# YAML parsing with duplicate-key rejection
# =============================================================================


class _UniqueKeySafeLoader(yaml.SafeLoader):
    """PyYAML's safe loader, plus rejection of keys repeated within one mapping."""

    # The check runs when the mapping node is *composed*, not when it is
    # constructed: at construction time PyYAML resolves ``<<`` merge keys by
    # splicing merged pairs into the nodes in place, so a later check could
    # mistake a legal "override a merged key" for a duplicate. PyYAML's own
    # composer carries this same check, commented out.
    #
    # ``anchor`` is the anchor name (``str | None``); it is typed ``Any``
    # because the PyYAML stubs mis-declare it and an override must accept at
    # least what the stubbed base method accepts.
    def compose_mapping_node(self, anchor: Any) -> MappingNode:
        mapping_node = super().compose_mapping_node(anchor)
        _reject_duplicate_keys(mapping_node)
        return mapping_node


def _reject_duplicate_keys(mapping_node: MappingNode) -> None:
    """Raise ``ComposerError`` if two scalar keys of the mapping are written identically."""

    seen_keys: set[tuple[str, str]] = set()

    for key_node, _value_node in mapping_node.value:
        # Non-scalar keys (sequences, mappings) are rejected later by PyYAML
        # itself as unhashable, so only scalar keys need comparing here.
        if not isinstance(key_node, ScalarNode):
            continue

        # Compare the resolved tag too, so the string "1" and the integer 1
        # remain different keys, exactly as they are once constructed.
        key_identity = (key_node.tag, key_node.value)

        if key_identity in seen_keys:
            raise ComposerError(
                "while composing a mapping",
                mapping_node.start_mark,
                f"found duplicate key {key_node.value!r}",
                key_node.start_mark,
            )

        seen_keys.add(key_identity)


def _read_yaml_mapping(path: Path) -> dict[str, Any]:
    """Parse one YAML file and return its top-level mapping (``{}`` if empty)."""

    # Read raw bytes and let PyYAML decode them: it detects UTF-8/UTF-16 BOMs
    # and reports undecodable text as a YAMLError, so encoding problems land
    # in the same "invalid YAML" branch as syntax errors.
    try:
        raw_content = path.read_bytes()

    except FileNotFoundError as missing_error:
        raise ConfigError(f"Configuration file not found: {path}") from missing_error

    except OSError as read_error:
        raise ConfigError(f"Cannot read configuration file {path}: {read_error}") from read_error

    # A deliberately broad catch at this parsing boundary. The try block holds
    # nothing but the PyYAML call, and PyYAML does not confine itself to
    # YAMLError: its constructors use stdlib conversions and lookups that leak
    # ValueError (2026-13-45), IndexError (``!!int ''``), KeyError
    # (``!!bool maybe``), AttributeError (``!!timestamp tomorrow``), and deep
    # nesting raises RecursionError. Every one of them means "this file cannot
    # be parsed", and enumerating types would miss the next one, so they all
    # become the same ConfigError, with the original chained for diagnosis.
    try:
        parsed_content = yaml.load(raw_content, Loader=_UniqueKeySafeLoader)

    except Exception as parse_error:
        # The type name matters: str(KeyError("maybe")) is just "'maybe'".
        raise ConfigError(
            f"Invalid YAML in configuration file {path}: "
            f"{type(parse_error).__name__}: {parse_error}"
        ) from parse_error

    # An empty document (or one holding only comments) parses to None; treat
    # it as "no settings" so a placeholder override file is valid.
    if parsed_content is None:
        return {}

    if not isinstance(parsed_content, dict):
        raise ConfigError(
            f"Configuration file {path} must contain a mapping at the top level, "
            f"got {type(parsed_content).__name__}"
        )

    return parsed_content


# =============================================================================
# Error message helpers
# =============================================================================


def _describe_sources(default_path: Path, override_path: Path | None) -> str:
    """Name the file(s) whose merged content was validated."""

    if override_path is None:
        return str(default_path)

    return f"{default_path} (with override {override_path})"


def _summarise_validation_error(validation_error: ValidationError) -> str:
    """Render pydantic errors as one readable ``location: message`` line each."""

    error_lines: list[str] = []

    for error in validation_error.errors(include_url=False):
        location = ".".join(str(part) for part in error["loc"]) or "<top level>"
        error_lines.append(f"  - {location}: {error['msg']}")

    error_count = validation_error.error_count()
    plural_suffix = "" if error_count == 1 else "s"

    return f"{error_count} validation error{plural_suffix}\n" + "\n".join(error_lines)
