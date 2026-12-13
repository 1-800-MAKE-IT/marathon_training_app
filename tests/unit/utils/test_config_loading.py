"""Unit tests for ``marathon_coach.utils.config_loading``.

What is verified
----------------
``deep_merge``
    * nested mappings merge recursively, keeping keys from both sides;
    * scalars, lists and ``None`` in the override replace the base value
      wholesale (lists are not concatenated), including a mapping replacing a
      scalar and vice versa;
    * neither input is mutated, and the result shares no mutable objects with
      the inputs.

``load_yaml_config``
    * a default file is parsed and validated into the requested model;
    * an override file wins over the defaults, merging nested sections and
      replacing lists;
    * empty files count as ``{}``;
    * overriding a key pulled in by a YAML merge key (``<<: *anchor``) is
      legal and is not mistaken for a duplicate;
    * the duplicate check is tag-aware: the integer key ``1`` and the string
      key ``'1'`` coexist;
    * every failure surfaces as ``ConfigError`` naming the offending file and
      chaining the original exception as ``__cause__``: missing default file
      (``FileNotFoundError``), missing override file, unreadable path (a
      directory, ``OSError``), YAML syntax error and undecodable bytes
      (``yaml.YAMLError``), values PyYAML cannot build, whatever exception
      type PyYAML leaks for them (``ValueError``, ``IndexError``,
      ``KeyError``, ``AttributeError``), nesting too deep to parse
      (``RecursionError``), Python-object tags, which prove the loader is the
      safe one (``yaml.constructor.ConstructorError``), duplicate keys at the
      top level, in nested mappings and in override files
      (``yaml.YAMLError``), non-mapping top level, and validation failure
      (whose message lists the failing field locations, names both files when
      an override was used, and chains the ``pydantic.ValidationError``).

All files live in pytest's ``tmp_path``; nothing touches the repository or the
environment. The sample model is a small ``StrictModel`` so unknown keys are
rejected, as they are for every real layer config.
"""

import copy
import textwrap
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import Field, ValidationError

from marathon_coach.utils.config_loading import ConfigError, deep_merge, load_yaml_config
from marathon_coach.utils.schemas.base import StrictModel

# =============================================================================
# Sample configuration model and helpers
# =============================================================================


class DatabaseSection(StrictModel):
    """Nested section used to exercise recursive merging and error locations."""

    path: str
    timeout_seconds: float = 5.0


class SampleConfig(StrictModel):
    """Small stand-in for a layer configuration model."""

    name: str
    retries: int = Field(ge=0)
    tags: list[str] = Field(default_factory=list)
    database: DatabaseSection


class AllDefaultsConfig(StrictModel):
    """A model that validates from an empty mapping."""

    enabled: bool = True


class MergeKeyConfig(StrictModel):
    """Two sections, the second built from the first with a YAML merge key."""

    defaults: dict[str, int]
    child: dict[str, int]


class MixedKeysConfig(StrictModel):
    """A mapping whose keys may be integers or strings."""

    labels: dict[int | str, str]


DEFAULT_YAML = """
    name: coach
    retries: 2
    tags: [alpha, beta]
    database:
      path: data/app.db
      timeout_seconds: 10
"""


def write_yaml(directory: Path, file_name: str, content: str) -> Path:
    """Write dedented YAML text to ``directory / file_name`` and return the path."""

    file_path = directory / file_name
    file_path.write_text(textwrap.dedent(content), encoding="utf-8")
    return file_path


# =============================================================================
# deep_merge
# =============================================================================


def test_deep_merge_merges_nested_mappings_recursively() -> None:
    base = {"server": {"host": "localhost", "port": 8000, "tls": {"enabled": False}}}
    override = {"server": {"port": 9000, "tls": {"certificate": "cert.pem"}}}

    merged = deep_merge(base, override)

    assert merged == {
        "server": {
            "host": "localhost",
            "port": 9000,
            "tls": {"enabled": False, "certificate": "cert.pem"},
        }
    }


def test_deep_merge_keeps_keys_present_on_only_one_side() -> None:
    merged = deep_merge({"only_base": 1, "shared": 2}, {"shared": 3, "only_override": 4})

    assert merged == {"only_base": 1, "shared": 3, "only_override": 4}


def test_deep_merge_replaces_lists_instead_of_concatenating() -> None:
    merged = deep_merge({"tags": ["alpha", "beta"]}, {"tags": ["gamma"]})

    assert merged == {"tags": ["gamma"]}


@pytest.mark.parametrize(
    ("base_value", "override_value"),
    [
        (1, 2),
        ("text", None),
        ({"nested": 1}, "scalar replaces mapping"),
        ("scalar", {"mapping": "replaces scalar"}),
        ({"nested": 1}, ["list replaces mapping"]),
    ],
)
def test_deep_merge_override_value_replaces_unless_both_are_mappings(
    base_value: Any, override_value: Any
) -> None:
    merged = deep_merge({"key": base_value}, {"key": override_value})

    assert merged == {"key": override_value}


def test_deep_merge_does_not_mutate_inputs() -> None:
    base: dict[str, Any] = {"section": {"values": [1, 2], "flag": True}, "name": "base"}
    override: dict[str, Any] = {"section": {"values": [3], "extra": {"deep": 1}}}
    base_before = copy.deepcopy(base)
    override_before = copy.deepcopy(override)

    deep_merge(base, override)

    assert base == base_before
    assert override == override_before


def test_deep_merge_result_shares_no_mutable_objects_with_inputs() -> None:
    base: dict[str, Any] = {"kept": {"values": [1, 2]}, "merged": {"a": 1}}
    override: dict[str, Any] = {"merged": {"b": [3]}, "added": {"values": [4]}}

    merged = deep_merge(base, override)

    # Mutating every nested container of the result must not reach the inputs.
    merged["kept"]["values"].append(99)
    merged["merged"]["b"].append(99)
    merged["added"]["values"].append(99)

    assert base == {"kept": {"values": [1, 2]}, "merged": {"a": 1}}
    assert override == {"merged": {"b": [3]}, "added": {"values": [4]}}


def test_deep_merge_returns_a_new_dict_even_with_empty_override() -> None:
    base = {"name": "base"}

    merged = deep_merge(base, {})

    assert merged == base
    assert merged is not base


# =============================================================================
# load_yaml_config: successful loads
# =============================================================================


def test_load_yaml_config_validates_default_file(tmp_path: Path) -> None:
    default_path = write_yaml(tmp_path, "config.yaml", DEFAULT_YAML)

    configuration = load_yaml_config(SampleConfig, default_path)

    assert configuration == SampleConfig(
        name="coach",
        retries=2,
        tags=["alpha", "beta"],
        database=DatabaseSection(path="data/app.db", timeout_seconds=10),
    )


def test_load_yaml_config_override_takes_precedence(tmp_path: Path) -> None:
    default_path = write_yaml(tmp_path, "config.yaml", DEFAULT_YAML)
    override_path = write_yaml(
        tmp_path,
        "override.yaml",
        """
        retries: 5
        tags: [gamma]
        database:
          timeout_seconds: 1.5
        """,
    )

    configuration = load_yaml_config(SampleConfig, default_path, override_path)

    # Overridden scalars win, the list is replaced, and the untouched nested
    # key (database.path) survives the recursive merge.
    assert configuration.name == "coach"
    assert configuration.retries == 5
    assert configuration.tags == ["gamma"]
    assert configuration.database == DatabaseSection(path="data/app.db", timeout_seconds=1.5)


def test_load_yaml_config_empty_override_keeps_defaults(tmp_path: Path) -> None:
    default_path = write_yaml(tmp_path, "config.yaml", DEFAULT_YAML)
    override_path = write_yaml(tmp_path, "override.yaml", "# nothing overridden yet\n")

    with_override = load_yaml_config(SampleConfig, default_path, override_path)
    without_override = load_yaml_config(SampleConfig, default_path)

    assert with_override == without_override


def test_load_yaml_config_empty_default_file_counts_as_empty_mapping(tmp_path: Path) -> None:
    default_path = write_yaml(tmp_path, "config.yaml", "")

    configuration = load_yaml_config(AllDefaultsConfig, default_path)

    assert configuration == AllDefaultsConfig()


def test_overriding_a_merged_key_is_not_a_duplicate(tmp_path: Path) -> None:
    default_path = write_yaml(
        tmp_path,
        "config.yaml",
        """
        defaults: &defaults
          a: 1
          b: 1
        child:
          <<: *defaults
          b: 2
        """,
    )

    configuration = load_yaml_config(MergeKeyConfig, default_path)

    assert configuration.defaults == {"a": 1, "b": 1}
    assert configuration.child == {"a": 1, "b": 2}


def test_integer_and_string_keys_with_the_same_text_are_not_duplicates(tmp_path: Path) -> None:
    default_path = write_yaml(
        tmp_path,
        "config.yaml",
        """
        labels:
          1: integer key
          '1': string key
        """,
    )

    configuration = load_yaml_config(MixedKeysConfig, default_path)

    assert configuration.labels == {1: "integer key", "1": "string key"}


# =============================================================================
# load_yaml_config: ConfigError paths
# =============================================================================


def test_missing_default_file_raises_config_error(tmp_path: Path) -> None:
    missing_path = tmp_path / "absent.yaml"

    with pytest.raises(ConfigError, match="not found") as error_info:
        load_yaml_config(SampleConfig, missing_path)

    assert str(missing_path) in str(error_info.value)
    assert isinstance(error_info.value.__cause__, FileNotFoundError)


def test_missing_override_file_raises_config_error_naming_override(tmp_path: Path) -> None:
    default_path = write_yaml(tmp_path, "config.yaml", DEFAULT_YAML)
    missing_override_path = tmp_path / "absent_override.yaml"

    with pytest.raises(ConfigError, match="not found") as error_info:
        load_yaml_config(SampleConfig, default_path, missing_override_path)

    assert str(missing_override_path) in str(error_info.value)
    assert isinstance(error_info.value.__cause__, FileNotFoundError)


def test_unreadable_path_raises_config_error(tmp_path: Path) -> None:
    directory_path = tmp_path / "a_directory.yaml"
    directory_path.mkdir()

    with pytest.raises(ConfigError, match="Cannot read") as error_info:
        load_yaml_config(SampleConfig, directory_path)

    assert str(directory_path) in str(error_info.value)
    assert isinstance(error_info.value.__cause__, OSError)


def test_yaml_syntax_error_raises_config_error(tmp_path: Path) -> None:
    broken_path = write_yaml(tmp_path, "broken.yaml", "name: [unclosed\nretries: 1\n")

    with pytest.raises(ConfigError, match="Invalid YAML") as error_info:
        load_yaml_config(SampleConfig, broken_path)

    assert str(broken_path) in str(error_info.value)
    assert isinstance(error_info.value.__cause__, yaml.YAMLError)


def test_undecodable_bytes_raise_config_error(tmp_path: Path) -> None:
    binary_path = tmp_path / "binary.yaml"
    binary_path.write_bytes(b"name: \xff\xfe\xfa\n")

    with pytest.raises(ConfigError, match="Invalid YAML") as error_info:
        load_yaml_config(SampleConfig, binary_path)

    assert str(binary_path) in str(error_info.value)
    assert isinstance(error_info.value.__cause__, yaml.YAMLError)


@pytest.mark.parametrize(
    ("content", "cause_type"),
    [
        ("race_date: 2026-13-45\n", ValueError),
        ("start: 2026-01-01 25:61:00\n", ValueError),
        ("retries: !!int abc\n", ValueError),
        ("retries: !!float abc\n", ValueError),
        ("retries: !!int ''\n", IndexError),
        ("ratio: !!float ''\n", IndexError),
        ("enabled: !!bool maybe\n", KeyError),
        ("race_day: !!timestamp tomorrow\n", AttributeError),
        ("deep: " + "[" * 5000 + "]" * 5000 + "\n", RecursionError),
    ],
)
def test_any_failure_while_parsing_raises_config_error(
    tmp_path: Path, content: str, cause_type: type[BaseException]
) -> None:
    file_path = write_yaml(tmp_path, "config.yaml", content)

    with pytest.raises(ConfigError, match="Invalid YAML") as error_info:
        load_yaml_config(SampleConfig, file_path)

    message = str(error_info.value)
    assert str(file_path) in message
    assert cause_type.__name__ in message
    assert type(error_info.value.__cause__) is cause_type


@pytest.mark.parametrize(
    "content",
    [
        # Harmless payloads: under an unsafe loader these would build Python
        # objects (call len, import a function) instead of failing to parse.
        "value: !!python/object/apply:builtins.len [[1, 2]]\n",
        "value: !!python/name:builtins.len\n",
    ],
)
def test_python_object_tags_are_rejected_by_the_safe_loader(tmp_path: Path, content: str) -> None:
    file_path = write_yaml(tmp_path, "config.yaml", content)

    # Asserting "Invalid YAML" (not just ConfigError) matters: with an unsafe
    # loader the object would be built and only fail later, at validation.
    with pytest.raises(ConfigError, match="Invalid YAML") as error_info:
        load_yaml_config(SampleConfig, file_path)

    assert isinstance(error_info.value.__cause__, yaml.constructor.ConstructorError)


@pytest.mark.parametrize(
    ("content", "duplicated_key"),
    [
        ("name: coach\nretries: 1\nretries: 5\n", "retries"),
        ("database:\n  path: a.db\n  path: b.db\n", "path"),
        ("database:\n  path: a.db\ndatabase:\n  path: b.db\n", "database"),
        ("tags:\n  - {alpha: 1, alpha: 2}\n", "alpha"),
    ],
)
def test_duplicate_key_raises_config_error(
    tmp_path: Path, content: str, duplicated_key: str
) -> None:
    file_path = write_yaml(tmp_path, "config.yaml", content)

    with pytest.raises(ConfigError, match="duplicate key") as error_info:
        load_yaml_config(SampleConfig, file_path)

    message = str(error_info.value)
    assert str(file_path) in message
    assert repr(duplicated_key) in message
    assert isinstance(error_info.value.__cause__, yaml.YAMLError)


def test_duplicate_key_in_override_file_raises_config_error(tmp_path: Path) -> None:
    default_path = write_yaml(tmp_path, "config.yaml", DEFAULT_YAML)
    override_path = write_yaml(tmp_path, "override.yaml", "retries: 1\nretries: 5\n")

    with pytest.raises(ConfigError, match="duplicate key") as error_info:
        load_yaml_config(SampleConfig, default_path, override_path)

    assert str(override_path) in str(error_info.value)


@pytest.mark.parametrize(
    ("content", "type_name"),
    [
        ("- one\n- two\n", "list"),
        ("just a string\n", "str"),
        ("42\n", "int"),
    ],
)
def test_non_mapping_top_level_raises_config_error(
    tmp_path: Path, content: str, type_name: str
) -> None:
    file_path = write_yaml(tmp_path, "config.yaml", content)

    with pytest.raises(ConfigError, match="mapping") as error_info:
        load_yaml_config(SampleConfig, file_path)

    message = str(error_info.value)
    assert str(file_path) in message
    assert type_name in message


def test_validation_failure_raises_config_error_listing_fields(tmp_path: Path) -> None:
    default_path = write_yaml(
        tmp_path,
        "config.yaml",
        """
        name: coach
        retries: -1
        database:
          timeout_seconds: fast
        """,
    )

    with pytest.raises(ConfigError) as error_info:
        load_yaml_config(SampleConfig, default_path)

    message = str(error_info.value)
    assert str(default_path) in message
    assert "SampleConfig" in message
    assert "3 validation errors" in message
    assert "retries:" in message
    assert "database.path:" in message
    assert "database.timeout_seconds:" in message
    assert isinstance(error_info.value.__cause__, ValidationError)


def test_unknown_key_is_rejected_by_strict_model(tmp_path: Path) -> None:
    default_path = write_yaml(tmp_path, "config.yaml", DEFAULT_YAML + "    typo_key: 1\n")

    with pytest.raises(ConfigError, match="typo_key"):
        load_yaml_config(SampleConfig, default_path)


def test_validation_failure_with_override_names_both_files(tmp_path: Path) -> None:
    default_path = write_yaml(tmp_path, "config.yaml", DEFAULT_YAML)
    override_path = write_yaml(tmp_path, "override.yaml", "retries: many\n")

    with pytest.raises(ConfigError, match="1 validation error\n") as error_info:
        load_yaml_config(SampleConfig, default_path, override_path)

    message = str(error_info.value)
    assert str(default_path) in message
    assert str(override_path) in message
    assert "retries:" in message
