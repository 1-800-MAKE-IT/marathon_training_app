"""On-disk layout of a prompts directory and the ONE way template files are read.

Both the renderer (``library.py``) and the versioning tools (``versioning.py``)
go through this module, so whatever records also renders: the same path rules,
the same decoding, the same frontmatter handling and the same root-prompt rule.

Layout
------
* ``<prompts_dir>/<name>.md.j2``       root prompts (top level only).
* ``<prompts_dir>/fragments/*.md.j2``  reusable fragments, by convention (any
                                       include path under ``prompts_dir`` works).

``PROMPTS_DIRECTORY_NAME``, ``PROMPT_FILE_SUFFIX``
    The directory name the versioning tools discover, and the template suffix.

``list_root_prompt_names(prompts_dir) -> list[str]``
    Sorted names (file name minus ``.md.j2``) of the top-level template files.

Reading templates
-----------------
``TemplateSource``  (frozen dataclass)
    ``template_name`` (the Jinja name, e.g. ``"fragments/persona.md.j2"``),
    ``path``, ``source`` (full text), ``metadata`` (``PromptMetadata | None``),
    ``body`` (``source`` minus frontmatter) and ``body_line_offset`` (how many
    lines the frontmatter occupied, to map Jinja line numbers back to the file).

``read_template(prompts_dir, template_name) -> TemplateSource``
    * Resolves ``template_name`` with Jinja's own ``split_template_path``, the
      rule ``FileSystemLoader`` uses: ``/``-separated segments; ``..`` segments
      and (on Windows) backslashes are rejected.
    * Every segment must match an existing entry's name *exactly*, letter case
      included, so a case-insensitive file system (Windows) rejects what Linux
      (CI, deployment) rejects.
    * Decodes UTF-8, dropping a leading byte-order mark, and normalises
      ``\\r\\n`` to ``\\n``, so Windows and Linux checkouts read identically.
    * Splits the frontmatter with ``split_frontmatter``.
    * Raises ``jinja2.TemplateNotFound`` when the name is rejected or the file
      does not exist (Jinja loaders must raise exactly this), and
      ``PromptFormatError`` naming the template when the file is not valid
      UTF-8 or its frontmatter is malformed.

Root prompts
------------
``RootPrompt``  (frozen dataclass): ``metadata`` (guaranteed) and ``template``.

``read_root_prompt(prompts_dir, name) -> RootPrompt``
    The single root-prompt rule:

    * ``name`` must be listed by ``list_root_prompt_names``, else
      ``PromptNotFoundError``;
    * the file must have frontmatter, else ``PromptFormatError``;
    * the frontmatter ``name`` must equal the file stem, else
      ``PromptFormatError``.

Error messages
--------------
``describe_syntax_error(template, exception) -> str``
    ``"<template name>, line <N>: <message>"`` where ``N`` is the line in the
    *file* (Jinja only sees the body, so its line number is shifted back by
    ``body_line_offset``).

What this module deliberately does not do
-----------------------------------------
* No rendering, no fingerprints, no manifests.
* No caching: every call reads the file again (prompts are small).
"""

from dataclasses import dataclass
from pathlib import Path

from jinja2 import TemplateNotFound, TemplateSyntaxError
from jinja2.loaders import split_template_path

from marathon_coach.utils.prompts.errors import PromptFormatError, PromptNotFoundError
from marathon_coach.utils.prompts.frontmatter import PromptMetadata, split_frontmatter

# =============================================================================
# Layout
# =============================================================================

PROMPTS_DIRECTORY_NAME = "prompts"
PROMPT_FILE_SUFFIX = ".md.j2"


def list_root_prompt_names(prompts_dir: Path) -> list[str]:
    """Return the sorted names of the top-level ``*.md.j2`` templates in ``prompts_dir``."""
    # Case-sensitive on every platform, so Windows lists what Linux lists.
    root_prompt_files = [
        template_path
        for template_path in prompts_dir.glob(f"*{PROMPT_FILE_SUFFIX}", case_sensitive=True)
        if template_path.is_file()
    ]
    return sorted(
        template_path.name.removesuffix(PROMPT_FILE_SUFFIX) for template_path in root_prompt_files
    )


# =============================================================================
# Reading templates
# =============================================================================


@dataclass(frozen=True, slots=True)
class TemplateSource:
    """A template file, decoded and split into frontmatter and Jinja body."""

    template_name: str
    path: Path
    source: str
    metadata: PromptMetadata | None
    body: str
    body_line_offset: int


def _resolve_case_exactly(prompts_dir: Path, template_name: str) -> Path:
    """Resolve a Jinja template name to a file, matching every segment's letter case.

    ``split_template_path`` (Jinja's own rule) rejects ".." segments and, on
    Windows, backslashes. Each remaining segment must then be the exact name of
    an entry in its parent directory: a case-insensitive file system (Windows,
    macOS) would otherwise accept ``Persona.md.j2`` for ``persona.md.j2``, and
    the same prompt would fail on Linux. Joining only real entry names also
    means a segment such as "C:" can never act as a drive and escape.
    """
    current_path = prompts_dir

    for segment in split_template_path(template_name):
        if not current_path.is_dir():
            raise TemplateNotFound(template_name)

        entry_names = {child.name for child in current_path.iterdir()}
        if segment not in entry_names:
            raise TemplateNotFound(template_name)

        current_path = current_path / segment

    if not current_path.is_file():
        raise TemplateNotFound(template_name)

    return current_path


def read_template(prompts_dir: Path, template_name: str) -> TemplateSource:
    """Read the template called ``template_name`` (a Jinja name) from ``prompts_dir``."""

    path = _resolve_case_exactly(prompts_dir, template_name)

    # ----- Decode: UTF-8 without BOM, LF line endings -----
    try:
        decoded_text = path.read_bytes().decode("utf-8-sig")
    except UnicodeDecodeError as exception:
        raise PromptFormatError(
            f"{template_name}: not valid UTF-8 "
            f"({exception.reason} at byte {exception.start}); save the file as UTF-8"
        ) from exception
    source = decoded_text.replace("\r\n", "\n")

    # ----- Split the frontmatter -----
    metadata, body = split_frontmatter(source, origin=template_name)
    frontmatter_text = source[: len(source) - len(body)]

    return TemplateSource(
        template_name=template_name,
        path=path,
        source=source,
        metadata=metadata,
        body=body,
        body_line_offset=frontmatter_text.count("\n"),
    )


# =============================================================================
# Root prompts
# =============================================================================


@dataclass(frozen=True, slots=True)
class RootPrompt:
    """A root prompt whose frontmatter is present and matches its file stem."""

    metadata: PromptMetadata
    template: TemplateSource


def read_root_prompt(prompts_dir: Path, name: str) -> RootPrompt:
    """Read root prompt ``name`` and enforce the root-prompt rule."""
    available_names = list_root_prompt_names(prompts_dir)
    if name not in available_names:
        raise PromptNotFoundError(
            f"no prompt named '{name}' in {prompts_dir}; available prompts: {available_names}"
        )

    template_name = f"{name}{PROMPT_FILE_SUFFIX}"
    template = read_template(prompts_dir, template_name)

    if template.metadata is None:
        raise PromptFormatError(f"{template_name}: root prompts must have frontmatter")

    if template.metadata.name != name:
        raise PromptFormatError(
            f"{template_name}: frontmatter name '{template.metadata.name}' "
            f"must equal the file stem '{name}'"
        )

    return RootPrompt(metadata=template.metadata, template=template)


# =============================================================================
# Error messages
# =============================================================================


def describe_syntax_error(template: TemplateSource, exception: TemplateSyntaxError) -> str:
    """Describe a Jinja syntax error with the template name and the line in the file."""
    file_line_number = exception.lineno + template.body_line_offset
    return f"{template.template_name}, line {file_line_number}: {exception.message}"
