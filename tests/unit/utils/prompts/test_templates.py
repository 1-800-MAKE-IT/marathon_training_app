"""Unit tests for ``marathon_coach.utils.prompts.templates``.

Contract under test
-------------------
``read_template`` (the one shared reader)
    * Drops a UTF-8 byte-order mark (so frontmatter after a BOM is still
      recognised), normalises ``\\r\\n`` to ``\\n``, splits frontmatter and
      reports how many lines the frontmatter occupied.
    * A file that is not UTF-8 raises ``PromptFormatError`` naming it.
    * Names follow Jinja's ``split_template_path``: ``..`` segments, backslash
      separators and drive-like segments never resolve outside the directory,
      and every segment must match its entry's letter case exactly (so Windows
      rejects what Linux rejects); unknown or rejected names, and directories,
      raise ``jinja2.TemplateNotFound``.
``read_root_prompt`` (the one root-prompt rule)
    * Unknown names (including fragments) raise ``PromptNotFoundError``; a root
      without frontmatter or with ``name`` different from the stem raises
      ``PromptFormatError``.
``list_root_prompt_names``
    * Lists top-level ``*.md.j2`` files only (case-sensitive suffix), sorted.
``describe_syntax_error``
    * Names the template and the line in the *file* (frontmatter included).
"""

from pathlib import Path

import pytest
from jinja2 import Environment, TemplateNotFound, TemplateSyntaxError

from marathon_coach.utils.prompts.errors import PromptFormatError, PromptNotFoundError
from marathon_coach.utils.prompts.templates import (
    describe_syntax_error,
    list_root_prompt_names,
    read_root_prompt,
    read_template,
)

# =============================================================================
# Helpers
# =============================================================================

FRONTMATTER = "---\nname: coach\ndescription: Coach.\ninputs: []\n---\n"


def write_bytes(prompts_dir: Path, template_name: str, content: bytes) -> None:
    template_path = prompts_dir / template_name
    template_path.parent.mkdir(parents=True, exist_ok=True)
    template_path.write_bytes(content)


# =============================================================================
# read_template
# =============================================================================


def test_read_template_splits_frontmatter_and_counts_its_lines(tmp_path: Path) -> None:
    write_bytes(tmp_path, "coach.md.j2", (FRONTMATTER + "Body\n").encode("utf-8"))

    template = read_template(tmp_path, "coach.md.j2")

    assert template.template_name == "coach.md.j2"
    assert template.path == tmp_path / "coach.md.j2"
    assert template.metadata is not None
    assert template.metadata.name == "coach"
    assert template.source == FRONTMATTER + "Body\n"
    assert template.body == "Body\n"
    assert template.body_line_offset == 5


def test_read_template_drops_a_byte_order_mark(tmp_path: Path) -> None:
    write_bytes(tmp_path, "coach.md.j2", b"\xef\xbb\xbf" + (FRONTMATTER + "Body\n").encode("utf-8"))

    template = read_template(tmp_path, "coach.md.j2")

    assert template.metadata is not None
    assert template.body == "Body\n"
    assert "\ufeff" not in template.source


def test_read_template_drops_a_byte_order_mark_from_a_plain_fragment(tmp_path: Path) -> None:
    write_bytes(tmp_path, "fragments/piece.md.j2", b"\xef\xbb\xbfpiece\n")

    template = read_template(tmp_path, "fragments/piece.md.j2")

    assert template.metadata is None
    assert template.body == "piece\n"


def test_read_template_normalises_crlf(tmp_path: Path) -> None:
    write_bytes(
        tmp_path, "coach.md.j2", (FRONTMATTER + "Line 1\nLine 2\n").replace("\n", "\r\n").encode()
    )

    template = read_template(tmp_path, "coach.md.j2")

    assert "\r" not in template.source
    assert template.body == "Line 1\nLine 2\n"
    assert template.body_line_offset == 5


def test_read_template_rejects_non_utf8_files(tmp_path: Path) -> None:
    write_bytes(tmp_path, "fragments/latin1.md.j2", "café\n".encode("cp1252"))

    with pytest.raises(PromptFormatError, match=r"fragments/latin1\.md\.j2: not valid UTF-8"):
        read_template(tmp_path, "fragments/latin1.md.j2")


@pytest.mark.parametrize(
    "template_name",
    [
        "missing.md.j2",
        "../outside.md.j2",
        "fragments/../../outside.md.j2",
        "fragments\\piece.md.j2",
        "C:/Windows/win.ini",
        "fragments/Piece.md.j2",
        "Fragments/piece.md.j2",
        "fragments/piece.MD.J2",
        "fragments",
    ],
)
def test_read_template_rejects_unknown_and_escaping_names(
    tmp_path: Path, template_name: str
) -> None:
    prompts_dir = tmp_path / "prompts"
    write_bytes(prompts_dir, "fragments/piece.md.j2", b"piece")
    write_bytes(tmp_path, "outside.md.j2", b"secret")

    with pytest.raises(TemplateNotFound):
        read_template(prompts_dir, template_name)


# =============================================================================
# read_root_prompt and list_root_prompt_names
# =============================================================================


def test_root_prompt_names_are_top_level_templates_only(tmp_path: Path) -> None:
    write_bytes(tmp_path, "beta.md.j2", b"")
    write_bytes(tmp_path, "alpha.md.j2", b"")
    write_bytes(tmp_path, "gamma.MD.J2", b"")  # wrong case: not a template on Linux either
    write_bytes(tmp_path, "fragments/piece.md.j2", b"")
    write_bytes(tmp_path, "notes.txt", b"")

    assert list_root_prompt_names(tmp_path) == ["alpha", "beta"]


def test_read_root_prompt_returns_metadata_and_template(tmp_path: Path) -> None:
    write_bytes(tmp_path, "coach.md.j2", (FRONTMATTER + "Body\n").encode("utf-8"))

    root_prompt = read_root_prompt(tmp_path, "coach")

    assert root_prompt.metadata.name == "coach"
    assert root_prompt.template.body == "Body\n"


@pytest.mark.parametrize("name", ["missing", "piece", "fragments/piece", "../coach"])
def test_read_root_prompt_rejects_unknown_names(tmp_path: Path, name: str) -> None:
    write_bytes(tmp_path, "coach.md.j2", (FRONTMATTER + "Body\n").encode("utf-8"))
    write_bytes(tmp_path, "fragments/piece.md.j2", b"piece")

    with pytest.raises(PromptNotFoundError, match="no prompt named"):
        read_root_prompt(tmp_path, name)


def test_read_root_prompt_requires_frontmatter(tmp_path: Path) -> None:
    write_bytes(tmp_path, "bare.md.j2", b"No frontmatter.\n")

    with pytest.raises(PromptFormatError, match="root prompts must have frontmatter"):
        read_root_prompt(tmp_path, "bare")


def test_read_root_prompt_requires_name_equal_to_stem(tmp_path: Path) -> None:
    write_bytes(tmp_path, "trainer.md.j2", (FRONTMATTER + "Body\n").encode("utf-8"))

    with pytest.raises(PromptFormatError, match="must equal the file stem 'trainer'"):
        read_root_prompt(tmp_path, "trainer")


# =============================================================================
# describe_syntax_error
# =============================================================================


def test_syntax_error_line_is_corrected_for_the_frontmatter(tmp_path: Path) -> None:
    write_bytes(tmp_path, "coach.md.j2", (FRONTMATTER + "Line one\n{% if %}\n").encode("utf-8"))
    template = read_template(tmp_path, "coach.md.j2")

    with pytest.raises(TemplateSyntaxError) as raised:
        Environment().parse(template.body, name=template.template_name)

    assert raised.value.lineno == 2
    assert describe_syntax_error(template, raised.value).startswith("coach.md.j2, line 7: ")
