"""Unit tests for ``marathon_coach.utils.prompts.frontmatter``.

Contract under test
-------------------
* ``split_frontmatter`` returns ``(PromptMetadata, body)`` for a leading
  ``---`` block, with ``\\n`` or ``\\r\\n`` line endings, and ``(None, source)``
  when there is no leading block.
* Opening and closing delimiter lines are equally tolerant of trailing
  spaces/tabs, so a ``--- `` opening line is never silently ignored.
* Blank lines before a ``---`` line raise "frontmatter must start on the first
  line" instead of leaking the block into the prompt as text.
* The body is everything after the closing delimiter, unchanged.
* Every malformed input raises ``PromptFormatError`` (a ``PromptError``):
  unterminated block, invalid YAML, non-mapping YAML, empty block, missing or
  unknown keys, invalid name, invalid / duplicate / keyword inputs.
* Error messages carry the ``origin`` label.
"""

import pytest

from marathon_coach.utils.prompts.errors import PromptError, PromptFormatError
from marathon_coach.utils.prompts.frontmatter import PromptMetadata, split_frontmatter

# =============================================================================
# Valid frontmatter
# =============================================================================

VALID_SOURCE = (
    "---\n"
    "name: coach_system\n"
    "description: System prompt for the coach.\n"
    "inputs: [today, canary_token]\n"
    "---\n"
    "Hello {{ today }}\n"
)


def test_valid_frontmatter_is_parsed_and_stripped_from_the_body() -> None:
    metadata, body = split_frontmatter(VALID_SOURCE)

    assert metadata == PromptMetadata(
        name="coach_system",
        description="System prompt for the coach.",
        inputs=["today", "canary_token"],
    )
    assert body == "Hello {{ today }}\n"


def test_crlf_line_endings_are_accepted() -> None:
    crlf_source = VALID_SOURCE.replace("\n", "\r\n")

    metadata, body = split_frontmatter(crlf_source)

    assert metadata is not None
    assert metadata.name == "coach_system"
    assert metadata.inputs == ["today", "canary_token"]
    assert body == "Hello {{ today }}\r\n"


def test_empty_inputs_list_declares_a_prompt_without_variables() -> None:
    metadata, _body = split_frontmatter("---\nname: plain\ndescription: d\ninputs: []\n---\n")

    assert metadata is not None
    assert metadata.inputs == []


def test_closing_delimiter_may_end_the_file() -> None:
    metadata, body = split_frontmatter("---\nname: plain\ndescription: d\ninputs: []\n---")

    assert metadata is not None
    assert body == ""


def test_closing_delimiter_may_have_trailing_spaces() -> None:
    metadata, body = split_frontmatter("---\nname: plain\ndescription: d\ninputs: []\n---  \nX")

    assert metadata is not None
    assert body == "X"


@pytest.mark.parametrize("opening_line", ["--- ", "---\t", "---  \t"])
def test_opening_delimiter_is_as_tolerant_as_the_closing_one(opening_line: str) -> None:
    source = f"{opening_line}\nname: plain\ndescription: d\ninputs: []\n---\nX"

    metadata, body = split_frontmatter(source)

    assert metadata is not None
    assert metadata.name == "plain"
    assert body == "X"


def test_opening_line_with_trailing_space_and_bad_yaml_is_an_error_not_text() -> None:
    with pytest.raises(PromptFormatError, match="must be a YAML mapping"):
        split_frontmatter("--- \njust text\n---\nX")


@pytest.mark.parametrize(
    "source",
    [
        "\n---\nname: plain\ndescription: d\ninputs: []\n---\nX",
        "\n\n---\nname: plain\ndescription: d\ninputs: []\n---\nX",
        " \t\r\n--- \r\nname: plain\r\ndescription: d\r\ninputs: []\r\n---\r\nX",
        "\n---",
    ],
    ids=["one-blank-line", "two-blank-lines", "whitespace-line-crlf", "delimiter-at-end"],
)
def test_frontmatter_after_blank_lines_is_an_error_not_text(source: str) -> None:
    with pytest.raises(PromptFormatError, match="frontmatter must start on the first line"):
        split_frontmatter(source, origin="fragments/piece.md.j2")


def test_horizontal_rule_after_text_is_still_plain_body() -> None:
    source = "\nIntro\n---\nMore\n"

    assert split_frontmatter(source) == (None, source)


def test_body_keeps_later_horizontal_rules() -> None:
    source = "---\nname: plain\ndescription: d\ninputs: []\n---\nabove\n---\nbelow\n"

    _metadata, body = split_frontmatter(source)

    assert body == "above\n---\nbelow\n"


# =============================================================================
# No frontmatter
# =============================================================================


@pytest.mark.parametrize(
    "source",
    [
        "Just a fragment.\n",
        "",
        "Intro\n---\nname: not_frontmatter\n---\n",
        " ---\nname: indented\n---\n",
    ],
)
def test_source_without_leading_block_is_returned_unchanged(source: str) -> None:
    metadata, body = split_frontmatter(source)

    assert metadata is None
    assert body == source


# =============================================================================
# Error paths
# =============================================================================


@pytest.mark.parametrize(
    ("source", "expected_message_part"),
    [
        pytest.param(
            "---\nname: a\ndescription: d\ninputs: []\n",
            "never closed",
            id="unterminated",
        ),
        pytest.param("---\nname: [unclosed\n---\n", "not valid YAML", id="invalid-yaml"),
        pytest.param("---\n- a\n- b\n---\n", "must be a YAML mapping", id="list-yaml"),
        pytest.param("---\njust text\n---\n", "must be a YAML mapping", id="scalar-yaml"),
        pytest.param("---\n---\nbody", "must be a YAML mapping", id="empty-block"),
        pytest.param("---\nname: a\ninputs: []\n---\n", "description", id="missing-description"),
        pytest.param("---\nname: a\ndescription: d\n---\n", "inputs", id="missing-inputs"),
        pytest.param(
            "---\nname: a\ndescription: d\ninputs: []\nversion: 2\n---\n",
            "version",
            id="unknown-key",
        ),
        pytest.param(
            "---\nname: CoachSystem\ndescription: d\ninputs: []\n---\n",
            "name",
            id="name-not-snake-case",
        ),
        pytest.param(
            "---\nname: a\ndescription: ''\ninputs: []\n---\n",
            "description",
            id="empty-description",
        ),
        pytest.param(
            "---\nname: a\ndescription: d\ninputs: [not-an-identifier]\n---\n",
            "valid Python identifiers",
            id="invalid-input-name",
        ),
        pytest.param(
            "---\nname: a\ndescription: d\ninputs: [class]\n---\n",
            "valid Python identifiers",
            id="keyword-input-name",
        ),
        pytest.param(
            "---\nname: a\ndescription: d\ninputs: [self]\n---\n",
            "reserved by Jinja",
            id="jinja-self-input",
        ),
        pytest.param(
            "---\nname: a\ndescription: d\ninputs: [loop, none]\n---\n",
            "reserved by Jinja",
            id="jinja-loop-and-literal-inputs",
        ),
        pytest.param(
            "---\nname: a\ndescription: d\ninputs: [today, today]\n---\n",
            "unique",
            id="duplicate-input",
        ),
        pytest.param(
            "---\nname: a\ndescription: d\ninputs: [1, 2]\n---\n",
            "inputs",
            id="non-string-inputs",
        ),
    ],
)
def test_malformed_frontmatter_raises_prompt_format_error(
    source: str, expected_message_part: str
) -> None:
    with pytest.raises(PromptFormatError, match=expected_message_part):
        split_frontmatter(source)


def test_error_message_names_the_origin() -> None:
    with pytest.raises(PromptFormatError, match=r"fragments/persona\.md\.j2"):
        split_frontmatter("---\n- a\n---\n", origin="fragments/persona.md.j2")


def test_prompt_format_error_is_a_prompt_error() -> None:
    assert issubclass(PromptFormatError, PromptError)
