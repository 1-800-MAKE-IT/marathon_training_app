"""Unit tests for ``marathon_coach.utils.prompts.library``.

Contract under test
-------------------
* ``render`` produces the template text with frontmatter stripped from the root
  prompt *and* from every included fragment, keeping trailing newlines. BOMs,
  ``--- `` opening lines and CRLF files never leak metadata or ``\\ufeff``.
* An input may be called ``name`` (``render``'s own parameters are
  positional-only); ``self`` is rejected because Jinja shadows it, and an
  undeclared ``self=`` keyword is a ``PromptRenderError``, not a crash.
* Variables must exactly match the declared ``inputs``: missing or extra keys
  raise ``PromptRenderError`` naming them; an undeclared variable used by the
  body raises ``PromptRenderError`` (``StrictUndefined``), and so does any other
  exception raised while rendering (division by zero, failing filter, a
  variable whose ``__str__`` raises).
* Unknown prompts (including fragments and path tricks) raise
  ``PromptNotFoundError``; a root prompt without frontmatter or whose
  frontmatter ``name`` differs from the file stem raises ``PromptFormatError``.
* Missing, backslash or escaping includes, include cycles, non-UTF-8 files and
  syntax errors (reported with template name and file line) raise
  ``PromptFormatError``.
* Version details: ``<name>@v<N>`` when recorded and unchanged, ``+dirty`` when
  edited since recording (version/fingerprint still from the manifest), and
  ``<name>@unrecorded`` (version 0, current fingerprint) when absent.
* ``list_prompts`` returns validated metadata of root prompts only, by name.

Every test builds its own prompts directory under ``tmp_path``.
"""

from datetime import UTC, datetime
from pathlib import Path

import pytest

from marathon_coach.utils.prompts.frontmatter import PromptMetadata
from marathon_coach.utils.prompts.library import (
    PromptError,
    PromptFormatError,
    PromptLibrary,
    PromptNotFoundError,
    PromptRenderError,
)
from marathon_coach.utils.prompts.versioning import compute_fingerprint, record_versions

# =============================================================================
# Fixtures and helpers
# =============================================================================

FIXED_TIME = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)


def fixed_clock() -> datetime:
    return FIXED_TIME


def write_template(prompts_dir: Path, template_name: str, content: str) -> None:
    """Write ``content`` to ``prompts_dir/template_name`` with LF line endings."""
    template_path = prompts_dir / template_name
    template_path.parent.mkdir(parents=True, exist_ok=True)
    template_path.write_text(content, encoding="utf-8", newline="\n")


def frontmatter(name: str, inputs: str = "[]", description: str = "Test prompt.") -> str:
    return f"---\nname: {name}\ndescription: {description}\ninputs: {inputs}\n---\n"


@pytest.fixture
def prompts_dir(tmp_path: Path) -> Path:
    """A prompts directory with a greeting prompt that includes a persona fragment."""
    directory = tmp_path / "prompts"
    write_template(
        directory,
        "fragments/persona.md.j2",
        "---\nname: persona\ndescription: Shared persona.\ninputs: []\n---\nYou are a coach.\n",
    )
    write_template(
        directory,
        "greeting.md.j2",
        frontmatter("greeting", inputs="[athlete]")
        + '{% include "fragments/persona.md.j2" %}Hello {{ athlete }}!\n',
    )
    return directory


# =============================================================================
# Rendering
# =============================================================================


def test_render_strips_frontmatter_from_root_and_fragments(prompts_dir: Path) -> None:
    rendered = PromptLibrary(prompts_dir).render("greeting", athlete="Ada")

    assert rendered.name == "greeting"
    assert rendered.text == "You are a coach.\nHello Ada!\n"
    assert "description" not in rendered.text
    assert "---" not in rendered.text


def test_fragment_without_frontmatter_is_included_verbatim(tmp_path: Path) -> None:
    prompts_dir = tmp_path / "prompts"
    write_template(prompts_dir, "fragments/rules.md.j2", "# Rules\n- Be kind.\n")
    write_template(
        prompts_dir,
        "coach.md.j2",
        frontmatter("coach") + 'Intro\n{% include "fragments/rules.md.j2" %}',
    )

    rendered = PromptLibrary(prompts_dir).render("coach")

    assert rendered.text == "Intro\n# Rules\n- Be kind.\n"


def test_render_keeps_whitespace_exactly(tmp_path: Path) -> None:
    prompts_dir = tmp_path / "prompts"
    write_template(prompts_dir, "spaced.md.j2", frontmatter("spaced") + "\n  indented\n\n")

    rendered = PromptLibrary(prompts_dir).render("spaced")

    assert rendered.text == "\n  indented\n\n"


def test_render_does_not_autoescape(tmp_path: Path) -> None:
    prompts_dir = tmp_path / "prompts"
    write_template(
        prompts_dir, "raw.md.j2", frontmatter("raw", inputs="[snippet]") + "{{ snippet }}"
    )

    rendered = PromptLibrary(prompts_dir).render("raw", snippet="<b>&</b>")

    assert rendered.text == "<b>&</b>"


def test_an_input_may_be_called_name(tmp_path: Path) -> None:
    prompts_dir = tmp_path / "prompts"
    write_template(prompts_dir, "named.md.j2", frontmatter("named", inputs="[name]") + "{{ name }}")

    rendered = PromptLibrary(prompts_dir).render("named", name="Ada")

    assert rendered.text == "Ada"


def test_an_input_called_self_is_rejected_because_jinja_shadows_it(tmp_path: Path) -> None:
    prompts_dir = tmp_path / "prompts"
    write_template(prompts_dir, "own.md.j2", frontmatter("own", inputs="[self]") + "{{ self }}")

    with pytest.raises(PromptFormatError, match="reserved by Jinja"):
        PromptLibrary(prompts_dir).render("own", self="Me")


def test_an_undeclared_self_keyword_is_a_render_error_not_a_crash(prompts_dir: Path) -> None:
    with pytest.raises(PromptRenderError, match=r"unexpected inputs \['self'\]"):
        PromptLibrary(prompts_dir).render("greeting", athlete="Ada", self="Me")


@pytest.mark.parametrize(
    "fragment_bytes",
    [
        pytest.param(
            b"\xef\xbb\xbf---\nname: f\ndescription: d\ninputs: []\n---\nfrag\n", id="bom"
        ),
        pytest.param(b"--- \nname: f\ndescription: d\ninputs: []\n---\nfrag\n", id="open-space"),
        pytest.param(
            b"---\r\nname: f\r\ndescription: d\r\ninputs: []\r\n---\r\nfrag\r\n", id="crlf"
        ),
        pytest.param(b"\xef\xbb\xbffrag\n", id="bom-no-frontmatter"),
    ],
)
def test_fragment_encoding_variants_never_leak_into_the_text(
    tmp_path: Path, fragment_bytes: bytes
) -> None:
    prompts_dir = tmp_path / "prompts"
    (prompts_dir / "fragments").mkdir(parents=True)
    (prompts_dir / "fragments" / "piece.md.j2").write_bytes(fragment_bytes)
    write_template(
        prompts_dir, "coach.md.j2", frontmatter("coach") + 'X{% include "fragments/piece.md.j2" %}'
    )

    rendered = PromptLibrary(prompts_dir).render("coach")

    assert rendered.text == "Xfrag\n"


# =============================================================================
# Variable validation
# =============================================================================


def test_missing_variables_are_named(prompts_dir: Path) -> None:
    with pytest.raises(PromptRenderError, match=r"missing inputs \['athlete'\]"):
        PromptLibrary(prompts_dir).render("greeting")


def test_extra_variables_are_named(prompts_dir: Path) -> None:
    with pytest.raises(PromptRenderError, match=r"unexpected inputs \['mood'\]"):
        PromptLibrary(prompts_dir).render("greeting", athlete="Ada", mood="happy")


def test_missing_and_extra_variables_are_reported_together(prompts_dir: Path) -> None:
    with pytest.raises(PromptRenderError) as raised:
        PromptLibrary(prompts_dir).render("greeting", mood="happy")

    assert "missing inputs ['athlete']" in str(raised.value)
    assert "unexpected inputs ['mood']" in str(raised.value)


def test_undeclared_variable_used_by_template_fails_with_strict_undefined(tmp_path: Path) -> None:
    prompts_dir = tmp_path / "prompts"
    write_template(
        prompts_dir,
        "sloppy.md.j2",
        frontmatter("sloppy", inputs="[athlete]") + "{{ athlete }} runs on {{ weekday }}",
    )

    with pytest.raises(PromptRenderError, match="undefined"):
        PromptLibrary(prompts_dir).render("sloppy", athlete="Ada")


def test_undefined_attribute_fails_with_strict_undefined(tmp_path: Path) -> None:
    prompts_dir = tmp_path / "prompts"
    write_template(
        prompts_dir,
        "attribute.md.j2",
        frontmatter("attribute", inputs="[athlete]") + "{{ athlete.pace }}",
    )

    with pytest.raises(PromptRenderError, match="UndefinedError"):
        PromptLibrary(prompts_dir).render("attribute", athlete={"name": "Ada"})


class _ExplodingValue:
    """A caller-supplied object whose string conversion fails."""

    def __str__(self) -> str:
        raise ValueError("cannot be shown")


@pytest.mark.parametrize(
    ("body", "variables", "expected_message_part"),
    [
        pytest.param("{{ 1 / 0 }}", {}, "ZeroDivisionError", id="division-by-zero"),
        pytest.param("{{ none | length }}", {}, "TypeError", id="failing-filter"),
        pytest.param(
            "{{ value }}", {"value": _ExplodingValue()}, "cannot be shown", id="bad-value"
        ),
    ],
)
def test_runtime_errors_while_rendering_become_render_errors(
    tmp_path: Path, body: str, variables: dict[str, object], expected_message_part: str
) -> None:
    prompts_dir = tmp_path / "prompts"
    input_names = "[" + ", ".join(variables) + "]"
    write_template(prompts_dir, "risky.md.j2", frontmatter("risky", inputs=input_names) + body)

    with pytest.raises(PromptRenderError, match=expected_message_part):
        PromptLibrary(prompts_dir).render("risky", **variables)


# =============================================================================
# Not found and malformed prompts
# =============================================================================


@pytest.mark.parametrize("unknown_name", ["missing", "persona", "fragments/persona", "../greeting"])
def test_unknown_prompt_raises_not_found(prompts_dir: Path, unknown_name: str) -> None:
    with pytest.raises(PromptNotFoundError, match="no prompt named"):
        PromptLibrary(prompts_dir).render(unknown_name)


def test_root_prompt_without_frontmatter_is_rejected(tmp_path: Path) -> None:
    prompts_dir = tmp_path / "prompts"
    write_template(prompts_dir, "bare.md.j2", "No frontmatter here.\n")

    with pytest.raises(PromptFormatError, match="must have frontmatter"):
        PromptLibrary(prompts_dir).render("bare")


def test_root_prompt_name_must_equal_file_stem(tmp_path: Path) -> None:
    prompts_dir = tmp_path / "prompts"
    write_template(prompts_dir, "coach.md.j2", frontmatter("trainer") + "Body\n")

    with pytest.raises(PromptFormatError, match="must equal the file stem 'coach'"):
        PromptLibrary(prompts_dir).render("coach")


def test_invalid_fragment_frontmatter_is_a_format_error(tmp_path: Path) -> None:
    prompts_dir = tmp_path / "prompts"
    write_template(prompts_dir, "fragments/broken.md.j2", "---\n- not a mapping\n---\nx")
    write_template(
        prompts_dir, "coach.md.j2", frontmatter("coach") + '{% include "fragments/broken.md.j2" %}'
    )

    with pytest.raises(PromptFormatError, match=r"fragments/broken\.md\.j2"):
        PromptLibrary(prompts_dir).render("coach")


@pytest.mark.parametrize(
    "include_name",
    [
        "fragments/gone.md.j2",
        "fragments\\\\persona.md.j2",
        "../outside.md.j2",
        "fragments/Persona.md.j2",  # wrong case: would only work on Windows
    ],
)
def test_missing_or_invalid_include_is_a_format_error(tmp_path: Path, include_name: str) -> None:
    prompts_dir = tmp_path / "prompts"
    write_template(prompts_dir, "fragments/persona.md.j2", "Persona\n")
    write_template(tmp_path, "outside.md.j2", "secret")
    write_template(
        prompts_dir, "coach.md.j2", frontmatter("coach") + f'{{% include "{include_name}" %}}'
    )

    with pytest.raises(PromptFormatError, match="does not exist"):
        PromptLibrary(prompts_dir).render("coach")


def test_fragment_frontmatter_after_a_blank_line_is_a_format_error(tmp_path: Path) -> None:
    prompts_dir = tmp_path / "prompts"
    write_template(
        prompts_dir,
        "fragments/piece.md.j2",
        "\n---\nname: piece\ndescription: d\ninputs: []\n---\nfrag\n",
    )
    write_template(
        prompts_dir, "coach.md.j2", frontmatter("coach") + 'X{% include "fragments/piece.md.j2" %}'
    )

    with pytest.raises(PromptFormatError, match="frontmatter must start on the first line"):
        PromptLibrary(prompts_dir).render("coach")


def test_invalid_jinja_syntax_names_the_file_line(tmp_path: Path) -> None:
    prompts_dir = tmp_path / "prompts"
    write_template(prompts_dir, "coach.md.j2", frontmatter("coach") + "{% if %}")

    with pytest.raises(PromptFormatError, match=r"invalid Jinja syntax in coach\.md\.j2, line 6"):
        PromptLibrary(prompts_dir).render("coach")


def test_invalid_jinja_syntax_in_a_fragment_names_the_fragment_line(tmp_path: Path) -> None:
    prompts_dir = tmp_path / "prompts"
    write_template(
        prompts_dir,
        "fragments/rules.md.j2",
        "---\nname: rules\ndescription: Rules.\ninputs: []\n---\nok\n{% for %}\n",
    )
    write_template(
        prompts_dir, "coach.md.j2", frontmatter("coach") + '{% include "fragments/rules.md.j2" %}'
    )

    with pytest.raises(PromptFormatError, match=r"fragments/rules\.md\.j2, line 7"):
        PromptLibrary(prompts_dir).render("coach")


def test_include_cycle_is_a_format_error(tmp_path: Path) -> None:
    prompts_dir = tmp_path / "prompts"
    write_template(prompts_dir, "fragments/a.md.j2", '{% include "fragments/b.md.j2" %}')
    write_template(prompts_dir, "fragments/b.md.j2", '{% include "fragments/a.md.j2" %}')
    write_template(
        prompts_dir, "coach.md.j2", frontmatter("coach") + '{% include "fragments/a.md.j2" %}'
    )

    with pytest.raises(PromptFormatError, match="include cycle"):
        PromptLibrary(prompts_dir).render("coach")


def test_non_utf8_fragment_is_a_format_error(tmp_path: Path) -> None:
    prompts_dir = tmp_path / "prompts"
    (prompts_dir / "fragments").mkdir(parents=True)
    (prompts_dir / "fragments" / "latin1.md.j2").write_bytes("café\n".encode("cp1252"))
    write_template(
        prompts_dir, "coach.md.j2", frontmatter("coach") + '{% include "fragments/latin1.md.j2" %}'
    )

    with pytest.raises(PromptFormatError, match=r"fragments/latin1\.md\.j2: not valid UTF-8"):
        PromptLibrary(prompts_dir).render("coach")


def test_every_library_error_is_a_prompt_error() -> None:
    for error_type in (PromptFormatError, PromptNotFoundError, PromptRenderError):
        assert issubclass(error_type, PromptError)


# =============================================================================
# Version labels
# =============================================================================


def test_unrecorded_prompt_has_unrecorded_label(prompts_dir: Path) -> None:
    rendered = PromptLibrary(prompts_dir).render("greeting", athlete="Ada")

    assert rendered.version_label == "greeting@unrecorded"
    assert rendered.version == 0
    assert rendered.fingerprint == compute_fingerprint(prompts_dir, "greeting")


def test_recorded_prompt_has_clean_version_label(prompts_dir: Path) -> None:
    record_versions(prompts_dir, clock=fixed_clock)

    rendered = PromptLibrary(prompts_dir).render("greeting", athlete="Ada")

    assert rendered.version_label == "greeting@v1"
    assert rendered.version == 1
    assert rendered.fingerprint == compute_fingerprint(prompts_dir, "greeting")


def test_edited_fragment_marks_recorded_prompt_dirty(prompts_dir: Path) -> None:
    record_versions(prompts_dir, clock=fixed_clock)
    recorded_fingerprint = compute_fingerprint(prompts_dir, "greeting")
    write_template(prompts_dir, "fragments/persona.md.j2", "You are a strict coach.\n")

    rendered = PromptLibrary(prompts_dir).render("greeting", athlete="Ada")

    assert rendered.text == "You are a strict coach.\nHello Ada!\n"
    assert rendered.version_label == "greeting@v1+dirty"
    assert rendered.version == 1
    assert rendered.fingerprint == recorded_fingerprint


def test_recording_after_an_edit_clears_the_dirty_label(prompts_dir: Path) -> None:
    record_versions(prompts_dir, clock=fixed_clock)
    write_template(prompts_dir, "fragments/persona.md.j2", "You are a strict coach.\n")
    record_versions(prompts_dir, clock=fixed_clock)

    rendered = PromptLibrary(prompts_dir).render("greeting", athlete="Ada")

    assert rendered.version_label == "greeting@v2"


# =============================================================================
# Listing
# =============================================================================


def test_list_prompts_returns_root_metadata_sorted_by_name(prompts_dir: Path) -> None:
    write_template(prompts_dir, "analysis.md.j2", frontmatter("analysis", description="Analyse."))

    listed = PromptLibrary(prompts_dir).list_prompts()

    assert listed == [
        PromptMetadata(name="analysis", description="Analyse.", inputs=[]),
        PromptMetadata(name="greeting", description="Test prompt.", inputs=["athlete"]),
    ]


def test_list_prompts_rejects_invalid_root_prompts(tmp_path: Path) -> None:
    prompts_dir = tmp_path / "prompts"
    write_template(prompts_dir, "bare.md.j2", "No frontmatter.\n")

    with pytest.raises(PromptFormatError):
        PromptLibrary(prompts_dir).list_prompts()
