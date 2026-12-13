"""YAML frontmatter parsing for prompt templates.

Prompt templates are Markdown + Jinja files that may start with a YAML
frontmatter block, in the same style as CLAUDE.md / SKILL.md files::

    ---
    name: coach_system
    description: System prompt for the marathon coach ReAct agent.
    inputs: [today, canary_token]
    ---
    {% include "fragments/persona.md.j2" %}
    ...

Contract
--------
``PromptMetadata``
    The validated frontmatter of a template (immutable ``StrictModel``):

    * ``name``         snake_case identifier (``^[a-z][a-z0-9_]*$``). For root
                       prompts ``templates.read_root_prompt`` additionally
                       requires it to equal the file stem; this module does not
                       know file names.
    * ``description``  non-empty, human-readable purpose of the prompt.
    * ``inputs``       the variables the template expects, as unique Python
                       identifiers that are not keywords (so every input can be
                       passed as a keyword argument to ``PromptLibrary.render``)
                       and not in ``JINJA_RESERVED_NAMES`` (``self``, ``loop``,
                       ``true``, ... which Jinja would shadow inside the
                       template). ``inputs: []`` declares a prompt without
                       variables.

    Unknown keys are rejected (``extra="forbid"``), so a typo such as
    ``input:`` fails loudly instead of being ignored.

``split_frontmatter(source, *, origin=...) -> tuple[PromptMetadata | None, str]``
    Splits a template source into its metadata and its Jinja body.

    * Frontmatter is recognised only as a *leading* block: the first line is
      ``---`` and the block ends at the next line that is ``---``. Both
      delimiter lines may carry trailing spaces/tabs, both ``\\n`` and ``\\r\\n``
      line endings are accepted, and the closing line may also end the file.
    * With frontmatter: returns the validated ``PromptMetadata`` and the body,
      which is everything after the closing ``---`` line, unchanged.
    * Without frontmatter: returns ``(None, source)`` unchanged. Fragments are
      allowed to omit frontmatter; whether a template *must* have it is the
      caller's decision.
    * Raises ``PromptFormatError`` when the opening ``---`` has no closing line,
      when blank lines precede a ``---`` line ("frontmatter must start on the
      first line"; otherwise the YAML would leak into the prompt as text), when
      the YAML is invalid, is not a mapping (an empty block counts as not a
      mapping), or fails ``PromptMetadata`` validation.
    * ``origin`` only labels error messages (e.g. ``"fragments/persona.md.j2"``).

What this module deliberately does not do
-----------------------------------------
* No file I/O, no decoding, no Jinja: it works on strings only. Reading files
  (BOM removal, newline normalisation) is ``templates.read_template``'s job.
* No check that declared ``inputs`` are actually used by the Jinja body.
"""

import keyword
import re
from typing import Annotated

import yaml
from pydantic import StringConstraints, ValidationError, field_validator

from marathon_coach.utils.prompts.errors import PromptFormatError
from marathon_coach.utils.schemas.base import StrictModel

# =============================================================================
# Metadata model
# =============================================================================

# Names Jinja binds implicitly (``self`` everywhere, ``loop`` in for-loops,
# ``super`` in blocks, ``caller``/``varargs``/``kwargs`` in macros) or parses
# as literals (``true``/``false``/``none``). A variable with one of these
# names would be shadowed inside the template, so it cannot be an input.
JINJA_RESERVED_NAMES = frozenset(
    {"self", "loop", "super", "caller", "varargs", "kwargs", "true", "false", "none"}
)

type PromptName = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]*$")]

type PromptDescription = Annotated[str, StringConstraints(min_length=1)]


class PromptMetadata(StrictModel):
    """Validated YAML frontmatter of a prompt template."""

    name: PromptName
    description: PromptDescription
    inputs: list[str]

    @field_validator("inputs")
    @classmethod
    def _inputs_are_unique_identifiers(cls, input_names: list[str]) -> list[str]:
        # Inputs become keyword arguments of ``PromptLibrary.render``, so each
        # one must be a valid, non-keyword Python identifier.
        invalid_names = [
            input_name
            for input_name in input_names
            if not input_name.isidentifier() or keyword.iskeyword(input_name)
        ]
        if invalid_names:
            raise ValueError(f"inputs must be valid Python identifiers, got {invalid_names}")

        # Inside a template these names never reach the variable: Jinja binds
        # them itself (e.g. ``{{ self }}`` is always the template reference).
        reserved_names = [
            input_name for input_name in input_names if input_name in JINJA_RESERVED_NAMES
        ]
        if reserved_names:
            raise ValueError(f"inputs must not use names reserved by Jinja, got {reserved_names}")

        # A duplicate is almost certainly a copy-paste mistake; reject it
        # rather than silently collapsing it.
        duplicate_names = sorted(
            {input_name for input_name in input_names if input_names.count(input_name) > 1}
        )
        if duplicate_names:
            raise ValueError(f"inputs must be unique, duplicated: {duplicate_names}")

        return input_names


# =============================================================================
# Frontmatter splitting
# =============================================================================

# Both delimiter lines are "---" optionally followed by spaces/tabs. The two
# patterns share this definition so the opening line is exactly as tolerant as
# the closing one: a line that opens a block can never be silently ignored.
_DELIMITER_LINE = r"---[ \t]*"

# The opening delimiter: the very first line of the source.
_OPENING_DELIMITER_PATTERN = re.compile(rf"\A{_DELIMITER_LINE}\r?\n")

# Blank lines followed by a delimiter line: an intended frontmatter block that
# does not start on the first line. Treating it as text would leak the YAML
# into the prompt, so it is an error instead.
_MISPLACED_OPENING_PATTERN = re.compile(rf"\A(?:[ \t]*\r?\n)+{_DELIMITER_LINE}(?:\r?\n|\Z)")

# The whole block: opening line, lazily-matched YAML, then the first delimiter
# line, ending in a newline or at the end of the source.
_FRONTMATTER_BLOCK_PATTERN = re.compile(
    rf"\A{_DELIMITER_LINE}\r?\n(?P<yaml_text>.*?)^{_DELIMITER_LINE}(?:\r?\n|\Z)",
    flags=re.DOTALL | re.MULTILINE,
)


def split_frontmatter(
    source: str,
    *,
    origin: str = "<prompt source>",
) -> tuple[PromptMetadata | None, str]:
    """Split ``source`` into its validated frontmatter (if any) and its Jinja body."""

    # ----- No frontmatter: the whole source is the body -----
    if _OPENING_DELIMITER_PATTERN.match(source) is None:
        if _MISPLACED_OPENING_PATTERN.match(source) is not None:
            raise PromptFormatError(
                f"{origin}: frontmatter must start on the first line "
                "(remove the blank lines before the opening '---')"
            )
        return None, source

    block_match = _FRONTMATTER_BLOCK_PATTERN.match(source)
    if block_match is None:
        raise PromptFormatError(f"{origin}: frontmatter opened with '---' is never closed")

    yaml_text = block_match.group("yaml_text")
    body = source[block_match.end() :]

    # ----- Parse the YAML -----
    try:
        raw_metadata = yaml.safe_load(yaml_text)
    except yaml.YAMLError as exception:
        raise PromptFormatError(
            f"{origin}: frontmatter is not valid YAML: {exception}"
        ) from exception

    if not isinstance(raw_metadata, dict):
        raise PromptFormatError(
            f"{origin}: frontmatter must be a YAML mapping, got {type(raw_metadata).__name__}"
        )

    # ----- Validate the mapping -----
    try:
        metadata = PromptMetadata.model_validate(raw_metadata)
    except ValidationError as exception:
        raise PromptFormatError(f"{origin}: invalid frontmatter: {exception}") from exception

    return metadata, body
