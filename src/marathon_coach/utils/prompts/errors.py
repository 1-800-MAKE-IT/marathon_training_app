"""The prompt engine's exception hierarchy.

Every error raised on purpose by ``marathon_coach.utils.prompts`` is a
``PromptError``, so a caller that only needs to know "the prompt engine failed"
catches that one class. The subclasses say *whose* mistake it is:

``PromptError``
    Base class. Never raised directly.

``PromptFormatError(PromptError)``
    A prompt file is malformed: invalid frontmatter or YAML, a file that is not
    valid UTF-8, invalid Jinja syntax, a missing, escaping, dynamic or cyclic
    include, a root prompt without frontmatter or whose ``name`` differs from
    its file stem, or an invalid version manifest. These are authoring mistakes;
    the message always names the offending template or file.

``PromptManifestError(PromptFormatError)``
    Specifically, a ``prompt_versions.json`` manifest is malformed. The manifest
    is generated, so the remedy differs from a template's ("rebuild it" rather
    than "fix your template"), and the pre-commit hook tells the two apart.

``PromptNotFoundError(PromptError)``
    No root prompt with the requested name exists (a caller mistake).

``PromptRenderError(PromptError)``
    The prompt exists and is well-formed, but rendering it failed: the caller's
    variables do not match the declared ``inputs``, or the template raised while
    rendering (an undefined value, a failing filter, a division by zero, ...).

This module defines types only; it has no behaviour and no dependencies.
"""

# =============================================================================
# Errors
# =============================================================================


class PromptError(Exception):
    """Base class for every error raised by the prompt engine."""


class PromptFormatError(PromptError):
    """A prompt template, fragment or version manifest is malformed."""


class PromptManifestError(PromptFormatError):
    """A ``prompt_versions.json`` version manifest is malformed."""


class PromptNotFoundError(PromptError):
    """No root prompt with the requested name exists in the prompts directory."""


class PromptRenderError(PromptError):
    """Rendering a well-formed prompt failed (wrong variables or a runtime error)."""
