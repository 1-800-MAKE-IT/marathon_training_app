"""Render versioned Markdown + Jinja prompt templates from a prompts directory.

Contract
--------
``PromptLibrary(prompts_dir: Path)``
    Serves the templates of one prompts directory (layout and reading rules:
    ``templates.py``). It owns a Jinja ``Environment`` configured with:

    * ``StrictUndefined``            using an undefined variable is an error,
                                     never a silent empty string;
    * ``autoescape=False``           prompts are plain text, not HTML;
    * ``keep_trailing_newline``      template text is reproduced exactly;
    * ``FrontmatterStrippingLoader`` every template it serves (root prompt or
                                     included fragment) is read with
                                     ``templates.read_template`` and has its
                                     frontmatter removed, so metadata never
                                     leaks into the text and the renderer reads
                                     files exactly as the versioning tools do.

    ``render(name, /, **variables) -> RenderedPrompt``
        1. ``name`` must satisfy ``templates.read_root_prompt``: a top-level
           ``<name>.md.j2`` (else ``PromptNotFoundError``) with frontmatter
           whose ``name`` equals the file stem (else ``PromptFormatError``).
        2. ``variables`` must exactly equal the declared ``inputs``. Missing or
           extra keys raise ``PromptRenderError`` naming all of them.
        3. The on-disk fingerprint is computed *before* rendering. This walks
           every included template, so invalid syntax (reported with template
           name and file line), missing or dynamic includes and include cycles
           raise ``PromptFormatError`` instead of failing mid-render.
        4. The template is rendered with the variables passed as one mapping
           (never as keyword arguments), so no input name can collide with a
           parameter of ``Template.render``; names Jinja shadows inside
           templates (``self``, ``loop``, ...) are already rejected by
           ``PromptMetadata``. Any exception raised while rendering (an undefined
           value, a failing filter, a division by zero, an error raised by a
           variable's own methods) becomes ``PromptRenderError``; prompt
           engine errors pass through unchanged.
        5. Version details come from the manifest, read at render time.

        ``name`` is positional-only so that a prompt may declare an input
        called ``name``.

    ``list_prompts() -> list[PromptMetadata]``
        Validated metadata of every root prompt, sorted by name. Raises
        ``PromptFormatError`` like ``render`` does for an invalid root prompt.

``RenderedPrompt{name, text, version, fingerprint, version_label}``
    * Recorded prompt: ``version`` and ``fingerprint`` come from the manifest;
      ``version_label`` is ``"<name>@v<version>"``, with ``"+dirty"`` appended
      when the on-disk fingerprint differs from the recorded one (the prompt
      was edited but its new version has not been recorded yet).
    * Unrecorded prompt (absent from the manifest): ``version`` is ``0``,
      ``fingerprint`` is the current on-disk fingerprint and ``version_label``
      is ``"<name>@unrecorded"``.
    * ``text`` is kept byte-for-byte (whitespace is not stripped).

Errors
------
All prompt-engine errors (``PromptError`` and its subclasses
``PromptFormatError``, ``PromptManifestError``, ``PromptNotFoundError``,
``PromptRenderError``) are defined in ``errors.py`` and re-exported here, so
callers can import every name they need from this module.

What this module deliberately does not do
-----------------------------------------
* It does not write the manifest; recording versions is ``versioning.py``'s
  job (normally run by the pre-commit hook).
* It does not cache version details: prompts are small and rendering is rare
  compared to LLM calls, so correctness wins over micro-optimisation.
"""

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Annotated

from jinja2 import (
    BaseLoader,
    Environment,
    StrictUndefined,
    TemplateNotFound,
    TemplateSyntaxError,
)
from pydantic import ConfigDict, Field

from marathon_coach.utils.prompts.errors import (
    PromptError,
    PromptFormatError,
    PromptManifestError,
    PromptNotFoundError,
    PromptRenderError,
)
from marathon_coach.utils.prompts.frontmatter import PromptMetadata
from marathon_coach.utils.prompts.templates import (
    PROMPT_FILE_SUFFIX,
    describe_syntax_error,
    list_root_prompt_names,
    read_root_prompt,
    read_template,
)
from marathon_coach.utils.prompts.versioning import compute_fingerprint, load_manifest
from marathon_coach.utils.schemas.base import StrictModel

__all__ = [
    "FrontmatterStrippingLoader",
    "PromptError",
    "PromptFormatError",
    "PromptLibrary",
    "PromptManifestError",
    "PromptNotFoundError",
    "PromptRenderError",
    "RenderedPrompt",
]

# =============================================================================
# Rendered prompt
# =============================================================================


class RenderedPrompt(StrictModel):
    """The text of a rendered prompt together with its version details."""

    # StrictModel strips string whitespace; rendered text must stay exactly as
    # the template produced it, so stripping is disabled for this model.
    model_config = ConfigDict(str_strip_whitespace=False)

    name: str
    text: str
    version: Annotated[int, Field(ge=0)]
    fingerprint: str
    version_label: str


# =============================================================================
# Template loader
# =============================================================================


class FrontmatterStrippingLoader(BaseLoader):
    """Jinja loader that serves template bodies read by ``templates.read_template``.

    Overriding ``get_source`` is Jinja's documented extension point for loaders.
    Delegating to the shared reader means the renderer and the versioning tools
    resolve names, decode files and strip frontmatter identically, and included
    fragments are stripped too, so their metadata never leaks into the text.
    """

    def __init__(self, prompts_dir: Path) -> None:
        self._prompts_dir = prompts_dir

    def get_source(
        self,
        environment: Environment,
        template: str,
    ) -> tuple[str, str, Callable[[], bool]]:
        template_source = read_template(self._prompts_dir, template)
        template_path = template_source.path
        modification_time = template_path.stat().st_mtime

        # Jinja calls this to decide whether a cached template must be reloaded.
        def is_up_to_date() -> bool:
            try:
                return template_path.stat().st_mtime == modification_time
            except OSError:
                return False

        return template_source.body, str(template_path), is_up_to_date


# =============================================================================
# Prompt library
# =============================================================================


class PromptLibrary:
    """Validate, render and version the root prompts of one prompts directory."""

    def __init__(self, prompts_dir: Path) -> None:
        self._prompts_dir = prompts_dir
        self._environment = Environment(
            loader=FrontmatterStrippingLoader(prompts_dir),
            undefined=StrictUndefined,
            autoescape=False,
            keep_trailing_newline=True,
        )

    @property
    def prompts_dir(self) -> Path:
        """The directory this library serves."""
        return self._prompts_dir

    # ----- Public API --------------------------------------------------------

    def list_prompts(self) -> list[PromptMetadata]:
        """Return the validated metadata of every root prompt, sorted by name."""
        all_metadata = [
            read_root_prompt(self._prompts_dir, name).metadata
            for name in list_root_prompt_names(self._prompts_dir)
        ]
        return sorted(all_metadata, key=lambda metadata: metadata.name)

    def render(self, name: str, /, **variables: object) -> RenderedPrompt:
        """Render root prompt ``name`` with exactly its declared ``inputs``."""
        metadata = read_root_prompt(self._prompts_dir, name).metadata
        self._validate_variables(metadata, variables)

        # Fingerprinting walks and parses every included template, so authoring
        # mistakes surface as PromptFormatError before Jinja starts rendering.
        current_fingerprint = compute_fingerprint(self._prompts_dir, name)

        text = self._render_text(name, variables)
        return self._build_rendered_prompt(name, text, current_fingerprint)

    # ----- Validation ----------------------------------------------------------

    @staticmethod
    def _validate_variables(metadata: PromptMetadata, variables: Mapping[str, object]) -> None:
        declared_names = set(metadata.inputs)
        provided_names = set(variables)

        missing_names = sorted(declared_names - provided_names)
        unexpected_names = sorted(provided_names - declared_names)
        if not missing_names and not unexpected_names:
            return

        problems: list[str] = []
        if missing_names:
            problems.append(f"missing inputs {missing_names}")
        if unexpected_names:
            problems.append(f"unexpected inputs {unexpected_names}")

        raise PromptRenderError(f"prompt '{metadata.name}': " + "; ".join(problems))

    # ----- Rendering -----------------------------------------------------------

    def _render_text(self, name: str, variables: Mapping[str, object]) -> str:
        root_template_name = f"{name}{PROMPT_FILE_SUFFIX}"

        # Callers only ever need to handle PromptError, so every failure while
        # loading or rendering is translated. Rendering evaluates template
        # expressions and calls methods of caller-supplied objects, so *any*
        # exception type can occur there: the broad clause is deliberate.
        try:
            template = self._environment.get_template(root_template_name)
            return template.render(dict(variables))
        except PromptError:
            raise
        except TemplateSyntaxError as exception:
            # Normally caught earlier by fingerprinting; kept for completeness.
            failing_template = read_template(
                self._prompts_dir, exception.name or root_template_name
            )
            raise PromptFormatError(
                f"invalid Jinja syntax in {describe_syntax_error(failing_template, exception)}"
            ) from exception
        except TemplateNotFound as exception:
            raise PromptFormatError(
                f"prompt '{name}' includes a missing template: {exception.name}"
            ) from exception
        except Exception as exception:
            raise PromptRenderError(
                f"prompt '{name}' failed to render: {type(exception).__name__}: {exception}"
            ) from exception

    # ----- Version details -------------------------------------------------------

    def _build_rendered_prompt(
        self,
        name: str,
        text: str,
        current_fingerprint: str,
    ) -> RenderedPrompt:
        recorded_entry = load_manifest(self._prompts_dir).get(name)

        if recorded_entry is None:
            return RenderedPrompt(
                name=name,
                text=text,
                version=0,
                fingerprint=current_fingerprint,
                version_label=f"{name}@unrecorded",
            )

        version_label = f"{name}@v{recorded_entry.version}"
        if recorded_entry.fingerprint != current_fingerprint:
            version_label += "+dirty"

        return RenderedPrompt(
            name=name,
            text=text,
            version=recorded_entry.version,
            fingerprint=recorded_entry.fingerprint,
            version_label=version_label,
        )
