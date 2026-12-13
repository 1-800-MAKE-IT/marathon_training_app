"""Prompt fingerprints, the per-directory version manifest, the git hooks and the CLI.

Every root prompt has a version number that is bumped automatically whenever
its content changes, so a ``ChatResponse`` or an eval report can say exactly
which prompt version produced it (``coach_system@v3``). Versions live in a
committed manifest, ``<prompts_dir>/prompt_versions.json``, kept up to date by
the ``.githooks/pre-commit`` hook (this module's ``hook`` command) and guarded
on automatic merges by ``.githooks/pre-merge-commit`` (``merge-hook``).
The directory layout and the template-reading rules are owned by
``templates.py``; this module never reads a template any other way.

Invariant: along a history of commits made through the hooks, a
``(name, version)`` pair never stands for two different fingerprints (within
the limits listed at the end of this docstring).

Fingerprints
------------
``compute_fingerprint(prompts_dir, name) -> str``
    Hex sha256 over the root template's source plus the sources of every
    template it references (``include``/``import``/``extends``), transitively,
    found with ``jinja2.meta.find_referenced_templates`` on the parsed body.

    * The root must satisfy ``templates.read_root_prompt`` (frontmatter present,
      ``name`` equal to the file stem), so an unrenderable root cannot be
      recorded.
    * Sources are read with ``templates.read_template`` (BOM dropped, ``\\r\\n``
      normalised to ``\\n``, case-exact names), so Windows and Linux agree, and
      include names resolve exactly as the renderer resolves them.
    * Raw sources are hashed, frontmatter included, so editing a description or
      the declared inputs is a new version too.
    * Each template is hashed once, in a deterministic order: the root first,
      then the referenced templates sorted by name. Each template contributes
      ``name NUL source NUL`` so boundaries between sources are unambiguous.
    * Raises ``PromptFormatError`` for an invalid root, a missing or invalid
      include name (``..``, backslashes, wrong letter case), a dynamic
      reference (a variable cannot be fingerprinted), an include cycle
      (``include cycle: a -> b -> a``), invalid Jinja syntax (with the template
      name and file line number), malformed frontmatter or a non-UTF-8 file.
``compute_fingerprints(prompts_dir) -> dict[str, str]``
    ``compute_fingerprint`` for every root prompt.

Manifest
--------
``MANIFEST_FILE_NAME`` / ``manifest_path(prompts_dir) -> Path``
``PromptVersionEntry{version >= 1, fingerprint, recorded_at (timezone-aware)}``
``PromptVersionManifest = dict[str, PromptVersionEntry]`` (prompt name -> entry)

``parse_manifest(raw_manifest) -> PromptVersionManifest``
    Validates manifest JSON; ``PromptManifestError`` (a ``PromptFormatError``)
    naming ``prompt_versions.json`` (never an absolute or temporary path) when
    it is invalid.
``load_manifest(prompts_dir) -> PromptVersionManifest``
    ``parse_manifest`` of the file; empty when the file does not exist.
``serialise_manifest(manifest) -> str`` / ``write_manifest(prompts_dir, manifest)``
    Canonical form: sorted keys, 2-space indent, LF line endings, final newline.

Version assignment
------------------
``next_manifest(current_fingerprints, baselines, recorded_at, staged=None)``
    The one numbering rule. ``baselines`` are the manifests whose numbering
    must be continued, most authoritative first: for the hook, the manifest at
    ``HEAD`` plus, while a merge is being committed, the one at ``MERGE_HEAD``;
    for ``record``, the on-disk manifest. ``staged`` is the index's manifest
    (hook only). For each current prompt, let ``top`` be its highest baseline
    version (0 when no baseline has the prompt):

    1. a baseline entry whose fingerprint matches and whose version is ``top``
       is kept (``recorded_at`` included; the first such baseline wins). A
       matching entry *below* ``top`` is not kept: the manifest would fall
       back below another parent's numbering, so a later edit could reuse one
       of that parent's numbers;
    2. else the staged entry is kept if its fingerprint matches *and* its
       version is above ``top``, e.g. after a manual ``record``. A staged
       version at or below ``top`` could already stand for other content in a
       baseline's history (a stale index after ``git commit <pathspec>``, a
       conflict resolved with an older side), so it is never adopted;
    3. else ``version = max(top, staged version) + 1``.

    Prompts that no longer exist are dropped.
``describe_changes(previous, updated) -> list[PromptVersionChange]``
    ``added`` / ``changed`` / ``removed`` relative to ``previous``, by name.
``PromptVersionChange{name, previous_version, new_version, kind}``
    ``previous_version`` is ``None`` for ``"added"``; ``new_version`` is
    ``None`` for ``"removed"``.

Working-tree tools
------------------
``record_versions(prompts_dir, clock=utc_now) -> list[PromptVersionChange]``
    ``next_manifest`` against the on-disk manifest (new prompts at v1,
    changed ones bumped, deleted ones dropped, unchanged entries kept with
    their ``recorded_at``); one ``recorded_at = clock()`` per call. The
    manifest is written canonically and only when something changed.
``check_versions(prompts_dir) -> list[str]``
    Sorted names whose manifest entry is out of date: fingerprint differs,
    prompt missing from the manifest, or manifest entry without a prompt.
    Never writes anything.
``discover_prompt_directories(root) -> list[Path]``
    Sorted directories named ``prompts`` that contain at least one top-level
    ``*.md.j2`` file: ``root`` itself if it is one, plus any below it. (The
    ``utils/prompts`` Python package holds no templates, so it is skipped.)

Git hooks: versioning the index
-------------------------------
A commit records git's index, so the hooks version the index, not the working
tree. Untracked drafts and unstaged edits are never read, so they can neither
block a commit nor leak into it.

``plan_staged_versions(repository_root, root, clock=utc_now) -> list[StagedManifest]``
    Plans every manifest; writes nothing.

    1. Every index file under ``root`` (relative to the repository root) that
       lies inside a ``prompts`` directory is checked out from the index into a
       temporary snapshot (``git checkout-index``; ``GIT_INDEX_FILE`` is
       honoured, so ``git commit <pathspec>`` works).
    2. For every prompts directory in the snapshot, ``next_manifest`` with
       ``baselines`` = the manifests committed at ``HEAD`` and at
       ``MERGE_HEAD``, and ``staged`` = the snapshot's manifest. A missing
       committed manifest (first commit, no merge in progress, manifest never
       committed) is an empty baseline. So is one that does not parse (e.g.
       conflict markers committed with ``--no-verify``): the plan carries a
       warning instead of failing, because failing would block every later
       commit, including the one that repairs the file.

    Raises ``PromptManifestError`` for an invalid staged manifest,
    ``PromptFormatError`` for an invalid staged prompt (messages prefixed
    ``in <prompts dir>:``, relative to the repository root) and
    ``GitCommandError`` when git fails.
``record_staged_versions(repository_root, root, clock=utc_now) -> list[StagedManifest]``
    Phase 1 is ``plan_staged_versions`` for every directory, so any error
    aborts before anything is written and an aborted commit leaves the working
    tree untouched. Phase 2 writes every planned manifest canonically to the
    working tree (only if its bytes differ) and ``git add``-s ALL of them, so a
    stale index manifest is always replaced.
``StagedManifest{manifest_path, manifest, changes, warnings, index_is_current}``
    ``manifest_path`` is relative to the repository root; ``changes`` are
    relative to ``HEAD``'s manifest; ``warnings`` name ignored committed
    manifests; ``index_is_current`` is true when the index's manifest already
    holds exactly the planned entries.

CLI
---
``python -m marathon_coach.utils.prompts.versioning record|check|hook|merge-hook [--root src]``

* ``record`` (working tree): ``record_versions`` on every prompts directory
  under ``--root``; prints the path of each rewritten manifest on stdout and
  change summaries on stderr. Exit 0.
* ``check`` (working tree): prints ``<prompts_dir>: <name>`` for every
  out-of-date prompt; exit 1 if there is any, else 0.
* ``hook`` (``.githooks/pre-commit``, index): ``record_staged_versions`` for
  the repository containing the current directory, with ``--root`` relative
  to the repository root. Prints warnings and change summaries on stderr. On
  failure it prints an actionable "commit aborted" message and exits 2.
* ``merge-hook`` (``.githooks/pre-merge-commit``, index):
  ``plan_staged_versions`` only. git writes an automatic merge's tree
  *before* this hook runs and creates ``MERGE_HEAD`` only afterwards, so the
  hook cannot record versions into the merge commit itself. Exit 0 when every
  manifest in the index is current. Otherwise it names the stale manifests
  and exits 1, so git keeps the merge in progress and ``git commit`` finishes
  it through ``hook`` (with ``MERGE_HEAD`` as a baseline). Invalid files exit
  2 with the same messages as ``hook``.
* ``record``/``check`` exit 2 with ``error: ...`` when ``--root`` is not a
  directory or a prompt file is malformed (``error: in <prompts dir>: ...``).
``main(argv=None) -> int`` is the in-process entry point (returns the exit code).

What this module deliberately does not do
-----------------------------------------
* It does not render templates (``library.py``) and never commits.
* It only knows ``HEAD``, ``MERGE_HEAD`` and the index, not the whole
  history: a prompt that is deleted and later re-added restarts at v1,
  parallel branches can assign the same number independently, and an octopus
  merge uses only its first merged branch as a baseline.
* It cannot version commits that git makes without running the hooks: the
  commits ``git rebase`` replays (``git rebase --continue`` included; git
  runs no pre-commit hook there, and no hook can change that) and anything
  committed with ``--no-verify``. Such a history can hold one
  ``(name, version)`` for two fingerprints. Provenance stays unambiguous
  anyway: CI's ``check`` fails any commit whose manifest does not match its
  prompts, and every rendered prompt reports its content fingerprint next to
  its version (``RenderedPrompt.fingerprint``).
* A prompts directory whose last root prompt is deleted is no longer
  discovered, so its manifest is left as it is.
"""

import argparse
import hashlib
import json
import sys
import tempfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Annotated, Literal

from jinja2 import Environment, TemplateNotFound, TemplateSyntaxError, meta
from pydantic import AwareDatetime, Field, TypeAdapter, ValidationError

from marathon_coach.utils.clock import Clock, utc_now
from marathon_coach.utils.prompts.errors import (
    PromptError,
    PromptFormatError,
    PromptManifestError,
)
from marathon_coach.utils.prompts.git_index import (
    GitCommandError,
    checkout_index_files,
    find_repository_root,
    list_index_files,
    read_committed_file,
    stage_files,
)
from marathon_coach.utils.prompts.templates import (
    PROMPTS_DIRECTORY_NAME,
    TemplateSource,
    describe_syntax_error,
    list_root_prompt_names,
    read_root_prompt,
    read_template,
)
from marathon_coach.utils.schemas.base import StrictModel

# =============================================================================
# Manifest location
# =============================================================================

MANIFEST_FILE_NAME = "prompt_versions.json"


def manifest_path(prompts_dir: Path) -> Path:
    """Return the path of the version manifest of ``prompts_dir``."""
    return prompts_dir / MANIFEST_FILE_NAME


# =============================================================================
# Fingerprints
# =============================================================================

# Parse-only environment used to find template references. It uses Jinja's
# default syntax, exactly like ``PromptLibrary``, so both see the same includes.
_PARSING_ENVIRONMENT = Environment(autoescape=False)


def _referenced_template_names(template: TemplateSource) -> list[str]:
    """Return the literal template names referenced by a template's Jinja body."""
    try:
        syntax_tree = _PARSING_ENVIRONMENT.parse(template.body, name=template.template_name)
    except TemplateSyntaxError as exception:
        raise PromptFormatError(
            f"invalid Jinja syntax in {describe_syntax_error(template, exception)}"
        ) from exception

    referenced_names: list[str] = []
    for referenced_name in meta.find_referenced_templates(syntax_tree):
        if referenced_name is None:
            raise PromptFormatError(
                f"{template.template_name}: dynamic include/import/extends cannot be "
                "fingerprinted; use a literal template name"
            )
        referenced_names.append(referenced_name)

    return referenced_names


def _read_referenced_template(
    prompts_dir: Path,
    referenced_name: str,
    including_template_name: str,
) -> TemplateSource:
    """Read an included template, naming the including template if it is missing."""
    try:
        return read_template(prompts_dir, referenced_name)
    except TemplateNotFound as exception:
        raise PromptFormatError(
            f"{including_template_name}: includes '{referenced_name}', which does not exist "
            "(template names are case-sensitive, '/'-separated paths inside the prompts "
            "directory)"
        ) from exception


def _visit_template(
    prompts_dir: Path,
    template: TemplateSource,
    include_stack: list[str],
    sources: dict[str, str],
) -> None:
    """Depth-first walk of the include graph, recording sources and rejecting cycles.

    ``include_stack`` is the chain of templates currently being visited. A
    reference back into that chain is a cycle (Jinja would recurse forever).
    A reference to a template already in ``sources`` but no longer on the stack
    is a shared dependency (a diamond), which is fine and is read only once.
    """
    sources[template.template_name] = template.source
    include_stack.append(template.template_name)

    for referenced_name in _referenced_template_names(template):
        if referenced_name in include_stack:
            cycle = [*include_stack[include_stack.index(referenced_name) :], referenced_name]
            raise PromptFormatError(f"include cycle: {' -> '.join(cycle)}")

        if referenced_name in sources:
            continue

        referenced_template = _read_referenced_template(
            prompts_dir, referenced_name, template.template_name
        )
        _visit_template(prompts_dir, referenced_template, include_stack, sources)

    include_stack.pop()


def compute_fingerprint(prompts_dir: Path, name: str) -> str:
    """Return the sha256 fingerprint of root prompt ``name`` and its transitive includes."""
    root_template = read_root_prompt(prompts_dir, name).template

    sources: dict[str, str] = {}
    _visit_template(prompts_dir, root_template, include_stack=[], sources=sources)

    # Deterministic order: the root first, then its dependencies by name.
    dependency_names = sorted(
        template_name for template_name in sources if template_name != root_template.template_name
    )
    ordered_names = [root_template.template_name, *dependency_names]

    digest = hashlib.sha256()
    for template_name in ordered_names:
        digest.update(template_name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(sources[template_name].encode("utf-8"))
        digest.update(b"\0")

    return digest.hexdigest()


def compute_fingerprints(prompts_dir: Path) -> dict[str, str]:
    """Return ``name -> fingerprint`` for every root prompt in ``prompts_dir``."""
    return {
        name: compute_fingerprint(prompts_dir, name) for name in list_root_prompt_names(prompts_dir)
    }


# =============================================================================
# Manifest
# =============================================================================


class PromptVersionEntry(StrictModel):
    """The recorded version of one root prompt."""

    version: Annotated[int, Field(ge=1)]
    fingerprint: str
    recorded_at: AwareDatetime


type PromptVersionManifest = dict[str, PromptVersionEntry]

_MANIFEST_ADAPTER = TypeAdapter(dict[str, PromptVersionEntry])


def parse_manifest(raw_manifest: bytes) -> PromptVersionManifest:
    """Validate manifest JSON; errors name the manifest file, never a filesystem path."""
    try:
        return _MANIFEST_ADAPTER.validate_json(raw_manifest)
    except ValidationError as exception:
        # pydantic reports malformed JSON as a ValidationError too.
        raise PromptManifestError(
            f"{MANIFEST_FILE_NAME}: invalid prompt version manifest: {exception}"
        ) from exception


def load_manifest(prompts_dir: Path) -> PromptVersionManifest:
    """Load the version manifest of ``prompts_dir`` (empty if the file does not exist)."""
    path = manifest_path(prompts_dir)
    if not path.is_file():
        return {}

    return parse_manifest(path.read_bytes())


def serialise_manifest(manifest: PromptVersionManifest) -> str:
    """Render the manifest as canonical JSON text: sorted keys, 2-space indent, final newline."""
    payload = {name: entry.model_dump(mode="json") for name, entry in manifest.items()}
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def write_manifest(prompts_dir: Path, manifest: PromptVersionManifest) -> None:
    """Write the manifest canonically, with LF line endings on every platform."""
    manifest_path(prompts_dir).write_text(
        serialise_manifest(manifest),
        encoding="utf-8",
        newline="\n",
    )


# =============================================================================
# Version assignment
# =============================================================================

type PromptVersionChangeKind = Literal["added", "changed", "removed"]


class PromptVersionChange(StrictModel):
    """One difference between two manifests, as reported to the developer."""

    name: str
    previous_version: int | None
    new_version: int | None
    kind: PromptVersionChangeKind


def _next_entry(
    current_fingerprint: str,
    baseline_entries: Sequence[PromptVersionEntry],
    staged_entry: PromptVersionEntry | None,
    recorded_at: datetime,
) -> PromptVersionEntry:
    """Apply the numbering rule to one prompt (see ``next_manifest``).

    ``baseline_entries`` are this prompt's entries in the baselines that have
    it, most authoritative first.
    """
    highest_baseline_version = max(
        (baseline_entry.version for baseline_entry in baseline_entries),
        default=0,
    )

    # ----- 1. A baseline already describes this content at the top number -----
    for baseline_entry in baseline_entries:
        if (
            baseline_entry.fingerprint == current_fingerprint
            and baseline_entry.version == highest_baseline_version
        ):
            return baseline_entry

    # ----- 2. The index describes it with a number no baseline has used -----
    if (
        staged_entry is not None
        and staged_entry.fingerprint == current_fingerprint
        and staged_entry.version > highest_baseline_version
    ):
        return staged_entry

    # ----- 3. New content: a number above every number seen so far -----
    staged_version = staged_entry.version if staged_entry is not None else 0
    return PromptVersionEntry(
        version=max(highest_baseline_version, staged_version) + 1,
        fingerprint=current_fingerprint,
        recorded_at=recorded_at,
    )


def next_manifest(
    current_fingerprints: Mapping[str, str],
    baselines: Sequence[PromptVersionManifest],
    recorded_at: datetime,
    staged: PromptVersionManifest | None = None,
) -> PromptVersionManifest:
    """Return the manifest describing ``current_fingerprints`` (deleted prompts dropped)."""
    staged_entries = staged if staged is not None else {}

    updated_manifest: PromptVersionManifest = {}
    for name, current_fingerprint in sorted(current_fingerprints.items()):
        baseline_entries = [baseline[name] for baseline in baselines if name in baseline]
        updated_manifest[name] = _next_entry(
            current_fingerprint,
            baseline_entries=baseline_entries,
            staged_entry=staged_entries.get(name),
            recorded_at=recorded_at,
        )

    return updated_manifest


def describe_changes(
    previous: PromptVersionManifest,
    updated: PromptVersionManifest,
) -> list[PromptVersionChange]:
    """Return the differences from ``previous`` to ``updated``, sorted by name."""
    changes: list[PromptVersionChange] = []

    for name in sorted(previous.keys() | updated.keys()):
        previous_entry = previous.get(name)
        updated_entry = updated.get(name)

        if previous_entry is None and updated_entry is not None:
            changes.append(
                PromptVersionChange(
                    name=name,
                    previous_version=None,
                    new_version=updated_entry.version,
                    kind="added",
                )
            )
        elif previous_entry is not None and updated_entry is None:
            changes.append(
                PromptVersionChange(
                    name=name,
                    previous_version=previous_entry.version,
                    new_version=None,
                    kind="removed",
                )
            )
        elif (
            previous_entry is not None
            and updated_entry is not None
            and (
                previous_entry.version != updated_entry.version
                or previous_entry.fingerprint != updated_entry.fingerprint
            )
        ):
            changes.append(
                PromptVersionChange(
                    name=name,
                    previous_version=previous_entry.version,
                    new_version=updated_entry.version,
                    kind="changed",
                )
            )

    return changes


# =============================================================================
# Working-tree tools: recording and checking
# =============================================================================


def record_versions(prompts_dir: Path, clock: Clock = utc_now) -> list[PromptVersionChange]:
    """Update the manifest of ``prompts_dir`` to match its templates; return what changed."""
    current_fingerprints = compute_fingerprints(prompts_dir)
    recorded_manifest = load_manifest(prompts_dir)

    updated_manifest = next_manifest(
        current_fingerprints,
        baselines=[recorded_manifest],
        recorded_at=clock(),
    )
    changes = describe_changes(recorded_manifest, updated_manifest)

    # Persist only real changes, so unchanged manifests are never touched.
    if changes:
        write_manifest(prompts_dir, updated_manifest)

    return changes


def check_versions(prompts_dir: Path) -> list[str]:
    """Return the sorted names of prompts whose manifest entry is missing, stale or orphaned."""
    current_fingerprints = compute_fingerprints(prompts_dir)
    recorded_manifest = load_manifest(prompts_dir)

    out_of_date_names: list[str] = []
    for name in sorted(current_fingerprints.keys() | recorded_manifest.keys()):
        current_fingerprint = current_fingerprints.get(name)
        recorded_entry = recorded_manifest.get(name)

        if recorded_entry is None or recorded_entry.fingerprint != current_fingerprint:
            out_of_date_names.append(name)

    return out_of_date_names


# =============================================================================
# Discovery
# =============================================================================


def discover_prompt_directories(root: Path) -> list[Path]:
    """Return the sorted ``prompts`` directories (``root`` included) that hold root templates."""
    # Case-sensitive on every platform, so Windows discovers what Linux discovers.
    candidate_directories = [
        candidate
        for candidate in root.rglob(PROMPTS_DIRECTORY_NAME, case_sensitive=True)
        if candidate.is_dir()
    ]

    # ``rglob`` only yields descendants, so ``--root .../prompts`` needs this.
    if root.is_dir() and root.resolve().name == PROMPTS_DIRECTORY_NAME:
        candidate_directories.append(root)

    return sorted(
        candidate for candidate in candidate_directories if list_root_prompt_names(candidate)
    )


# =============================================================================
# Error context
# =============================================================================


@contextmanager
def _errors_labelled_with(directory_label: str) -> Iterator[None]:
    """Prefix authoring errors with the prompts directory they come from.

    Template and manifest names in messages are relative to their prompts
    directory, which is ambiguous when several directories exist (and, for the
    hook, the real path is a meaningless temporary snapshot).
    """
    try:
        yield
    except PromptFormatError as exception:
        # Same class (e.g. ``PromptManifestError``), so callers can still tell
        # a broken manifest from a broken template.
        raise type(exception)(f"in {directory_label}: {exception}") from exception


# =============================================================================
# Git hooks: versioning the index
# =============================================================================


@dataclass(frozen=True, slots=True)
class StagedManifest:
    """A manifest planned from the index and its committed baselines."""

    manifest_path: PurePosixPath
    manifest: PromptVersionManifest
    changes: tuple[PromptVersionChange, ...]
    warnings: tuple[str, ...]
    index_is_current: bool


@dataclass(frozen=True, slots=True)
class _CommittedManifest:
    """One numbering baseline: the manifest committed at a revision."""

    # Empty when the revision or the file does not exist, or the file is malformed.
    manifest: PromptVersionManifest
    # Set only when the committed file exists but is not a valid manifest.
    warning: str | None


def _is_inside_prompts_directory(path: PurePosixPath, root: PurePosixPath) -> bool:
    """True for an index path under ``root`` with a ``prompts`` directory among its parents."""
    return path.is_relative_to(root) and PROMPTS_DIRECTORY_NAME in path.parent.parts


def _read_committed_manifest(
    repository_root: Path,
    relative_manifest_path: PurePosixPath,
    revision: str,
) -> _CommittedManifest:
    """Read the manifest committed at ``revision``; a malformed one is ignored with a warning.

    Failing instead would block every later commit, including the one that
    stages a repaired manifest.
    """
    committed_bytes = read_committed_file(repository_root, relative_manifest_path, revision)
    if committed_bytes is None:
        return _CommittedManifest(manifest={}, warning=None)

    try:
        committed_manifest = parse_manifest(committed_bytes)
    except PromptManifestError:
        return _CommittedManifest(
            manifest={},
            warning=(
                f"ignoring {relative_manifest_path} at {revision}: it is not a valid "
                "prompt version manifest, so numbering continues without it"
            ),
        )

    return _CommittedManifest(manifest=committed_manifest, warning=None)


def _plan_staged_manifest(
    repository_root: Path,
    snapshot_root: Path,
    snapshot_prompts_dir: Path,
    recorded_at: datetime,
) -> StagedManifest:
    """Plan the manifest of one snapshot prompts directory without writing anything."""
    relative_prompts_dir = PurePosixPath(snapshot_prompts_dir.relative_to(snapshot_root).as_posix())
    relative_manifest_path = relative_prompts_dir / MANIFEST_FILE_NAME

    # ----- What is being committed (errors abort) -----
    with _errors_labelled_with(str(relative_prompts_dir)):
        current_fingerprints = compute_fingerprints(snapshot_prompts_dir)
        staged_manifest = load_manifest(snapshot_prompts_dir)

    # ----- The commit's parents: HEAD, plus MERGE_HEAD while committing a merge -----
    head = _read_committed_manifest(repository_root, relative_manifest_path, "HEAD")
    merge_head = _read_committed_manifest(repository_root, relative_manifest_path, "MERGE_HEAD")
    committed_baselines = (head, merge_head)

    updated_manifest = next_manifest(
        current_fingerprints,
        baselines=[baseline.manifest for baseline in committed_baselines],
        recorded_at=recorded_at,
        staged=staged_manifest,
    )
    return StagedManifest(
        manifest_path=relative_manifest_path,
        manifest=updated_manifest,
        changes=tuple(describe_changes(head.manifest, updated_manifest)),
        warnings=tuple(
            baseline.warning for baseline in committed_baselines if baseline.warning is not None
        ),
        index_is_current=updated_manifest == staged_manifest,
    )


def _write_if_different(path: Path, text: str) -> None:
    """Write ``text`` (UTF-8, as-is) unless the file already holds exactly these bytes."""
    encoded_text = text.encode("utf-8")
    if path.is_file() and path.read_bytes() == encoded_text:
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encoded_text)


def plan_staged_versions(
    repository_root: Path,
    root: PurePosixPath,
    clock: Clock = utc_now,
) -> list[StagedManifest]:
    """Plan the manifest of every staged prompts directory under ``root``; write nothing."""
    index_paths = [
        path
        for path in list_index_files(repository_root)
        if _is_inside_prompts_directory(path, root)
    ]
    recorded_at = clock()

    with tempfile.TemporaryDirectory(prefix="prompt-versions-") as snapshot_directory:
        snapshot_root = Path(snapshot_directory)

        # ----- 1. Snapshot the index, not the working tree -----
        checkout_index_files(repository_root, index_paths, snapshot_root)

        # ----- 2. Plan every directory; any error propagates before anything is written -----
        return [
            _plan_staged_manifest(repository_root, snapshot_root, snapshot_prompts_dir, recorded_at)
            for snapshot_prompts_dir in discover_prompt_directories(snapshot_root / root)
        ]


def record_staged_versions(
    repository_root: Path,
    root: PurePosixPath,
    clock: Clock = utc_now,
) -> list[StagedManifest]:
    """Version the *staged* prompts under ``root`` and stage every manifest (pre-commit)."""

    # ----- Phase 1: plan every directory; any error aborts before writing -----
    staged_manifests = plan_staged_versions(repository_root, root, clock)

    # ----- Phase 2: write every manifest and stage ALL of them -----
    # Staging unchanged manifests too replaces a stale index copy (e.g. after
    # ``git commit <pathspec>``); for an up-to-date index it is a no-op.
    for staged in staged_manifests:
        _write_if_different(
            repository_root / staged.manifest_path,
            serialise_manifest(staged.manifest),
        )
    stage_files(repository_root, [staged.manifest_path for staged in staged_manifests])

    return staged_manifests


# =============================================================================
# Command-line interface
# =============================================================================

EXIT_SUCCESS = 0
EXIT_OUT_OF_DATE = 1
EXIT_ERROR = 2

_RECORD_COMMAND_HINT = "uv run python -m marathon_coach.utils.prompts.versioning record"


def _build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m marathon_coach.utils.prompts.versioning",
        description="Record or check prompt versions in every 'prompts' directory under --root.",
    )
    parser.add_argument(
        "command",
        choices=["record", "check", "hook", "merge-hook"],
        help="record: update working-tree manifests; "
        "check: list out-of-date prompts and exit 1 if any; "
        "hook: version the staged prompts and stage every manifest (pre-commit); "
        "merge-hook: exit 1 if an automatic merge's manifests are out of date "
        "(pre-merge-commit)",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("src"),
        help="directory searched recursively for 'prompts' directories (default: src); "
        "for 'hook' and 'merge-hook' it is relative to the repository root",
    )
    return parser


def _describe_change(change: PromptVersionChange) -> str:
    """Human-readable one-line summary of a manifest change (for stderr)."""
    if change.kind == "added":
        return f"{change.name}: added at v{change.new_version}"
    if change.kind == "changed":
        return f"{change.name}: v{change.previous_version} -> v{change.new_version}"
    return f"{change.name}: removed (was v{change.previous_version})"


def _print_error(message: str) -> None:
    print(message, file=sys.stderr)


def _run_record(root: Path) -> int:
    for prompts_dir in discover_prompt_directories(root):
        with _errors_labelled_with(prompts_dir.as_posix()):
            changes = record_versions(prompts_dir)
        if not changes:
            continue

        print(manifest_path(prompts_dir).as_posix())
        for change in changes:
            _print_error(f"prompt versions: {prompts_dir.as_posix()}: {_describe_change(change)}")

    return EXIT_SUCCESS


def _run_check(root: Path) -> int:
    found_out_of_date = False

    for prompts_dir in discover_prompt_directories(root):
        with _errors_labelled_with(prompts_dir.as_posix()):
            out_of_date_names = check_versions(prompts_dir)
        for name in out_of_date_names:
            print(f"{prompts_dir.as_posix()}: {name}")
            found_out_of_date = True

    if not found_out_of_date:
        return EXIT_SUCCESS

    _print_error(
        f"Prompt versions are out of date. Run '{_RECORD_COMMAND_HINT}' "
        "(or enable the hook: git config core.hooksPath .githooks)."
    )
    return EXIT_OUT_OF_DATE


def _run_working_tree_command(command: str, root: Path) -> int:
    """Run ``record`` or ``check``, turning authoring errors into exit code 2."""
    if not root.is_dir():
        _print_error(f"error: --root '{root}' is not a directory")
        return EXIT_ERROR

    try:
        if command == "record":
            return _run_record(root)
        return _run_check(root)
    except PromptError as exception:
        _print_error(f"error: {exception}")
        return EXIT_ERROR


# ----- Git hooks -----


@dataclass(frozen=True, slots=True)
class _GitHookWording:
    """How a git hook's messages name the hook, what it aborts and how to retry."""

    hook_name: str
    aborted: str
    retry: str


_PRE_COMMIT_WORDING = _GitHookWording(
    hook_name="pre-commit",
    aborted="commit aborted",
    retry="commit again",
)
_PRE_MERGE_COMMIT_WORDING = _GitHookWording(
    hook_name="pre-merge-commit",
    aborted="merge not committed",
    retry="finish the merge with 'git commit'",
)

type _IndexVersioningStep = Callable[[Path, PurePosixPath], list[StagedManifest]]


def _run_index_versioning(
    wording: _GitHookWording,
    root: Path,
    versioning_step: _IndexVersioningStep,
) -> list[StagedManifest] | None:
    """Run ``versioning_step`` on the current repository and print its warnings.

    Every failure becomes an actionable abort message on stderr and ``None``.
    """
    hook_name = wording.hook_name

    if root.is_absolute():
        _print_error(
            f"{hook_name}: --root must be relative to the repository root; {wording.aborted}."
        )
        return None

    try:
        repository_root = find_repository_root(Path.cwd())
        staged_manifests = versioning_step(repository_root, PurePosixPath(root.as_posix()))
    except PromptManifestError as exception:
        _print_error(
            f"{hook_name}: {wording.aborted}, a staged prompt version manifest is invalid:\n"
            f"  {exception}\n"
            f"{hook_name}: the manifest is generated: remove it with 'git rm <file>' "
            f"(the pre-commit hook rebuilds it) or repair it, then {wording.retry}."
        )
        return None
    except PromptError as exception:
        _print_error(
            f"{hook_name}: {wording.aborted}, a staged prompt file is invalid:\n"
            f"  {exception}\n"
            f"{hook_name}: fix it (or unstage it with 'git restore --staged <file>') "
            f"and {wording.retry}."
        )
        return None
    except GitCommandError as exception:
        _print_error(
            f"{hook_name}: {wording.aborted}, git failed while versioning prompts:\n  {exception}"
        )
        return None

    for staged in staged_manifests:
        for warning in staged.warnings:
            _print_error(f"{hook_name}: warning: {warning}")

    return staged_manifests


def _run_pre_commit_hook(root: Path) -> int:
    """``hook``: record the staged prompts' versions and stage every manifest."""
    staged_manifests = _run_index_versioning(_PRE_COMMIT_WORDING, root, record_staged_versions)
    if staged_manifests is None:
        return EXIT_ERROR

    for staged in staged_manifests:
        for change in staged.changes:
            _print_error(
                f"prompt versions: {staged.manifest_path.parent}: {_describe_change(change)}"
            )

    return EXIT_SUCCESS


def _run_pre_merge_commit_hook(root: Path) -> int:
    """``merge-hook``: let an automatic merge commit through only if its manifests are current.

    git has already written the merge's tree, so nothing staged here could
    reach the merge commit. A stale manifest therefore stops the commit; git
    keeps the merge in progress and ``git commit`` records the versions.
    """
    staged_manifests = _run_index_versioning(_PRE_MERGE_COMMIT_WORDING, root, plan_staged_versions)
    if staged_manifests is None:
        return EXIT_ERROR

    stale_manifest_paths = [
        staged.manifest_path for staged in staged_manifests if not staged.index_is_current
    ]
    if not stale_manifest_paths:
        return EXIT_SUCCESS

    _print_error("pre-merge-commit: merge not committed, the merged prompt versions are stale:")
    for stale_manifest_path in stale_manifest_paths:
        _print_error(f"  {stale_manifest_path}")
    _print_error(
        "pre-merge-commit: finish the merge with 'git commit'; "
        "the pre-commit hook records the versions."
    )
    return EXIT_OUT_OF_DATE


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI with ``argv`` (defaults to ``sys.argv[1:]``) and return the exit code."""
    arguments = _build_argument_parser().parse_args(argv)
    command: str = arguments.command
    root: Path = arguments.root

    if command == "hook":
        return _run_pre_commit_hook(root)
    if command == "merge-hook":
        return _run_pre_merge_commit_hook(root)
    return _run_working_tree_command(command, root)


if __name__ == "__main__":
    raise SystemExit(main())
