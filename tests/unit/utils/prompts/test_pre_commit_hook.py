"""End-to-end tests of the prompt-versions git hooks with real git repositories.

Contract under test
-------------------
``.githooks/pre-commit`` hands over to ``versioning hook``, which must version
what is being *committed* (git's index), stage every managed manifest, and
abort with an actionable message on an invalid staged prompt.
``.githooks/pre-merge-commit`` hands over to ``versioning merge-hook``.

* Two prompts directories changed in one commit: both manifests are committed,
  byte-exact LF (no ``\\r`` anywhere), and the working tree is left clean.
* An untracked draft (valid or with a syntax error) neither blocks an unrelated
  commit nor gets recorded; an unstaged edit of a tracked prompt is not
  recorded either.
* A manual ``record`` before the commit (manifest current in the working tree
  but not staged) still ends up in the commit.
* A staged invalid prompt (syntax error, missing frontmatter, include cycle)
  aborts the commit with a message naming the problem.
* ``git commit <pathspec>`` commits a consistent manifest; the next plain
  commit restages HEAD's manifest unchanged (no manifest in the commit, no
  ``recorded_at`` rewrite) even though git left the real index stale.
* Version numbers are never reused (checked over the whole history): an edit
  after a pathspec commit, a ``git rm`` of the manifest, or an older manifest
  staged again (like a conflict resolved with the older side) all continue
  HEAD's numbering. A manual ``record`` keeps its number and timestamp.
* An abort (one prompts directory invalid) leaves every working-tree manifest
  untouched, and a malformed staged manifest aborts with a manifest-specific
  remedy, named by its repository path, never by the temporary snapshot path.
* A malformed manifest committed at ``HEAD`` (``--no-verify``) does not block
  the commit that stages a repaired one: one warning naming the file and
  ``HEAD``, and numbering continues from the staged manifest.
* Merges. A conflicted merge finished with ``git commit`` continues the
  numbering of both parents: a merge that keeps the feature branch's older
  content with main's manifest never reuses a feature version. An automatic
  merge whose manifests are current is committed directly; one whose
  manifests are stale is stopped by pre-merge-commit with the merge still in
  progress, and ``git commit`` then records the versions.
* Outside a repository, or with an absolute ``--root``, ``hook`` exits 2.

How the tests run the hook
--------------------------
Each test creates a throw-away repository with an isolated git configuration
(no global/system config; ``user.name``/``user.email`` set locally;
``core.hooksPath`` pointing at copies of the real hook scripts) and runs real
``git commit`` / ``git merge`` commands, so git itself sets ``GIT_INDEX_FILE``
and ``MERGE_HEAD`` exactly as it would for a developer. A fake ``uv`` placed first on ``PATH`` turns
``uv run --no-sync python ...`` into "the interpreter running these tests", so
the tests need neither ``uv`` nor network access, but the real hook script and
the real Python entry point are exercised. Skipped when ``git`` is missing.
"""

import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from dataclasses import dataclass
from pathlib import Path

import pytest

from marathon_coach.utils.prompts.versioning import (
    check_versions,
    discover_prompt_directories,
    main,
)

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git is not on PATH")

# =============================================================================
# Locations and fixture content
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[4]
HOOKS_DIRECTORY = PROJECT_ROOT / ".githooks"
HOOK_COMMANDS = {"pre-commit": "hook", "pre-merge-commit": "merge-hook"}  # script -> command
VERSIONING_MODULE = "marathon_coach.utils.prompts.versioning"

BACKEND_PROMPTS = "src/app/backend/prompts"
EVALS_PROMPTS = "src/app/eval suite/prompts"  # the space is deliberate
BACKEND_MANIFEST = f"{BACKEND_PROMPTS}/prompt_versions.json"
EVALS_MANIFEST = f"{EVALS_PROMPTS}/prompt_versions.json"
COACH_TEMPLATE = f"{BACKEND_PROMPTS}/coach.md.j2"
CODE_FILE = "src/app/code.py"

FAKE_UV_TEMPLATE = """#!/bin/sh
# Test double for uv: "uv run --no-sync python ARGS..." -> "<test interpreter> ARGS...".
if [ "$#" -lt 3 ] || [ "$1" != run ] || [ "$2" != --no-sync ] || [ "$3" != python ]; then
    echo "fake uv: unexpected arguments: $*" >&2
    exit 97
fi
shift 3
exec "{interpreter}" "$@"
"""


def prompt(name: str, body: str) -> str:
    """A root prompt with valid frontmatter (5 lines) followed by ``body``."""
    return f"---\nname: {name}\ndescription: Test prompt.\ninputs: []\n---\n{body}"


# =============================================================================
# Throw-away repository
# =============================================================================


@dataclass(frozen=True)
class GitRepository:
    """A temporary git repository driven through the real ``git`` CLI."""

    root: Path
    environment: dict[str, str]

    def git(self, *arguments: str, expect_success: bool = True) -> subprocess.CompletedProcess[str]:
        completed = subprocess.run(
            ["git", *arguments],
            cwd=self.root,
            env=self.environment,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if expect_success and completed.returncode != 0:
            raise AssertionError(
                f"git {' '.join(arguments)} failed ({completed.returncode}):\n"
                f"{completed.stdout}\n{completed.stderr}"
            )
        return completed

    def write(self, relative_path: str, content: str) -> None:
        path = self.root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content.encode("utf-8"))

    def commit(
        self, message: str, *pathspecs: str, expect_success: bool = True
    ) -> subprocess.CompletedProcess[str]:
        pathspec_arguments = ["--", *pathspecs] if pathspecs else []
        return self.git(
            "commit", "-q", "-m", message, *pathspec_arguments, expect_success=expect_success
        )

    def file_bytes_at(self, revision: str, relative_path: str) -> bytes:
        """Exact bytes of a file at a revision (``""`` for the index, as in ``git show :path``)."""
        completed = subprocess.run(
            ["git", "show", f"{revision}:{relative_path}"],
            cwd=self.root,
            env=self.environment,
            capture_output=True,
            check=True,
        )
        return completed.stdout

    def head_file_bytes(self, relative_path: str) -> bytes:
        return self.file_bytes_at("HEAD", relative_path)

    def head_manifest(self, relative_path: str) -> dict[str, dict[str, object]]:
        manifest: dict[str, dict[str, object]] = json.loads(self.head_file_bytes(relative_path))
        return manifest

    def commit_count(self) -> int:
        return int(self.git("rev-list", "--count", "HEAD").stdout.strip())

    def head_parent_count(self) -> int:
        """1 for an ordinary commit, 2 for a merge commit."""
        return len(self.git("rev-list", "--parents", "-n", "1", "HEAD").stdout.split()) - 1

    def merge_in_progress(self) -> bool:
        lookup = self.git("rev-parse", "--verify", "--quiet", "MERGE_HEAD", expect_success=False)
        return lookup.returncode == 0

    def fingerprint_at(self, revision: str, relative_path: str, name: str) -> str:
        manifest = json.loads(self.git("show", f"{revision}:{relative_path}").stdout)
        return str(manifest[name]["fingerprint"])

    def files_in_head_commit(self) -> list[str]:
        """Paths changed by the HEAD commit (``-z`` keeps names with spaces intact)."""
        output = self.git("show", "-z", "--name-only", "--format=", "HEAD").stdout
        return [path.strip("\n") for path in output.split("\0") if path.strip()]

    def reused_version_numbers(self, relative_path: str) -> dict[tuple[str, int], set[str]]:
        """``(name, version)`` pairs that stand for more than one fingerprint in history."""
        fingerprints_by_version: dict[tuple[str, int], set[str]] = {}

        for commit in self.git("rev-list", "HEAD").stdout.split():
            exists = self.git("cat-file", "-e", f"{commit}:{relative_path}", expect_success=False)
            if exists.returncode != 0:
                continue

            manifest_text = self.git("show", f"{commit}:{relative_path}").stdout
            for name, entry in json.loads(manifest_text).items():
                key = (name, int(entry["version"]))
                fingerprints_by_version.setdefault(key, set()).add(str(entry["fingerprint"]))

        return {
            key: fingerprints
            for key, fingerprints in fingerprints_by_version.items()
            if len(fingerprints) > 1
        }

    def status(self) -> list[str]:
        return self.git("status", "--porcelain").stdout.splitlines()

    def out_of_date_prompts_at_head(self, destination: Path) -> list[str]:
        """Extract HEAD into ``destination`` and run ``check_versions`` on it."""
        archive = subprocess.run(
            ["git", "archive", "--format=tar", "HEAD"],
            cwd=self.root,
            env=self.environment,
            capture_output=True,
            check=True,
        ).stdout
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar_file:
            tar_file.extractall(destination, filter="data")

        out_of_date: list[str] = []
        for prompts_dir in discover_prompt_directories(destination / "src"):
            out_of_date.extend(
                f"{prompts_dir.name}: {name}" for name in check_versions(prompts_dir)
            )
        return out_of_date


def isolated_git_environment(tmp_path: Path) -> dict[str, str]:
    """Inherited environment minus GIT_* variables, without global/system git config,
    and with a fake ``uv`` first on PATH."""
    environment = {
        key: value for key, value in os.environ.items() if not key.upper().startswith("GIT_")
    }

    empty_global_config = tmp_path / "empty-gitconfig"
    empty_global_config.write_text("", encoding="utf-8")
    environment["GIT_CONFIG_GLOBAL"] = str(empty_global_config)
    environment["GIT_CONFIG_NOSYSTEM"] = "1"

    fake_bin = tmp_path / "fake-bin"
    fake_bin.mkdir()
    fake_uv = fake_bin / "uv"
    fake_uv.write_bytes(
        FAKE_UV_TEMPLATE.format(interpreter=Path(sys.executable).as_posix()).encode("utf-8")
    )
    fake_uv.chmod(0o755)
    environment["PATH"] = f"{fake_bin}{os.pathsep}{environment.get('PATH', '')}"

    return environment


@pytest.fixture
def repository(tmp_path: Path) -> GitRepository:
    """An empty repository whose hooks directory holds copies of the real hooks."""
    hooks_directory = tmp_path / "hooks"
    hooks_directory.mkdir()
    for script_name in HOOK_COMMANDS:
        hook_copy = hooks_directory / script_name
        shutil.copyfile(HOOKS_DIRECTORY / script_name, hook_copy)
        hook_copy.chmod(0o755)

    repository_root = tmp_path / "repository"
    repository_root.mkdir()
    created = GitRepository(root=repository_root, environment=isolated_git_environment(tmp_path))

    created.git("init", "-q")
    created.git("config", "user.name", "Prompt Test")
    created.git("config", "user.email", "prompt-test@example.com")
    created.git("config", "core.autocrlf", "false")
    created.git("config", "core.hooksPath", hooks_directory.as_posix())
    return created


@pytest.fixture
def committed_repository(repository: GitRepository) -> GitRepository:
    """A repository whose first commit holds the coach prompt (v1) and a code file."""
    repository.write(COACH_TEMPLATE, prompt("coach", '{% include "fragments/persona.md.j2" %}\n'))
    repository.write(f"{BACKEND_PROMPTS}/fragments/persona.md.j2", "You are a coach.\n")
    repository.write(CODE_FILE, "VALUE = 1\n")
    repository.git("add", "-A")
    repository.commit("initial")
    return repository


# =============================================================================
# Hook script
# =============================================================================


@pytest.mark.parametrize(("script_name", "command"), HOOK_COMMANDS.items())
def test_hook_scripts_are_posix_sh_with_lf_line_endings(script_name: str, command: str) -> None:
    hook_bytes = (HOOKS_DIRECTORY / script_name).read_bytes()

    assert hook_bytes.startswith(b"#!/bin/sh\n")
    assert b"\r" not in hook_bytes
    assert f"exec uv run --no-sync python -m {VERSIONING_MODULE} {command}\n".encode() in hook_bytes


# =============================================================================
# Committing prompts
# =============================================================================


def test_two_prompts_directories_are_recorded_and_staged_in_one_commit(
    repository: GitRepository, tmp_path: Path
) -> None:
    repository.write(COACH_TEMPLATE, prompt("coach", '{% include "fragments/persona.md.j2" %}\n'))
    repository.write(f"{BACKEND_PROMPTS}/fragments/persona.md.j2", "You are a coach.\n")
    repository.write(f"{EVALS_PROMPTS}/judge.md.j2", prompt("judge", "Judge the answer.\n"))
    repository.git("add", "-A")

    result = repository.commit("add prompts")

    assert "coach: added at v1" in result.stderr
    assert "judge: added at v1" in result.stderr

    for manifest in (BACKEND_MANIFEST, EVALS_MANIFEST):
        manifest_bytes = repository.head_file_bytes(manifest)
        assert b"\r" not in manifest_bytes
        assert manifest_bytes.endswith(b"}\n")
        assert (repository.root / manifest).read_bytes() == manifest_bytes

    assert repository.head_manifest(BACKEND_MANIFEST)["coach"]["version"] == 1
    assert repository.head_manifest(EVALS_MANIFEST)["judge"]["version"] == 1
    assert repository.status() == []
    assert repository.out_of_date_prompts_at_head(tmp_path / "head") == []


def test_fragment_edit_bumps_the_including_prompt(
    committed_repository: GitRepository, tmp_path: Path
) -> None:
    committed_repository.write(f"{BACKEND_PROMPTS}/fragments/persona.md.j2", "Be strict.\n")
    committed_repository.git("add", "-A")

    result = committed_repository.commit("stricter persona")

    assert "coach: v1 -> v2" in result.stderr
    assert committed_repository.head_manifest(BACKEND_MANIFEST)["coach"]["version"] == 2
    assert committed_repository.status() == []
    assert committed_repository.out_of_date_prompts_at_head(tmp_path / "head") == []


def test_commit_without_prompt_changes_leaves_the_manifest_alone(
    committed_repository: GitRepository,
) -> None:
    manifest_before = committed_repository.head_file_bytes(BACKEND_MANIFEST)
    committed_repository.write(CODE_FILE, "VALUE = 2\n")
    committed_repository.git("add", CODE_FILE)

    committed_repository.commit("code only")

    assert committed_repository.head_file_bytes(BACKEND_MANIFEST) == manifest_before
    changed_files = committed_repository.git("show", "--name-only", "--format=", "HEAD").stdout
    assert changed_files.split() == [CODE_FILE]


# =============================================================================
# The index is versioned, not the working tree
# =============================================================================


def test_untracked_drafts_neither_block_nor_get_recorded(
    committed_repository: GitRepository, tmp_path: Path
) -> None:
    committed_repository.write(f"{BACKEND_PROMPTS}/draft.md.j2", prompt("draft", "Draft.\n"))
    committed_repository.write(
        f"{BACKEND_PROMPTS}/broken_draft.md.j2", prompt("broken_draft", "{% if %}")
    )
    committed_repository.write(CODE_FILE, "VALUE = 2\n")
    committed_repository.git("add", CODE_FILE)

    committed_repository.commit("unrelated change")

    assert committed_repository.commit_count() == 2
    assert set(committed_repository.head_manifest(BACKEND_MANIFEST)) == {"coach"}
    assert set(committed_repository.status()) == {
        f"?? {BACKEND_PROMPTS}/broken_draft.md.j2",
        f"?? {BACKEND_PROMPTS}/draft.md.j2",
    }
    assert committed_repository.out_of_date_prompts_at_head(tmp_path / "head") == []


def test_unstaged_prompt_edit_is_not_recorded(
    committed_repository: GitRepository, tmp_path: Path
) -> None:
    committed_repository.write(COACH_TEMPLATE, prompt("coach", "Unstaged rewrite.\n"))
    committed_repository.write(CODE_FILE, "VALUE = 2\n")
    committed_repository.git("add", CODE_FILE)

    committed_repository.commit("unrelated change")

    assert committed_repository.head_manifest(BACKEND_MANIFEST)["coach"]["version"] == 1
    assert committed_repository.status() == [f" M {COACH_TEMPLATE}"]
    assert committed_repository.out_of_date_prompts_at_head(tmp_path / "head") == []


def test_manual_record_before_commit_still_gets_the_manifest_staged(
    committed_repository: GitRepository, tmp_path: Path
) -> None:
    committed_repository.write(COACH_TEMPLATE, prompt("coach", "New wording.\n"))
    assert main(["record", "--root", str(committed_repository.root / "src")]) == 0
    committed_repository.git("add", COACH_TEMPLATE)  # the manifest is NOT staged by hand

    committed_repository.commit("reword coach")

    assert committed_repository.head_manifest(BACKEND_MANIFEST)["coach"]["version"] == 2
    assert committed_repository.status() == []
    assert committed_repository.out_of_date_prompts_at_head(tmp_path / "head") == []


def test_pathspec_commit_is_consistent_and_the_next_commit_heals_the_index(
    committed_repository: GitRepository, tmp_path: Path
) -> None:
    committed_repository.write(COACH_TEMPLATE, prompt("coach", "Pathspec wording.\n"))

    committed_repository.commit("pathspec commit", COACH_TEMPLATE)

    assert committed_repository.head_manifest(BACKEND_MANIFEST)["coach"]["version"] == 2
    assert committed_repository.out_of_date_prompts_at_head(tmp_path / "after-pathspec") == []

    pathspec_manifest = committed_repository.head_file_bytes(BACKEND_MANIFEST)

    # git leaves the real index with the pre-pathspec manifest (v1). The next
    # plain commit must restage HEAD's manifest unchanged: no version change,
    # no recorded_at rewrite, no manifest in the commit at all.
    committed_repository.write(CODE_FILE, "VALUE = 2\n")
    committed_repository.git("add", CODE_FILE)
    committed_repository.commit("next commit")

    assert committed_repository.head_file_bytes(BACKEND_MANIFEST) == pathspec_manifest
    assert committed_repository.files_in_head_commit() == [CODE_FILE]
    assert committed_repository.status() == []
    assert committed_repository.out_of_date_prompts_at_head(tmp_path / "after-next") == []


def test_edit_after_a_pathspec_commit_gets_a_new_number(
    committed_repository: GitRepository,
) -> None:
    committed_repository.write(COACH_TEMPLATE, prompt("coach", "Pathspec wording.\n"))
    committed_repository.commit("pathspec commit", COACH_TEMPLATE)

    committed_repository.write(COACH_TEMPLATE, prompt("coach", "Later wording.\n"))
    committed_repository.git("add", COACH_TEMPLATE)
    result = committed_repository.commit("plain commit")

    assert "coach: v2 -> v3" in result.stderr
    assert committed_repository.head_manifest(BACKEND_MANIFEST)["coach"]["version"] == 3
    assert committed_repository.reused_version_numbers(BACKEND_MANIFEST) == {}


def test_git_rm_of_the_manifest_continues_the_numbering(
    committed_repository: GitRepository, tmp_path: Path
) -> None:
    committed_repository.git("rm", "-q", BACKEND_MANIFEST)
    committed_repository.write(COACH_TEMPLATE, prompt("coach", "New wording.\n"))
    committed_repository.git("add", COACH_TEMPLATE)

    committed_repository.commit("edit after deleting the manifest")

    assert committed_repository.head_manifest(BACKEND_MANIFEST)["coach"]["version"] == 2
    assert committed_repository.reused_version_numbers(BACKEND_MANIFEST) == {}
    assert committed_repository.status() == []
    assert committed_repository.out_of_date_prompts_at_head(tmp_path / "head") == []


def test_staging_an_older_manifest_never_reuses_a_number(
    committed_repository: GitRepository,
) -> None:
    # Like resolving a manifest conflict with the older side: v2 is committed,
    # then the v1 manifest is staged again together with new content.
    committed_repository.write(COACH_TEMPLATE, prompt("coach", "Second wording.\n"))
    committed_repository.git("add", COACH_TEMPLATE)
    committed_repository.commit("v2")
    committed_repository.git("checkout", "HEAD~1", "--", BACKEND_MANIFEST)
    committed_repository.write(COACH_TEMPLATE, prompt("coach", "Third wording.\n"))
    committed_repository.git("add", COACH_TEMPLATE)

    committed_repository.commit("v3 on top of a stale manifest")

    assert committed_repository.head_manifest(BACKEND_MANIFEST)["coach"]["version"] == 3
    assert committed_repository.reused_version_numbers(BACKEND_MANIFEST) == {}


def test_manual_record_keeps_its_number_and_timestamp(committed_repository: GitRepository) -> None:
    committed_repository.write(COACH_TEMPLATE, prompt("coach", "Recorded by hand.\n"))
    assert main(["record", "--root", str(committed_repository.root / "src")]) == 0
    manually_recorded = (committed_repository.root / BACKEND_MANIFEST).read_bytes()
    committed_repository.git("add", "-A")

    committed_repository.commit("commit the manual record")

    assert committed_repository.head_file_bytes(BACKEND_MANIFEST) == manually_recorded


# =============================================================================
# Merges
# =============================================================================


def commit_prompt(repository: GitRepository, body: str, message: str) -> None:
    """Rewrite the coach prompt's body, stage it and commit through the hook."""
    repository.write(COACH_TEMPLATE, prompt("coach", body))
    repository.git("add", COACH_TEMPLATE)
    repository.commit(message)


def test_a_merge_never_reuses_a_version_of_the_merged_branch(
    committed_repository: GitRepository,
) -> None:
    repository = committed_repository
    repository.git("checkout", "-q", "-b", "feature")
    commit_prompt(repository, "Feature wording, first.\n", "feature v2")
    commit_prompt(repository, "Feature wording, second.\n", "feature v3")
    repository.git("checkout", "-q", "-")
    commit_prompt(repository, "Main wording.\n", "main v2")

    merge = repository.git("merge", "-q", "--no-edit", "feature", expect_success=False)
    assert merge.returncode != 0  # the prompt and the manifest both conflict

    # Resolve with the feature's OLDER content and main's ("ours") manifest:
    # v3 already means the feature's second wording, so v3 must not be reused.
    repository.write(COACH_TEMPLATE, prompt("coach", "Feature wording, first.\n"))
    repository.git("checkout", "--ours", "--", BACKEND_MANIFEST)
    repository.git("add", COACH_TEMPLATE, BACKEND_MANIFEST)
    repository.commit("merge feature")

    merged_entry = repository.head_manifest(BACKEND_MANIFEST)["coach"]
    assert repository.head_parent_count() == 2
    assert merged_entry["version"] == 4
    assert merged_entry["fingerprint"] == repository.fingerprint_at(
        "feature~1", BACKEND_MANIFEST, "coach"
    )
    # Only the collision that parallel branches made before the merge (v2).
    assert set(repository.reused_version_numbers(BACKEND_MANIFEST)) == {("coach", 2)}


def test_an_automatic_merge_with_current_versions_is_committed_directly(
    committed_repository: GitRepository, tmp_path: Path
) -> None:
    repository = committed_repository
    repository.git("checkout", "-q", "-b", "feature")
    commit_prompt(repository, "Feature wording.\n", "feature v2")
    repository.git("checkout", "-q", "-")
    repository.write(CODE_FILE, "VALUE = 2\n")
    repository.git("add", CODE_FILE)
    repository.commit("main edits code")

    merge = repository.git("merge", "--no-edit", "feature")

    assert "pre-merge-commit" not in merge.stderr
    assert repository.head_parent_count() == 2
    assert not repository.merge_in_progress()
    assert repository.head_manifest(BACKEND_MANIFEST)["coach"]["version"] == 2
    assert repository.status() == []
    assert repository.out_of_date_prompts_at_head(tmp_path / "head") == []


def test_an_automatic_merge_with_stale_versions_is_left_for_git_commit(
    committed_repository: GitRepository, tmp_path: Path
) -> None:
    repository = committed_repository
    five_lines = "First line.\nSecond line.\nThird line.\nFourth line.\nFifth line.\n"
    commit_prompt(repository, five_lines, "multi-line coach v2")
    repository.git("checkout", "-q", "-b", "feature")
    commit_prompt(repository, five_lines.replace("Fifth", "Feature fifth"), "feature v3")
    repository.git("checkout", "-q", "-")
    commit_prompt(repository, five_lines.replace("First", "Main first"), "main v3")

    # The prompt merges cleanly and "-X theirs" settles the manifest conflict
    # with the feature's entry, which is stale for the merged prompt. git
    # would commit that on its own; pre-merge-commit must stop it.
    merge = repository.git("merge", "--no-edit", "-X", "theirs", "feature", expect_success=False)

    assert merge.returncode != 0
    assert "pre-merge-commit: merge not committed, the merged prompt versions are stale" in (
        merge.stderr
    )
    assert f"  {BACKEND_MANIFEST}\n" in merge.stderr
    assert repository.merge_in_progress()
    assert repository.commit_count() == 3

    # pre-merge-commit only checks: the merged manifest is still the feature's,
    # in the index and in the working tree.
    feature_manifest = repository.file_bytes_at("feature", BACKEND_MANIFEST)
    assert repository.file_bytes_at("", BACKEND_MANIFEST) == feature_manifest
    assert (repository.root / BACKEND_MANIFEST).read_bytes() == feature_manifest

    # Finishing the merge runs pre-commit, which numbers above both parents.
    repository.commit("merge feature")

    assert repository.head_parent_count() == 2
    assert not repository.merge_in_progress()
    assert repository.head_manifest(BACKEND_MANIFEST)["coach"]["version"] == 4
    assert set(repository.reused_version_numbers(BACKEND_MANIFEST)) == {("coach", 3)}
    assert repository.status() == []
    assert repository.out_of_date_prompts_at_head(tmp_path / "head") == []


# =============================================================================
# Invalid staged prompts abort the commit
# =============================================================================


@pytest.mark.parametrize(
    ("staged_files", "expected_message_part"),
    [
        pytest.param(
            {COACH_TEMPLATE: prompt("coach", "Line one.\n{% if %}\n")},
            "coach.md.j2, line 7",
            id="syntax-error-with-file-line",
        ),
        pytest.param(
            {COACH_TEMPLATE: "No frontmatter any more.\n"},
            "root prompts must have frontmatter",
            id="root-without-frontmatter",
        ),
        pytest.param(
            {
                COACH_TEMPLATE: prompt("coach", '{% include "fragments/a.md.j2" %}'),
                f"{BACKEND_PROMPTS}/fragments/a.md.j2": '{% include "fragments/b.md.j2" %}',
                f"{BACKEND_PROMPTS}/fragments/b.md.j2": '{% include "fragments/a.md.j2" %}',
            },
            "include cycle: fragments/a.md.j2 -> fragments/b.md.j2 -> fragments/a.md.j2",
            id="include-cycle",
        ),
        pytest.param(
            {COACH_TEMPLATE: prompt("coach", '{% include "fragments\\\\persona.md.j2" %}')},
            "does not exist",
            id="backslash-include",
        ),
    ],
)
def test_staged_invalid_prompt_aborts_the_commit(
    committed_repository: GitRepository,
    staged_files: dict[str, str],
    expected_message_part: str,
) -> None:
    for relative_path, content in staged_files.items():
        committed_repository.write(relative_path, content)
    committed_repository.git("add", "-A")

    result = committed_repository.commit("broken", expect_success=False)

    assert result.returncode != 0
    assert "commit aborted, a staged prompt file is invalid" in result.stderr
    assert f"in {BACKEND_PROMPTS}: " in result.stderr
    assert expected_message_part in result.stderr
    assert committed_repository.commit_count() == 1


def test_an_abort_leaves_every_working_tree_manifest_untouched(repository: GitRepository) -> None:
    # Two directories: the backend one is planned first (sorted), the evals
    # one fails. Nothing may be written before every directory succeeded.
    repository.write(COACH_TEMPLATE, prompt("coach", "One.\n"))
    repository.write(f"{EVALS_PROMPTS}/judge.md.j2", prompt("judge", "Judge.\n"))
    repository.git("add", "-A")
    repository.commit("initial")
    backend_manifest_before = (repository.root / BACKEND_MANIFEST).read_bytes()

    repository.write(COACH_TEMPLATE, prompt("coach", "Two.\n"))
    repository.write(f"{EVALS_PROMPTS}/judge.md.j2", prompt("judge", "{% if %}"))
    repository.git("add", "-A")
    result = repository.commit("broken evals prompt", expect_success=False)

    assert result.returncode != 0
    assert f"in {EVALS_PROMPTS}: " in result.stderr
    assert (repository.root / BACKEND_MANIFEST).read_bytes() == backend_manifest_before
    assert set(repository.status()) == {
        f"M  {COACH_TEMPLATE}",
        f'M  "{EVALS_PROMPTS}/judge.md.j2"',  # porcelain quotes paths with spaces
    }


def test_a_malformed_staged_manifest_aborts_with_a_manifest_remedy(
    committed_repository: GitRepository,
) -> None:
    committed_repository.write(BACKEND_MANIFEST, "{not json")
    committed_repository.git("add", BACKEND_MANIFEST)

    result = committed_repository.commit("broken manifest", expect_success=False)

    assert result.returncode != 0
    assert committed_repository.commit_count() == 1
    assert "commit aborted, a staged prompt version manifest is invalid" in result.stderr
    assert (
        f"in {BACKEND_PROMPTS}: prompt_versions.json: invalid prompt version manifest"
        in result.stderr
    )
    assert "git rm <file>" in result.stderr
    assert "at HEAD" not in result.stderr
    assert "prompt-versions-" not in result.stderr
    assert tempfile.gettempdir() not in result.stderr


def test_a_malformed_manifest_at_head_does_not_block_its_repair(
    committed_repository: GitRepository, tmp_path: Path
) -> None:
    valid_manifest = committed_repository.head_file_bytes(BACKEND_MANIFEST)

    # Conflict markers committed past the hook, e.g. during a rebase.
    committed_repository.write(BACKEND_MANIFEST, "<<<<<<< HEAD\n{}\n=======\n{}\n>>>>>>> feature\n")
    committed_repository.git("add", BACKEND_MANIFEST)
    committed_repository.git("commit", "-q", "--no-verify", "-m", "corrupt manifest")

    # Repair it (stage the last valid manifest) together with a prompt edit.
    (committed_repository.root / BACKEND_MANIFEST).write_bytes(valid_manifest)
    committed_repository.write(COACH_TEMPLATE, prompt("coach", "Edited after the repair.\n"))
    committed_repository.git("add", "-A")

    result = committed_repository.commit("repair the manifest")

    assert result.stderr.count("warning:") == 1
    assert f"pre-commit: warning: ignoring {BACKEND_MANIFEST} at HEAD" in result.stderr
    assert committed_repository.head_manifest(BACKEND_MANIFEST)["coach"]["version"] == 2
    assert committed_repository.status() == []
    assert committed_repository.out_of_date_prompts_at_head(tmp_path / "head") == []


# =============================================================================
# Hook command errors (in-process)
# =============================================================================


def test_hook_outside_a_repository_exits_two(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for key in list(os.environ):
        if key.upper().startswith("GIT_"):
            monkeypatch.delenv(key)
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    outside = tmp_path / "not-a-repository"
    outside.mkdir()
    monkeypatch.chdir(outside)

    exit_code = main(["hook"])

    assert exit_code == 2
    assert "git failed while versioning prompts" in capsys.readouterr().err


@pytest.mark.parametrize("command", HOOK_COMMANDS.values())
def test_hooks_reject_an_absolute_root(
    command: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    exit_code = main([command, "--root", str(tmp_path)])

    assert exit_code == 2
    assert "relative to the repository root" in capsys.readouterr().err
