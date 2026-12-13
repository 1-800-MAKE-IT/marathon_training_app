"""Minimal typed wrapper over the git commands the prompt-versions pre-commit hook needs.

Why this exists
---------------
A commit records what is in git's *index*, not what is in the working tree.
The pre-commit hook must therefore version the staged templates (untracked
drafts and unstaged edits must neither block nor leak into a commit), and it
must continue the version numbering of ``HEAD``. This module reads the index
and ``HEAD`` and stages files through the ``git`` CLI. It knows nothing about
prompts: callers decide which paths matter.

Every command runs with the caller's environment inherited unchanged. That
matters: during ``git commit <pathspec>`` git points ``GIT_INDEX_FILE`` at a
temporary index, and these commands must read and stage into that one.

Contract
--------
``GitCommandError(Exception)``
    ``git`` is not installed, or a git command failed. The message contains
    the command and git's stderr.

``find_repository_root(start: Path) -> Path``
    Top-level directory of the working tree containing ``start``
    (``git rev-parse --show-toplevel``).

``list_index_files(repository_root: Path) -> list[PurePosixPath]``
    Every path in the index, relative to the repository root
    (``git ls-files -z``; NUL-separated, so any file name is safe).

``checkout_index_files(repository_root, paths, destination) -> None``
    Writes the *index* content of ``paths`` under ``destination`` keeping their
    relative layout (``git checkout-index -z --stdin --prefix=``). Paths are
    passed on stdin, NUL-separated, so neither file names nor command-line
    length limits are an issue. No-op for an empty list.

``read_committed_file(repository_root, path, revision="HEAD") -> bytes | None``
    The raw blob of ``path`` (relative to the repository root) at
    ``revision``, or ``None`` when the revision does not exist yet (the first
    commit) or has no such file (``git rev-parse --verify --quiet`` then
    ``git cat-file blob``). Blobs are returned as stored, without any
    line-ending conversion.

``stage_files(repository_root, paths) -> None``
    ``git add`` of exactly ``paths`` (literal pathspecs, no globbing). Staging
    an unchanged file is a no-op in git. No-op for an empty list.

What this module deliberately does not do
-----------------------------------------
* It never commits, never changes configuration and never touches files other
  than those it is asked to check out or stage.
"""

import subprocess
from collections.abc import Sequence
from pathlib import Path, PurePosixPath

# =============================================================================
# Errors
# =============================================================================


class GitCommandError(Exception):
    """``git`` is missing or one of its commands failed."""


# =============================================================================
# Running git
# =============================================================================

# ``git rev-parse --verify --quiet`` exits with this code (and prints nothing)
# when the object does not exist; real failures use other codes (e.g. 128).
_OBJECT_NOT_FOUND_EXIT_CODE = 1


def _run_git_process(
    repository_root: Path,
    arguments: Sequence[str],
    standard_input: bytes | None = None,
) -> subprocess.CompletedProcess[bytes]:
    """Run ``git <arguments>`` in ``repository_root`` without judging its exit code."""

    # A fixed executable with an argument list (no shell), so nothing in a file
    # name can be interpreted as a command.
    try:
        return subprocess.run(
            ["git", *arguments],
            cwd=repository_root,
            input=standard_input,
            capture_output=True,
            check=False,
        )
    except FileNotFoundError as exception:
        raise GitCommandError("'git' was not found on PATH") from exception


def _command_failure(completed: subprocess.CompletedProcess[bytes]) -> GitCommandError:
    """Build the error describing a failed git command."""
    command_text = " ".join(str(argument) for argument in completed.args)
    error_output = completed.stderr.decode("utf-8", errors="replace").strip()
    return GitCommandError(
        f"'{command_text}' failed with exit code {completed.returncode}: {error_output}"
    )


def _run_git(
    repository_root: Path,
    arguments: Sequence[str],
    standard_input: bytes | None = None,
) -> bytes:
    """Run ``git <arguments>`` in ``repository_root`` and return its raw stdout."""
    completed = _run_git_process(repository_root, arguments, standard_input)
    if completed.returncode != 0:
        raise _command_failure(completed)
    return completed.stdout


# =============================================================================
# Commands
# =============================================================================


def find_repository_root(start: Path) -> Path:
    """Return the top-level directory of the working tree that contains ``start``."""
    output = _run_git(start, ["rev-parse", "--show-toplevel"])
    return Path(output.decode("utf-8").rstrip("\r\n"))


def list_index_files(repository_root: Path) -> list[PurePosixPath]:
    """Return every path in the index, relative to the repository root."""
    output = _run_git(repository_root, ["ls-files", "-z"])
    raw_paths = output.decode("utf-8").split("\0")
    return [PurePosixPath(raw_path) for raw_path in raw_paths if raw_path]


def checkout_index_files(
    repository_root: Path,
    paths: Sequence[PurePosixPath],
    destination: Path,
) -> None:
    """Write the index content of ``paths`` under ``destination``, keeping their layout."""
    if not paths:
        return

    # ``--prefix`` is prepended verbatim, so it must end with a separator.
    prefix = f"{destination.as_posix()}/"
    standard_input = "\0".join(path.as_posix() for path in paths).encode("utf-8")
    _run_git(
        repository_root,
        ["checkout-index", f"--prefix={prefix}", "-z", "--stdin"],
        standard_input=standard_input,
    )


def read_committed_file(
    repository_root: Path,
    path: PurePosixPath,
    revision: str = "HEAD",
) -> bytes | None:
    """Return the blob of ``path`` at ``revision``, or ``None`` if either does not exist."""
    object_name = f"{revision}:{path.as_posix()}"

    lookup = _run_git_process(repository_root, ["rev-parse", "--verify", "--quiet", object_name])
    if lookup.returncode == _OBJECT_NOT_FOUND_EXIT_CODE:
        return None
    if lookup.returncode != 0:
        raise _command_failure(lookup)

    return _run_git(repository_root, ["cat-file", "blob", object_name])


def stage_files(repository_root: Path, paths: Sequence[PurePosixPath]) -> None:
    """``git add`` exactly ``paths`` (relative to the repository root)."""
    if not paths:
        return

    literal_pathspecs = [f":(literal){path.as_posix()}" for path in paths]
    _run_git(repository_root, ["add", "--", *literal_pathspecs])
