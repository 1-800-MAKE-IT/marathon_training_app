"""Architecture test: every prompt version under ``src/`` is recorded in its manifest.

Why this test exists
--------------------
Each ``prompts/`` directory carries a committed ``prompt_versions.json`` that
maps every root prompt to a version number and a fingerprint of its content
(including the fragments it includes). Responses and eval reports quote those
versions (``coach_system@v3``), so they are only trustworthy if the manifest
matches the templates that were actually committed.

The ``.githooks/pre-commit`` hook keeps the manifests up to date automatically.
But a commit can bypass it: the hook was never enabled in that clone
(``git config core.hooksPath .githooks``), ``git commit --no-verify`` was used,
or only part of a prompt edit was staged. This test catches all of those: for
every prompts directory discovered under ``src/``, ``check_versions`` must
report nothing out of date.

Contract
--------
* Discovers prompts directories with
  ``discover_prompt_directories(<repository>/src)``.
* Fails, listing ``<directory>: <prompt name>`` pairs, if any prompt is stale,
  unrecorded, or recorded but deleted.
* Passes vacuously while no prompts directory exists yet. The checker itself is
  unit-tested in ``tests/unit/utils/prompts/test_versioning.py``, so a vacuous
  pass here cannot hide a broken checker.

How to fix a failure
--------------------
Run ``uv run python -m marathon_coach.utils.prompts.versioning record`` and
commit the updated manifests (and enable the hook so it does not recur).
"""

from pathlib import Path

from marathon_coach.utils.prompts.versioning import check_versions, discover_prompt_directories

# =============================================================================
# Locations
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOURCE_ROOT = PROJECT_ROOT / "src"


# =============================================================================
# Test
# =============================================================================


def test_every_prompt_version_is_recorded() -> None:
    out_of_date: list[str] = []

    for prompts_dir in discover_prompt_directories(SOURCE_ROOT):
        relative_directory = prompts_dir.relative_to(PROJECT_ROOT).as_posix()
        out_of_date.extend(f"{relative_directory}: {name}" for name in check_versions(prompts_dir))

    assert not out_of_date, (
        "Prompt versions are out of date (was the pre-commit hook skipped?):\n"
        + "\n".join(out_of_date)
        + "\nRun: uv run python -m marathon_coach.utils.prompts.versioning record"
    )
