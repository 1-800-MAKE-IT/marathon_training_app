"""Unit tests for ``marathon_coach.utils.prompts.versioning``.

Contract under test
-------------------
Fingerprints
    * Stable for unchanged files; CRLF and LF checkouts agree.
    * Cover the root source (frontmatter included) and every transitively
      included template: editing a nested fragment changes the fingerprint of
      every prompt that includes it, and of no other prompt.
    * Missing, escaping, backslash or dynamic includes, include cycles, invalid
      syntax (with file line), and roots that break the root-prompt rule
      (no frontmatter, name != stem) raise ``PromptFormatError``.
    * Shared dependencies (diamonds) are not cycles; a BOM does not change the
      fingerprint.
Manifest and recording
    * ``record_versions`` adds new prompts at v1, bumps changed ones, drops
      deleted ones, keeps unchanged entries (and their ``recorded_at``), and
      returns the changes sorted by name.
    * The manifest bytes are deterministic (sorted keys, 2-space indent, LF,
      trailing newline) and the file is not rewritten when nothing changed.
    * A malformed manifest raises ``PromptManifestError`` (a
      ``PromptFormatError``) naming ``prompt_versions.json``, never a
      filesystem path.
Version assignment
    * ``next_manifest`` keeps a matching baseline entry (timestamp included),
      adopts a matching staged entry only when it continues the baseline's
      numbering, and otherwise numbers new content above every known version.
    * With two baselines (``HEAD`` and ``MERGE_HEAD``): a matching entry is
      kept only at the highest baseline number (``HEAD`` first on a tie), a
      staged entry only above it, and new numbers go above every baseline.
    * ``describe_changes`` reports added / changed / removed, sorted by name.
Checking and discovery
    * ``check_versions`` reports stale, missing and orphaned entries.
    * ``discover_prompt_directories`` finds ``prompts`` directories holding at
      least one top-level template (``root`` itself included), and nothing else;
      the directory name is case-sensitive (``Prompts`` is not one).
CLI
    * ``main(["record", ...])`` prints exactly the rewritten manifest paths on
      stdout and exits 0; ``main(["check", ...])`` lists out-of-date prompts and
      exits 1 (0 when clean); errors exit 2.

All tests build prompts directories under ``tmp_path`` and use a fixed clock.
"""

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from marathon_coach.utils.prompts.errors import PromptFormatError, PromptManifestError
from marathon_coach.utils.prompts.versioning import (
    PromptVersionChange,
    PromptVersionEntry,
    check_versions,
    compute_fingerprint,
    compute_fingerprints,
    describe_changes,
    discover_prompt_directories,
    load_manifest,
    main,
    manifest_path,
    next_manifest,
    parse_manifest,
    record_versions,
)

# =============================================================================
# Fixtures and helpers
# =============================================================================

FIRST_TIME = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
SECOND_TIME = datetime(2026, 2, 1, 12, 0, tzinfo=UTC)


def first_clock() -> datetime:
    return FIRST_TIME


def second_clock() -> datetime:
    return SECOND_TIME


def write_template(
    prompts_dir: Path, template_name: str, content: str, newline: str = "\n"
) -> None:
    """Write ``content`` (authored with ``\\n``) using the given line ending."""
    template_path = prompts_dir / template_name
    template_path.parent.mkdir(parents=True, exist_ok=True)
    template_path.write_text(content, encoding="utf-8", newline=newline)


def frontmatter(name: str) -> str:
    return f"---\nname: {name}\ndescription: Test prompt.\ninputs: []\n---\n"


def build_prompt_tree(prompts_dir: Path, newline: str = "\n") -> None:
    """Create: coach -> rules -> safety (nested), research -> safety, standalone."""
    write_template(prompts_dir, "fragments/safety.md.j2", "Never give medical advice.\n", newline)
    write_template(
        prompts_dir,
        "fragments/rules.md.j2",
        '# Rules\n{% include "fragments/safety.md.j2" %}',
        newline,
    )
    write_template(
        prompts_dir,
        "coach.md.j2",
        frontmatter("coach") + '{% include "fragments/rules.md.j2" %}\n',
        newline,
    )
    write_template(
        prompts_dir,
        "research.md.j2",
        frontmatter("research") + '{% include "fragments/safety.md.j2" %}\n',
        newline,
    )
    write_template(prompts_dir, "standalone.md.j2", frontmatter("standalone") + "Alone.\n", newline)


@pytest.fixture
def prompts_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "prompts"
    build_prompt_tree(directory)
    return directory


# =============================================================================
# Fingerprints
# =============================================================================


def test_fingerprints_are_stable_sha256_hex_digests(prompts_dir: Path) -> None:
    first = compute_fingerprints(prompts_dir)
    second = compute_fingerprints(prompts_dir)

    assert first == second
    assert set(first) == {"coach", "research", "standalone"}
    assert all(len(fingerprint) == 64 for fingerprint in first.values())
    assert len(set(first.values())) == 3


def test_crlf_and_lf_checkouts_have_equal_fingerprints(tmp_path: Path) -> None:
    lf_dir = tmp_path / "lf" / "prompts"
    crlf_dir = tmp_path / "crlf" / "prompts"
    build_prompt_tree(lf_dir, newline="\n")
    build_prompt_tree(crlf_dir, newline="\r\n")

    assert b"\r\n" in (crlf_dir / "coach.md.j2").read_bytes()
    assert compute_fingerprints(lf_dir) == compute_fingerprints(crlf_dir)


def test_nested_fragment_change_changes_every_including_prompt(prompts_dir: Path) -> None:
    before = compute_fingerprints(prompts_dir)

    write_template(prompts_dir, "fragments/safety.md.j2", "Never diagnose injuries.\n")
    after = compute_fingerprints(prompts_dir)

    assert after["coach"] != before["coach"]  # coach -> rules -> safety
    assert after["research"] != before["research"]  # research -> safety
    assert after["standalone"] == before["standalone"]


def test_frontmatter_change_changes_the_fingerprint(prompts_dir: Path) -> None:
    before = compute_fingerprint(prompts_dir, "standalone")

    write_template(
        prompts_dir,
        "standalone.md.j2",
        "---\nname: standalone\ndescription: Reworded.\ninputs: []\n---\nAlone.\n",
    )

    assert compute_fingerprint(prompts_dir, "standalone") != before


def test_byte_order_mark_does_not_change_the_fingerprint(tmp_path: Path) -> None:
    plain_dir = tmp_path / "plain" / "prompts"
    bom_dir = tmp_path / "bom" / "prompts"
    build_prompt_tree(plain_dir)
    build_prompt_tree(bom_dir)
    coach_path = bom_dir / "coach.md.j2"
    coach_path.write_bytes(b"\xef\xbb\xbf" + coach_path.read_bytes())

    assert compute_fingerprints(plain_dir) == compute_fingerprints(bom_dir)


@pytest.mark.parametrize(
    ("fragments", "expected_cycle"),
    [
        pytest.param(
            {
                "fragments/a.md.j2": '{% include "fragments/b.md.j2" %}',
                "fragments/b.md.j2": '{% include "fragments/a.md.j2" %}',
            },
            "include cycle: fragments/a.md.j2 -> fragments/b.md.j2 -> fragments/a.md.j2",
            id="two-fragments",
        ),
        pytest.param(
            {"fragments/a.md.j2": '{% include "fragments/a.md.j2" %}'},
            "include cycle: fragments/a.md.j2 -> fragments/a.md.j2",
            id="self-include",
        ),
    ],
)
def test_include_cycles_are_rejected(
    tmp_path: Path, fragments: dict[str, str], expected_cycle: str
) -> None:
    prompts_dir = tmp_path / "prompts"
    for template_name, content in fragments.items():
        write_template(prompts_dir, template_name, content)
    write_template(
        prompts_dir, "loop.md.j2", frontmatter("loop") + '{% include "fragments/a.md.j2" %}'
    )

    with pytest.raises(PromptFormatError, match=expected_cycle):
        compute_fingerprint(prompts_dir, "loop")


def test_shared_dependency_is_not_a_cycle(tmp_path: Path) -> None:
    prompts_dir = tmp_path / "prompts"
    write_template(prompts_dir, "fragments/shared.md.j2", "Shared.\n")
    write_template(prompts_dir, "fragments/left.md.j2", '{% include "fragments/shared.md.j2" %}')
    write_template(prompts_dir, "fragments/right.md.j2", '{% include "fragments/shared.md.j2" %}')
    write_template(
        prompts_dir,
        "diamond.md.j2",
        frontmatter("diamond")
        + '{% include "fragments/left.md.j2" %}{% include "fragments/right.md.j2" %}',
    )

    assert len(compute_fingerprint(prompts_dir, "diamond")) == 64


@pytest.mark.parametrize(
    ("body", "expected_message_part"),
    [
        pytest.param(
            '{% include "fragments/gone.md.j2" %}', "does not exist", id="missing-include"
        ),
        pytest.param('{% include "../outside.md.j2" %}', "does not exist", id="escaping-include"),
        pytest.param(
            '{% include "fragments\\\\safety.md.j2" %}', "does not exist", id="backslash-include"
        ),
        pytest.param("{% include fragment_name %}", "dynamic", id="dynamic-include"),
        pytest.param(
            "ok\n{% if %}", r"invalid Jinja syntax in broken\.md\.j2, line 7", id="syntax-error"
        ),
    ],
)
def test_unfingerprintable_templates_raise_format_error(
    tmp_path: Path, body: str, expected_message_part: str
) -> None:
    prompts_dir = tmp_path / "prompts"
    (tmp_path / "outside.md.j2").write_text("secret", encoding="utf-8")
    write_template(prompts_dir, "fragments/safety.md.j2", "Safety.\n")
    write_template(prompts_dir, "broken.md.j2", frontmatter("broken") + body)

    with pytest.raises(PromptFormatError, match=expected_message_part):
        compute_fingerprint(prompts_dir, "broken")


@pytest.mark.parametrize(
    ("content", "expected_message_part"),
    [
        pytest.param("No frontmatter.\n", "must have frontmatter", id="no-frontmatter"),
        pytest.param(
            frontmatter("other") + "Body\n", "must equal the file stem", id="name-mismatch"
        ),
    ],
)
def test_unrenderable_root_prompts_cannot_be_recorded(
    prompts_dir: Path, content: str, expected_message_part: str
) -> None:
    write_template(prompts_dir, "invalid.md.j2", content)

    with pytest.raises(PromptFormatError, match=expected_message_part):
        record_versions(prompts_dir, clock=first_clock)

    assert not manifest_path(prompts_dir).exists()


# =============================================================================
# Recording
# =============================================================================


def test_first_record_adds_every_prompt_at_version_one(prompts_dir: Path) -> None:
    changes = record_versions(prompts_dir, clock=first_clock)

    assert changes == [
        PromptVersionChange(name="coach", previous_version=None, new_version=1, kind="added"),
        PromptVersionChange(name="research", previous_version=None, new_version=1, kind="added"),
        PromptVersionChange(name="standalone", previous_version=None, new_version=1, kind="added"),
    ]

    fingerprints = compute_fingerprints(prompts_dir)
    assert load_manifest(prompts_dir) == {
        name: PromptVersionEntry(version=1, fingerprint=fingerprint, recorded_at=FIRST_TIME)
        for name, fingerprint in fingerprints.items()
    }


def test_nested_fragment_change_bumps_every_including_prompt(prompts_dir: Path) -> None:
    record_versions(prompts_dir, clock=first_clock)
    write_template(prompts_dir, "fragments/safety.md.j2", "Never diagnose injuries.\n")

    changes = record_versions(prompts_dir, clock=second_clock)

    assert changes == [
        PromptVersionChange(name="coach", previous_version=1, new_version=2, kind="changed"),
        PromptVersionChange(name="research", previous_version=1, new_version=2, kind="changed"),
    ]

    manifest = load_manifest(prompts_dir)
    assert manifest["coach"].version == 2
    assert manifest["coach"].recorded_at == SECOND_TIME
    assert manifest["coach"].fingerprint == compute_fingerprint(prompts_dir, "coach")
    assert manifest["research"].version == 2

    # Unchanged entries keep their original version and timestamp.
    assert manifest["standalone"].version == 1
    assert manifest["standalone"].recorded_at == FIRST_TIME


def test_added_changed_and_removed_in_one_run(prompts_dir: Path) -> None:
    record_versions(prompts_dir, clock=first_clock)

    write_template(prompts_dir, "standalone.md.j2", frontmatter("standalone") + "Edited.\n")
    write_template(prompts_dir, "brand_new.md.j2", frontmatter("brand_new") + "New.\n")
    (prompts_dir / "research.md.j2").unlink()

    changes = record_versions(prompts_dir, clock=second_clock)

    assert changes == [
        PromptVersionChange(name="brand_new", previous_version=None, new_version=1, kind="added"),
        PromptVersionChange(name="research", previous_version=1, new_version=None, kind="removed"),
        PromptVersionChange(name="standalone", previous_version=1, new_version=2, kind="changed"),
    ]
    assert sorted(load_manifest(prompts_dir)) == ["brand_new", "coach", "standalone"]


def test_record_without_changes_does_not_rewrite_the_manifest(prompts_dir: Path) -> None:
    record_versions(prompts_dir, clock=first_clock)
    path = manifest_path(prompts_dir)

    # Make any rewrite detectable even on file systems with coarse mtimes.
    path.write_bytes(path.read_bytes() + b"\n")
    bytes_before = path.read_bytes()

    changes = record_versions(prompts_dir, clock=second_clock)

    assert changes == []
    assert path.read_bytes() == bytes_before


def test_record_without_prompts_or_manifest_writes_nothing(tmp_path: Path) -> None:
    empty_dir = tmp_path / "prompts"
    empty_dir.mkdir()

    assert record_versions(empty_dir, clock=first_clock) == []
    assert not manifest_path(empty_dir).exists()


def test_manifest_bytes_are_deterministic(tmp_path: Path) -> None:
    first_dir = tmp_path / "first" / "prompts"
    second_dir = tmp_path / "second" / "prompts"
    build_prompt_tree(first_dir, newline="\n")
    build_prompt_tree(second_dir, newline="\r\n")

    record_versions(first_dir, clock=first_clock)
    record_versions(second_dir, clock=first_clock)

    manifest_bytes = manifest_path(first_dir).read_bytes()
    assert manifest_bytes == manifest_path(second_dir).read_bytes()
    assert manifest_bytes.endswith(b"}\n")
    assert b"\r\n" not in manifest_bytes

    # Canonical form: sorted keys at every level, 2-space indent, final newline.
    payload = json.loads(manifest_bytes)
    assert manifest_bytes.decode("utf-8") == json.dumps(payload, indent=2, sort_keys=True) + "\n"
    assert payload["coach"] == {
        "fingerprint": compute_fingerprint(first_dir, "coach"),
        "recorded_at": "2026-01-01T12:00:00Z",
        "version": 1,
    }


@pytest.mark.parametrize(
    "manifest_text",
    [
        pytest.param("{not json", id="invalid-json"),
        pytest.param("[]", id="not-an-object"),
        pytest.param(
            '{"coach": {"version": 0, "fingerprint": "x", "recorded_at": "2026-01-01T00:00:00Z"}}',
            id="version-zero",
        ),
        pytest.param(
            '{"coach": {"version": 1, "fingerprint": "x", "recorded_at": "2026-01-01T00:00:00"}}',
            id="naive-timestamp",
        ),
        pytest.param(
            '{"coach": {"version": 1, "fingerprint": "x", "recorded_at": "2026-01-01T00:00:00Z",'
            ' "extra": 1}}',
            id="unknown-field",
        ),
    ],
)
def test_malformed_manifest_raises_manifest_error(prompts_dir: Path, manifest_text: str) -> None:
    manifest_path(prompts_dir).write_text(manifest_text, encoding="utf-8")

    with pytest.raises(PromptManifestError, match="invalid prompt version manifest") as raised:
        load_manifest(prompts_dir)

    # Named relative to its prompts directory, never by a filesystem path.
    assert str(raised.value).startswith("prompt_versions.json: ")
    assert str(prompts_dir) not in str(raised.value)


def test_manifest_error_is_a_format_error() -> None:
    with pytest.raises(PromptFormatError, match=r"^prompt_versions\.json: invalid"):
        parse_manifest(b"[]")


# =============================================================================
# Version assignment (the numbering rule)
# =============================================================================


def entry(version: int, fingerprint: str, recorded_at: datetime = FIRST_TIME) -> PromptVersionEntry:
    return PromptVersionEntry(version=version, fingerprint=fingerprint, recorded_at=recorded_at)


def test_next_manifest_keeps_a_matching_baseline_entry_with_its_timestamp() -> None:
    baseline = {"coach": entry(3, "f3")}
    staged = {"coach": entry(1, "f1", SECOND_TIME)}

    updated = next_manifest({"coach": "f3"}, [baseline], SECOND_TIME, staged=staged)

    assert updated == {"coach": entry(3, "f3", FIRST_TIME)}


def test_next_manifest_adopts_a_staged_entry_that_continues_the_baseline() -> None:
    # A manual ``record`` staged v2 for the new content: keep its number and time.
    baseline = {"coach": entry(1, "f1")}
    staged = {"coach": entry(2, "f2", SECOND_TIME)}

    updated = next_manifest({"coach": "f2"}, [baseline], FIRST_TIME, staged=staged)

    assert updated == {"coach": entry(2, "f2", SECOND_TIME)}


@pytest.mark.parametrize("baselines", [[], [{}], [{}, {}]], ids=["none", "empty", "two-empty"])
def test_next_manifest_adopts_a_staged_entry_when_no_baseline_has_the_prompt(
    baselines: list[dict[str, PromptVersionEntry]],
) -> None:
    staged = {"coach": entry(4, "f4", SECOND_TIME)}

    updated = next_manifest({"coach": "f4"}, baselines, FIRST_TIME, staged=staged)

    assert updated == {"coach": entry(4, "f4", SECOND_TIME)}


@pytest.mark.parametrize("staged_version", [1, 2], ids=["lower", "equal"])
def test_next_manifest_never_adopts_a_staged_number_the_baseline_may_have_used(
    staged_version: int,
) -> None:
    # A stale index (after ``git commit <pathspec>``) or a conflict resolved
    # with the older side: the staged number may already mean other content.
    baseline = {"coach": entry(2, "f2")}
    staged = {"coach": entry(staged_version, "f_old")}

    updated = next_manifest({"coach": "f_old"}, [baseline], SECOND_TIME, staged=staged)

    assert updated == {"coach": entry(3, "f_old", SECOND_TIME)}


@pytest.mark.parametrize(
    ("baseline_version", "staged_version", "expected_version"),
    [(2, 1, 3), (1, 4, 5), (3, 3, 4)],
)
def test_next_manifest_numbers_new_content_above_every_known_version(
    baseline_version: int, staged_version: int, expected_version: int
) -> None:
    baseline = {"coach": entry(baseline_version, "f_baseline")}
    staged = {"coach": entry(staged_version, "f_staged")}

    updated = next_manifest({"coach": "f_new"}, [baseline], SECOND_TIME, staged=staged)

    assert updated == {"coach": entry(expected_version, "f_new", SECOND_TIME)}


def test_next_manifest_adds_new_prompts_at_one_and_drops_deleted_ones() -> None:
    baseline = {"deleted": entry(5, "f5")}

    updated = next_manifest({"brand_new": "f1"}, [baseline], SECOND_TIME)

    assert updated == {"brand_new": entry(1, "f1", SECOND_TIME)}


# ----- Two baselines: HEAD and MERGE_HEAD while a merge is committed -----


def test_next_manifest_keeps_the_merged_branch_entry_when_it_is_the_highest() -> None:
    head = {"coach": entry(2, "f_main")}
    merge_head = {"coach": entry(3, "f_feature")}

    updated = next_manifest({"coach": "f_feature"}, [head, merge_head], SECOND_TIME, staged=head)

    assert updated == {"coach": entry(3, "f_feature", FIRST_TIME)}


def test_next_manifest_never_keeps_a_matching_entry_below_another_parent() -> None:
    # Keeping HEAD's v2 would let the next edit take v3, which the merged
    # branch already used for other content.
    head = {"coach": entry(2, "f_main")}
    merge_head = {"coach": entry(3, "f_feature")}

    updated = next_manifest({"coach": "f_main"}, [head, merge_head], SECOND_TIME, staged=head)

    assert updated == {"coach": entry(4, "f_main", SECOND_TIME)}


def test_next_manifest_numbers_a_merge_above_every_parent() -> None:
    # The reviewer's scenario: the feature branch is ahead (v3), the merge
    # keeps the feature's OLDER content with main's (``--ours``) manifest.
    head = {"coach": entry(2, "f_main")}
    merge_head = {"coach": entry(3, "f_feature_latest")}

    updated = next_manifest(
        {"coach": "f_feature_older"}, [head, merge_head], SECOND_TIME, staged=head
    )

    assert updated == {"coach": entry(4, "f_feature_older", SECOND_TIME)}


def test_next_manifest_prefers_head_when_both_parents_match_at_the_top() -> None:
    head = {"coach": entry(3, "f3", FIRST_TIME)}
    merge_head = {"coach": entry(3, "f3", SECOND_TIME)}

    updated = next_manifest({"coach": "f3"}, [head, merge_head], SECOND_TIME)

    assert updated == {"coach": entry(3, "f3", FIRST_TIME)}


@pytest.mark.parametrize(
    ("staged_version", "expected_entry"),
    [
        # v3 may already mean other content on the merged branch: renumbered.
        (3, entry(4, "f_staged", SECOND_TIME)),
        # v4 is new to both parents: adopted with its own timestamp.
        (4, entry(4, "f_staged", FIRST_TIME)),
    ],
    ids=["staged-equals-merged-branch", "staged-above-both"],
)
def test_next_manifest_adopts_a_staged_entry_only_above_every_parent(
    staged_version: int, expected_entry: PromptVersionEntry
) -> None:
    head = {"coach": entry(2, "f_main")}
    merge_head = {"coach": entry(3, "f_feature")}
    staged = {"coach": entry(staged_version, "f_staged", FIRST_TIME)}

    updated = next_manifest({"coach": "f_staged"}, [head, merge_head], SECOND_TIME, staged=staged)

    assert updated == {"coach": expected_entry}


def test_describe_changes_reports_added_changed_and_removed_by_name() -> None:
    previous = {"kept": entry(1, "a"), "changed": entry(1, "b"), "removed": entry(2, "c")}
    updated = {"kept": entry(1, "a"), "changed": entry(2, "b2"), "added": entry(1, "d")}

    assert describe_changes(previous, updated) == [
        PromptVersionChange(name="added", previous_version=None, new_version=1, kind="added"),
        PromptVersionChange(name="changed", previous_version=1, new_version=2, kind="changed"),
        PromptVersionChange(name="removed", previous_version=2, new_version=None, kind="removed"),
    ]


# =============================================================================
# Checking
# =============================================================================


def test_check_reports_every_prompt_before_first_record(prompts_dir: Path) -> None:
    assert check_versions(prompts_dir) == ["coach", "research", "standalone"]


def test_check_is_clean_after_record(prompts_dir: Path) -> None:
    record_versions(prompts_dir, clock=first_clock)

    assert check_versions(prompts_dir) == []


def test_check_reports_stale_new_and_orphaned_entries(prompts_dir: Path) -> None:
    record_versions(prompts_dir, clock=first_clock)
    write_template(prompts_dir, "fragments/rules.md.j2", "# Rules v2\n")
    write_template(prompts_dir, "brand_new.md.j2", frontmatter("brand_new") + "New.\n")
    (prompts_dir / "standalone.md.j2").unlink()
    manifest_bytes_before = manifest_path(prompts_dir).read_bytes()

    assert check_versions(prompts_dir) == ["brand_new", "coach", "standalone"]
    assert manifest_path(prompts_dir).read_bytes() == manifest_bytes_before


# =============================================================================
# Discovery
# =============================================================================


def test_discovery_finds_only_prompts_directories_with_root_templates(tmp_path: Path) -> None:
    backend_prompts = tmp_path / "package" / "backend" / "prompts"
    evals_prompts = tmp_path / "package" / "evals" / "prompts"
    build_prompt_tree(backend_prompts)
    build_prompt_tree(evals_prompts)

    # A Python package called "prompts" (like utils/prompts) holds no templates.
    python_package = tmp_path / "package" / "utils" / "prompts"
    python_package.mkdir(parents=True)
    (python_package / "__init__.py").write_text('"""Docstring."""\n', encoding="utf-8")

    # Fragments alone do not make a prompts directory.
    fragments_only = tmp_path / "package" / "other" / "prompts"
    write_template(fragments_only, "fragments/piece.md.j2", "piece")

    # Templates in a directory with a different name are ignored.
    write_template(tmp_path / "package" / "templates", "page.md.j2", frontmatter("page"))

    # A file named "prompts" is not a directory.
    (tmp_path / "package" / "prompts").write_text("", encoding="utf-8")

    assert discover_prompt_directories(tmp_path) == [backend_prompts, evals_prompts]


def test_discovery_on_a_tree_without_prompts_is_empty(tmp_path: Path) -> None:
    assert discover_prompt_directories(tmp_path) == []


def test_discovery_is_case_sensitive_on_every_platform(tmp_path: Path) -> None:
    # Linux would never find "Prompts", so Windows must not either.
    wrong_case = tmp_path / "package" / "Prompts"
    build_prompt_tree(wrong_case)

    assert discover_prompt_directories(tmp_path) == []
    assert discover_prompt_directories(wrong_case) == []


def test_discovery_includes_a_root_that_is_itself_a_prompts_directory(prompts_dir: Path) -> None:
    nested = prompts_dir / "fragments" / "prompts"
    build_prompt_tree(nested)

    assert discover_prompt_directories(prompts_dir) == [prompts_dir, nested]


def test_cli_record_accepts_a_prompts_directory_as_root(
    prompts_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    exit_code = main(["record", "--root", str(prompts_dir)])

    assert exit_code == 0
    assert capsys.readouterr().out.splitlines() == [manifest_path(prompts_dir).as_posix()]


# =============================================================================
# Command-line interface
# =============================================================================


@pytest.fixture
def source_root(tmp_path: Path) -> Path:
    """A fake ``src`` tree with two prompts directories."""
    root = tmp_path / "src"
    build_prompt_tree(root / "package" / "backend" / "prompts")
    build_prompt_tree(root / "package" / "evals" / "prompts")
    return root


def test_cli_record_prints_exactly_the_rewritten_manifest_paths(
    source_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    exit_code = main(["record", "--root", str(source_root)])

    captured = capsys.readouterr()
    assert exit_code == 0
    assert captured.out.splitlines() == [
        (source_root / "package" / "backend" / "prompts" / "prompt_versions.json").as_posix(),
        (source_root / "package" / "evals" / "prompts" / "prompt_versions.json").as_posix(),
    ]
    assert "coach: added at v1" in captured.err


def test_cli_record_prints_only_manifests_that_changed(
    source_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    main(["record", "--root", str(source_root)])
    evals_prompts = source_root / "package" / "evals" / "prompts"
    write_template(evals_prompts, "standalone.md.j2", frontmatter("standalone") + "Edited.\n")
    capsys.readouterr()

    exit_code = main(["record", "--root", str(source_root)])

    assert exit_code == 0
    assert capsys.readouterr().out.splitlines() == [manifest_path(evals_prompts).as_posix()]


def test_cli_record_with_nothing_to_do_prints_nothing(
    source_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    main(["record", "--root", str(source_root)])
    capsys.readouterr()

    exit_code = main(["record", "--root", str(source_root)])

    assert exit_code == 0
    assert capsys.readouterr().out == ""


def test_cli_check_lists_out_of_date_prompts_and_exits_one(
    source_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    main(["record", "--root", str(source_root)])
    backend_prompts = source_root / "package" / "backend" / "prompts"
    write_template(backend_prompts, "fragments/safety.md.j2", "Changed.\n")
    capsys.readouterr()

    exit_code = main(["check", "--root", str(source_root)])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out.splitlines() == [
        f"{backend_prompts.as_posix()}: coach",
        f"{backend_prompts.as_posix()}: research",
    ]
    assert "record" in captured.err


def test_cli_check_exits_zero_when_up_to_date(
    source_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    main(["record", "--root", str(source_root)])
    capsys.readouterr()

    exit_code = main(["check", "--root", str(source_root)])

    assert exit_code == 0
    assert capsys.readouterr().out == ""


def test_cli_reports_malformed_prompts_with_exit_code_two(
    source_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    backend_prompts = source_root / "package" / "backend" / "prompts"
    write_template(backend_prompts, "broken.md.j2", frontmatter("broken") + "{% if %}")

    exit_code = main(["record", "--root", str(source_root)])

    assert exit_code == 2
    assert "invalid Jinja syntax" in capsys.readouterr().err


def test_cli_rejects_a_missing_root(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = main(["check", "--root", str(tmp_path / "does_not_exist")])

    assert exit_code == 2
    assert "is not a directory" in capsys.readouterr().err


def test_cli_rejects_an_unknown_command() -> None:
    with pytest.raises(SystemExit) as raised:
        main(["publish"])

    assert raised.value.code == 2
