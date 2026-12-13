"""Unit tests for ``marathon_coach.utils.schemas.training``.

Contract under test
-------------------
* ``PerformanceDetails`` field bounds, each checked on both sides of its
  boundary: ``distance_km`` [0.01, 500], ``duration_seconds`` (0, 604800],
  ``perceived_effort`` 1..10 or ``None``, and the maximum lengths of
  ``conditions`` (200), ``injuries`` (500) and ``notes`` (2000).
* The public limits are pinned to the literals documented in
  ``docs/architecture.md``, so changing a constant cannot silently change the
  contract.
* ``activity_date`` lies between 1900-01-01 and today's UTC date plus one day.
* Optional text (``OptionalText``) that is empty after stripping becomes
  ``None``.
* ``pace_seconds_per_km`` is computed (rounded to 0.1 s), stays finite at the
  smallest allowed distance, appears in dumps, and an incoming value is
  discarded and recomputed rather than rejected, while genuinely unknown
  fields are still rejected.
* ``PerformanceRecord`` requires ``entry_id >= 1``, a valid ``UserId`` and a
  timezone-aware ``created_at``, and composes (does not inherit)
  ``PerformanceDetails``.
* ``PerformanceList`` holds a tuple of records (a JSON array on the wire); an
  empty list is valid.
* Models forbid reassignment and survive a JSON round trip, including nested
  computed fields.

Determinism: every test that depends on "today" pins the validator's clock by
monkeypatching ``training._current_utc_date`` to ``FIXED_UTC_TODAY``, so the
future-date boundary is exact and cannot flake at UTC midnight. All other
dates in this file are fixed literals in the past.
"""

import math
from datetime import UTC, date, datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from marathon_coach.utils.schemas import training as training_schemas
from marathon_coach.utils.schemas.training import (
    EARLIEST_ACTIVITY_DATE,
    FUTURE_DATE_TOLERANCE,
    MAX_CONDITIONS_CHARACTERS,
    MAX_DISTANCE_KM,
    MAX_DURATION_SECONDS,
    MAX_INJURIES_CHARACTERS,
    MAX_NOTES_CHARACTERS,
    MIN_DISTANCE_KM,
    PerformanceDetails,
    PerformanceList,
    PerformanceRecord,
)

# =============================================================================
# Helpers
# =============================================================================

FIXED_UTC_TODAY = date(2026, 6, 15)


@pytest.fixture
def fixed_utc_today(monkeypatch: pytest.MonkeyPatch) -> date:
    """Pin the validator's notion of today's UTC date to ``FIXED_UTC_TODAY``."""
    monkeypatch.setattr(training_schemas, "_current_utc_date", lambda: FIXED_UTC_TODAY)

    return FIXED_UTC_TODAY


def valid_details_fields() -> dict[str, object]:
    """A details mapping that passes every validator; tests override single keys."""
    return {
        "activity_date": "2026-03-01",
        "distance_km": 10.0,
        "duration_seconds": 3000,
        "perceived_effort": 6,
        "conditions": "Cool and windy",
        "injuries": None,
        "notes": "Felt strong in the second half.",
    }


def build_details() -> PerformanceDetails:
    return PerformanceDetails(
        activity_date=date(2026, 3, 1),
        distance_km=10.0,
        duration_seconds=3000,
    )


def build_record(details: PerformanceDetails | None = None) -> PerformanceRecord:
    return PerformanceRecord(
        entry_id=1,
        user_id="runner_01",
        created_at=datetime(2026, 3, 1, 18, 30, tzinfo=UTC),
        details=details if details is not None else build_details(),
    )


def details_with(field_name: str, value: object) -> PerformanceDetails:
    return PerformanceDetails.model_validate(valid_details_fields() | {field_name: value})


# =============================================================================
# PerformanceDetails: happy path and defaults
# =============================================================================


def test_details_accept_minimal_fields_with_optional_defaults() -> None:
    details = build_details()

    assert details.activity_date == date(2026, 3, 1)
    assert details.perceived_effort is None
    assert details.conditions is None
    assert details.injuries is None
    assert details.notes is None


def test_details_accept_every_field() -> None:
    details = PerformanceDetails.model_validate(valid_details_fields())

    assert details.perceived_effort == 6
    assert details.conditions == "Cool and windy"
    assert details.notes == "Felt strong in the second half."


# =============================================================================
# Documented limits
# =============================================================================


def test_documented_limits_are_pinned() -> None:
    assert MIN_DISTANCE_KM == 0.01
    assert MAX_DISTANCE_KM == 500.0
    assert MAX_DURATION_SECONDS == 7 * 24 * 60 * 60 == 604_800
    assert MAX_CONDITIONS_CHARACTERS == 200
    assert MAX_INJURIES_CHARACTERS == 500
    assert MAX_NOTES_CHARACTERS == 2000
    assert EARLIEST_ACTIVITY_DATE.isoformat() == "1900-01-01"
    assert FUTURE_DATE_TOLERANCE.total_seconds() == 86_400


# =============================================================================
# PerformanceDetails: numeric bounds
# =============================================================================


@pytest.mark.parametrize("distance_km", [MIN_DISTANCE_KM, MAX_DISTANCE_KM])
def test_details_accept_distance_boundaries(distance_km: float) -> None:
    assert details_with("distance_km", distance_km).distance_km == distance_km


@pytest.mark.parametrize(
    "distance_km",
    [
        MIN_DISTANCE_KM - 0.0001,
        5e-324,
        0.0,
        -1.0,
        MAX_DISTANCE_KM + 0.001,
        float("inf"),
        float("nan"),
    ],
)
def test_details_reject_distance_outside_bounds(distance_km: float) -> None:
    with pytest.raises(ValidationError):
        details_with("distance_km", distance_km)


@pytest.mark.parametrize("duration_seconds", [1, MAX_DURATION_SECONDS])
def test_details_accept_duration_boundaries(duration_seconds: int) -> None:
    assert details_with("duration_seconds", duration_seconds).duration_seconds == duration_seconds


@pytest.mark.parametrize("duration_seconds", [0, -1, MAX_DURATION_SECONDS + 1])
def test_details_reject_duration_outside_bounds(duration_seconds: int) -> None:
    with pytest.raises(ValidationError):
        details_with("duration_seconds", duration_seconds)


@pytest.mark.parametrize("perceived_effort", [1, 10, None])
def test_details_accept_perceived_effort_boundaries(perceived_effort: int | None) -> None:
    assert details_with("perceived_effort", perceived_effort).perceived_effort == perceived_effort


@pytest.mark.parametrize("perceived_effort", [0, 11])
def test_details_reject_perceived_effort_outside_bounds(perceived_effort: int) -> None:
    with pytest.raises(ValidationError):
        details_with("perceived_effort", perceived_effort)


# =============================================================================
# PerformanceDetails: optional text
# =============================================================================

TEXT_LIMITS = [
    ("conditions", MAX_CONDITIONS_CHARACTERS),
    ("injuries", MAX_INJURIES_CHARACTERS),
    ("notes", MAX_NOTES_CHARACTERS),
]


@pytest.mark.parametrize(("field_name", "maximum_length"), TEXT_LIMITS)
def test_details_accept_text_at_maximum_length(field_name: str, maximum_length: int) -> None:
    details = details_with(field_name, "x" * maximum_length)

    assert getattr(details, field_name) == "x" * maximum_length


@pytest.mark.parametrize(("field_name", "maximum_length"), TEXT_LIMITS)
def test_details_reject_text_over_maximum_length(field_name: str, maximum_length: int) -> None:
    with pytest.raises(ValidationError):
        details_with(field_name, "x" * (maximum_length + 1))


@pytest.mark.parametrize("field_name", ["conditions", "injuries", "notes"])
@pytest.mark.parametrize("blank_text", ["", "   ", "\n\t"])
def test_details_normalise_blank_text_to_none(field_name: str, blank_text: str) -> None:
    assert getattr(details_with(field_name, blank_text), field_name) is None


def test_details_strip_surrounding_whitespace_from_text() -> None:
    assert details_with("injuries", "  sore left calf  ").injuries == "sore left calf"


# =============================================================================
# PerformanceDetails: activity date
# =============================================================================


@pytest.mark.parametrize("day_offset", [-365, 0, 1])
def test_details_accept_dates_up_to_one_day_after_today(
    fixed_utc_today: date, day_offset: int
) -> None:
    activity_date = fixed_utc_today + timedelta(days=day_offset)

    assert details_with("activity_date", activity_date).activity_date == activity_date


def test_details_reject_dates_more_than_one_day_after_today(fixed_utc_today: date) -> None:
    # FIXED_UTC_TODAY + 2 days is in the real past, so this also proves the
    # validator reads the pinned clock rather than the wall clock.
    with pytest.raises(ValidationError, match="latest allowed: 2026-06-16"):
        details_with("activity_date", fixed_utc_today + timedelta(days=2))


def test_details_accept_earliest_allowed_date() -> None:
    assert details_with("activity_date", date(1900, 1, 1)).activity_date == date(1900, 1, 1)


def test_details_reject_dates_before_1900() -> None:
    with pytest.raises(ValidationError, match="before 1900-01-01"):
        details_with("activity_date", date(1899, 12, 31))


# =============================================================================
# PerformanceDetails: computed pace
# =============================================================================


@pytest.mark.parametrize(
    ("distance_km", "duration_seconds", "expected_pace"),
    [
        (10.0, 3000, 300.0),
        (3.0, 1000, 333.3),
        (42.195, 10800, 256.0),
    ],
)
def test_pace_is_duration_over_distance_rounded_to_a_tenth(
    distance_km: float, duration_seconds: int, expected_pace: float
) -> None:
    details = PerformanceDetails(
        activity_date=date(2026, 3, 1),
        distance_km=distance_km,
        duration_seconds=duration_seconds,
    )

    assert details.pace_seconds_per_km == expected_pace


def test_pace_stays_finite_at_the_smallest_distance_and_longest_duration() -> None:
    details = PerformanceDetails(
        activity_date=date(2026, 3, 1),
        distance_km=MIN_DISTANCE_KM,
        duration_seconds=MAX_DURATION_SECONDS,
    )

    assert math.isfinite(details.pace_seconds_per_km)
    assert '"pace_seconds_per_km":60480000.0' in details.model_dump_json()


def test_pace_appears_in_python_and_json_dumps() -> None:
    details = build_details()

    assert details.model_dump()["pace_seconds_per_km"] == 300.0
    assert '"pace_seconds_per_km":300.0' in details.model_dump_json()


def test_incoming_pace_is_discarded_and_recomputed() -> None:
    fields = valid_details_fields() | {"pace_seconds_per_km": 1.0}

    assert PerformanceDetails.model_validate(fields).pace_seconds_per_km == 300.0


def test_details_still_reject_unknown_fields() -> None:
    with pytest.raises(ValidationError, match="extra"):
        details_with("pace", 300.0)


# =============================================================================
# PerformanceDetails: immutability and serialisation
# =============================================================================


def test_details_are_immutable() -> None:
    details = build_details()

    with pytest.raises(ValidationError):
        details.distance_km = 5.0  # type: ignore[misc]


def test_details_json_round_trip_accepts_the_computed_field() -> None:
    details = PerformanceDetails.model_validate(valid_details_fields())

    restored = PerformanceDetails.model_validate_json(details.model_dump_json())

    assert restored == details


def test_details_python_dump_round_trip_accepts_the_computed_field() -> None:
    details = build_details()

    assert PerformanceDetails.model_validate(details.model_dump()) == details


# =============================================================================
# PerformanceRecord
# =============================================================================


def test_record_composes_details_rather_than_inheriting_them() -> None:
    record = build_record()

    assert not issubclass(PerformanceRecord, PerformanceDetails)
    assert record.details == build_details()


def test_record_accepts_minimum_entry_id() -> None:
    assert build_record().entry_id == 1


def test_record_rejects_entry_id_below_one() -> None:
    fields = build_record().model_dump() | {"entry_id": 0}

    with pytest.raises(ValidationError):
        PerformanceRecord.model_validate(fields)


@pytest.mark.parametrize("user_id", ["Runner", "", "a" * 33, "runner one"])
def test_record_rejects_invalid_user_ids(user_id: str) -> None:
    fields = build_record().model_dump() | {"user_id": user_id}

    with pytest.raises(ValidationError):
        PerformanceRecord.model_validate(fields)


def test_record_rejects_naive_created_at() -> None:
    fields = build_record().model_dump() | {"created_at": datetime(2026, 3, 1, 18, 30)}

    with pytest.raises(ValidationError):
        PerformanceRecord.model_validate(fields)


def test_record_accepts_non_utc_aware_created_at() -> None:
    plus_two_hours = timezone(timedelta(hours=2))
    created_at = datetime(2026, 3, 1, 20, 30, tzinfo=plus_two_hours)

    fields = build_record().model_dump() | {"created_at": created_at}

    assert PerformanceRecord.model_validate(fields).created_at == created_at


def test_record_rejects_unknown_fields() -> None:
    fields = build_record().model_dump() | {"deleted": False}

    with pytest.raises(ValidationError, match="extra"):
        PerformanceRecord.model_validate(fields)


def test_record_is_immutable() -> None:
    record = build_record()

    with pytest.raises(ValidationError):
        record.entry_id = 2  # type: ignore[misc]


def test_record_json_round_trip_includes_nested_computed_pace() -> None:
    record = build_record()

    dumped = record.model_dump_json()
    restored = PerformanceRecord.model_validate_json(dumped)

    assert '"pace_seconds_per_km":300.0' in dumped
    assert restored == record


# =============================================================================
# PerformanceList
# =============================================================================


def test_performance_list_accepts_no_entries() -> None:
    assert PerformanceList(entries=()).entries == ()


def test_performance_list_entries_are_a_tuple_sent_as_a_json_array() -> None:
    performance_list = PerformanceList.model_validate({"entries": [build_record().model_dump()]})

    assert isinstance(performance_list.entries, tuple)
    assert performance_list.model_dump_json().startswith('{"entries":[{')


def test_performance_list_json_round_trip() -> None:
    second_details = PerformanceDetails(
        activity_date=date(2026, 3, 2),
        distance_km=21.1,
        duration_seconds=6000,
        perceived_effort=8,
    )
    performance_list = PerformanceList(
        entries=(build_record(second_details), build_record()),
    )

    restored = PerformanceList.model_validate_json(performance_list.model_dump_json())

    assert restored == performance_list
