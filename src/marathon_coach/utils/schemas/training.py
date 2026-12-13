"""Training-log boundary contracts: one logged run, a stored run, and a list of runs.

These models travel over ``/v1/users/{user_id}/performances`` (see
``docs/architecture.md`` section 5.2): the frontend posts ``PerformanceDetails``
and receives ``PerformanceRecord`` / ``PerformanceList`` back. The backend's
``TrainingLogRepository`` stores and returns the same types.

Contract
--------
``PerformanceDetails``
    What the runner reports about one activity.

    Fields
        ``activity_date``       ``date`` between ``EARLIEST_ACTIVITY_DATE``
                                (1900-01-01) and *today's UTC date plus one
                                day*, both inclusive. The one-day tolerance lets
                                a runner east of UTC log today's run while UTC
                                is still on the previous day.
        ``distance_km``         ``0.01 <= distance_km <= 500`` (10 m to 500 km).
                                The 10 m minimum keeps pace finite and bounded
                                (at most 604800 / 0.01 s/km), so it always
                                serialises as a JSON number.
        ``duration_seconds``    ``0 < duration_seconds <= 604800`` (7 days).
        ``perceived_effort``    ``1..10`` or ``None``.
        ``conditions``          ``OptionalText``, at most 200 characters.
        ``injuries``            ``OptionalText``, at most 500 characters.
        ``notes``               ``OptionalText``, at most 2000 characters.

    Optional text uses ``OptionalText`` from ``base.py``: it is stripped, and
    empty or whitespace-only text becomes ``None``, so "not provided" has one
    representation.

    Computed field
        ``pace_seconds_per_km``  ``duration_seconds / distance_km`` rounded to
                                 0.1 s. It is derived on every access, so it can
                                 never disagree with the fields it comes from.

``PerformanceRecord{entry_id, user_id, created_at, details}``
    A stored ``PerformanceDetails``. ``entry_id >= 1`` is assigned by the
    repository, ``user_id`` is a ``UserId``, and ``created_at`` must be a
    timezone-aware ``datetime`` (naive datetimes are rejected because their
    meaning depends on the server's locale). The record *contains* the details
    (composition) rather than inheriting from them, so storage metadata and
    runner-reported data stay separate.

``PerformanceList{entries}``
    A tuple of ``PerformanceRecord`` (a JSON array on the wire; a tuple so the
    validated list cannot be mutated); ordering is chosen by the producer (the
    repository returns newest first).

Computed fields on input
------------------------
``pace_seconds_per_km`` appears in every dump (``model_dump`` /
``model_dump_json``), so a client that parses a response receives it.
``StrictModel`` (see ``base.py``) drops computed field names from mapping input
before validation, so the incoming value is ignored and recomputed while any
other unknown field is still rejected. Producers never need to send it.

Errors
------
Every violated constraint raises ``pydantic.ValidationError``.

What this module deliberately does not do
-----------------------------------------
* It does not parse duration strings such as ``"1:23:45"`` or format paces;
  that is ``backend/training/pace.py``.
* It does not store anything.
"""

from datetime import UTC, date, datetime, timedelta

from pydantic import AwareDatetime, Field, computed_field, field_validator

from marathon_coach.utils.schemas.base import OptionalText, StrictModel, UserId

# =============================================================================
# Limits
# =============================================================================

EARLIEST_ACTIVITY_DATE = date(1900, 1, 1)

# How far past today's UTC date an activity may be dated (see module docstring).
FUTURE_DATE_TOLERANCE = timedelta(days=1)

# 10 metres: the shortest loggable activity, which also keeps pace finite.
MIN_DISTANCE_KM = 0.01

MAX_DISTANCE_KM = 500.0

MAX_DURATION_SECONDS = 7 * 24 * 60 * 60

MAX_CONDITIONS_CHARACTERS = 200

MAX_INJURIES_CHARACTERS = 500

MAX_NOTES_CHARACTERS = 2000


# =============================================================================
# Helpers
# =============================================================================


def _current_utc_date() -> date:
    """Today's date in UTC, the reference point for the future-date check."""
    return datetime.now(UTC).date()


# =============================================================================
# Performance details (runner-reported data)
# =============================================================================


class PerformanceDetails(StrictModel):
    """One activity as reported by the runner, with its pace derived on access."""

    activity_date: date
    distance_km: float = Field(ge=MIN_DISTANCE_KM, le=MAX_DISTANCE_KM)
    duration_seconds: int = Field(gt=0, le=MAX_DURATION_SECONDS)
    perceived_effort: int | None = Field(default=None, ge=1, le=10)
    conditions: OptionalText = Field(default=None, max_length=MAX_CONDITIONS_CHARACTERS)
    injuries: OptionalText = Field(default=None, max_length=MAX_INJURIES_CHARACTERS)
    notes: OptionalText = Field(default=None, max_length=MAX_NOTES_CHARACTERS)

    # -------------------------------------------------------------------------
    # Validation
    # -------------------------------------------------------------------------

    @field_validator("activity_date", mode="after")
    @classmethod
    def check_activity_date_is_plausible(cls, activity_date: date) -> date:
        """Reject dates before 1900 or more than one day past today's UTC date."""
        if activity_date < EARLIEST_ACTIVITY_DATE:
            raise ValueError(f"activity_date {activity_date} is before {EARLIEST_ACTIVITY_DATE}")

        latest_allowed_date = _current_utc_date() + FUTURE_DATE_TOLERANCE

        if activity_date > latest_allowed_date:
            raise ValueError(
                f"activity_date {activity_date} is in the future "
                f"(latest allowed: {latest_allowed_date})"
            )

        return activity_date

    # -------------------------------------------------------------------------
    # Derived values
    # -------------------------------------------------------------------------

    @computed_field  # type: ignore[prop-decorator]
    @property
    def pace_seconds_per_km(self) -> float:
        """Average pace in seconds per kilometre, rounded to 0.1 s."""
        return round(self.duration_seconds / self.distance_km, 1)


# =============================================================================
# Stored records
# =============================================================================


class PerformanceRecord(StrictModel):
    """A stored activity: repository metadata plus the runner's details."""

    entry_id: int = Field(ge=1)
    user_id: UserId
    created_at: AwareDatetime
    details: PerformanceDetails


class PerformanceList(StrictModel):
    """Several stored activities, in the order chosen by the producer."""

    entries: tuple[PerformanceRecord, ...]
