"""Unit tests for ``marathon_coach.utils.clock``.

Contract under test
-------------------
* ``utc_now()`` returns a timezone-aware ``datetime`` in UTC (zero offset),
  close to the real current time.
* ``Clock`` is satisfied by any zero-argument callable returning a
  ``datetime``, so a fixed clock can be injected wherever ``utc_now`` is the
  default.
"""

from datetime import UTC, datetime, timedelta

from marathon_coach.utils.clock import Clock, utc_now

# =============================================================================
# utc_now
# =============================================================================


def test_utc_now_is_timezone_aware_utc() -> None:
    now = utc_now()

    assert now.tzinfo is not None
    assert now.utcoffset() == timedelta(0)


def test_utc_now_is_close_to_the_real_time() -> None:
    before = datetime.now(UTC)
    now = utc_now()
    after = datetime.now(UTC)

    assert before <= now <= after


# =============================================================================
# Clock injection
# =============================================================================


def test_a_fixed_clock_satisfies_the_clock_type() -> None:
    fixed_time = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)

    def fixed_clock() -> datetime:
        return fixed_time

    clock: Clock = fixed_clock

    assert clock() == fixed_time
