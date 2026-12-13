"""Injectable wall clock.

Contract
--------
``Clock``
    Type alias for a zero-argument callable that returns the current wall-clock
    time as a ``datetime``. Code that needs "now" accepts a ``Clock`` parameter
    (defaulting to ``utc_now``) instead of calling ``datetime.now`` itself, so
    tests can inject a fixed or stepping clock and get deterministic output.

``utc_now() -> datetime``
    The production clock. Returns the current time as a timezone-aware
    ``datetime`` whose ``tzinfo`` is ``datetime.UTC``. It never returns a naive
    datetime, so timestamps compare and serialise unambiguously (ISO 8601 with
    an explicit offset).

What this module deliberately does not do
-----------------------------------------
* It does not measure durations. Use ``time.monotonic`` or
  ``time.perf_counter`` for latencies, because the wall clock can jump.
* It does not format, parse or convert timestamps between time zones.
"""

from collections.abc import Callable
from datetime import UTC, datetime

# =============================================================================
# Clock type
# =============================================================================

type Clock = Callable[[], datetime]


# =============================================================================
# Production clock
# =============================================================================


def utc_now() -> datetime:
    """Return the current time as a timezone-aware UTC ``datetime``."""
    return datetime.now(UTC)
