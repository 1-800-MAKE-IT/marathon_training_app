"""In-memory, thread-safe metrics for one backend process.

The backend keeps exactly one ``MetricsRegistry`` per process. The API
middleware records every HTTP request (outcome and latency), the LangChain
``MetricsCallbackHandler`` (``callbacks.py``) records every LLM call and tool
call, and the guardrails record every flag they raise. ``GET /v1/metrics``,
the session recorder (``session_recorder.py``) and the frontend's System
Status page all read the same numbers through ``snapshot()``.

Contract
--------
``MonotonicClock``
    Type alias for a zero-argument callable returning seconds as a ``float``
    from a clock that never goes backwards (``time.monotonic`` in production).

``DEFAULT_LATENCY_WINDOW``
    ``1000``: the default ``latency_window`` (a configuration default for
    callers).

``MetricsRegistry(monotonic_clock=time.monotonic, wall_clock=utc_now, latency_window=1000)``
    Two clocks are injected because they answer different questions:

    * ``wall_clock`` (a ``utils.clock.Clock``) is read exactly once, at
      construction, to stamp ``started_at``. It must return a timezone-aware
      ``datetime``, because ``MetricsSnapshot.started_at`` is an
      ``AwareDatetime``.
    * ``monotonic_clock`` is read at construction and at every ``snapshot()``
      to compute ``uptime_seconds``. The wall clock can jump (NTP, DST,
      manual changes), so it is never used for durations.

    ``latency_window`` is how many of the most recent request latencies are
    kept for the percentiles (``>= 1``). Older latencies are evicted first in,
    first out, so memory stays bounded however long the process runs.

    ``session_id`` (read-only property)
        A fresh ``uuid4().hex`` (32 lower-case hex characters) per registry,
        so every process run is distinguishable in the metrics files.

    ``started_at`` (read-only property)
        The timezone-aware ``wall_clock`` reading taken at construction (the
        same value every snapshot carries). The session recorder puts it in
        the metrics file name.

    ``record_request(succeeded: bool, latency_ms: float) -> None``
        Counts one request (and one failed request when ``succeeded`` is
        ``False``) and adds its latency to the window. Failed requests'
        latencies are included: a slow failure is still a slow request.

    ``record_llm_call(usage: TokenUsage) -> None``
        Counts one LLM call and adds its tokens to the cumulative usage.

    ``record_tool_call(tool_name: str, succeeded: bool) -> None``
        Counts one call (and one failure when ``succeeded`` is ``False``) for
        the named tool.

    ``record_guardrail(flag: str) -> None``
        Counts one trigger of the named guardrail flag.

    ``snapshot() -> MetricsSnapshot``
        A validated, point-in-time copy of every counter (see
        ``utils/schemas/system.py``). Totals ``tool_calls`` and
        ``tool_failures`` are the sums over ``per_tool``, so they can never
        disagree with it. ``latency_ms_p50`` / ``latency_ms_p95`` are both
        ``None`` until the first request is recorded.

Percentiles: the nearest-rank method
------------------------------------
Over the ``N`` latencies currently in the window, sorted ascending as
``x[1] <= ... <= x[N]``, the ``P``-th percentile is ``x[ceil(P / 100 * N)]``:
always one of the observed values, never an interpolation. Example with the
latencies ``1, 2, ..., 20`` (``N = 20``): p50 is ``x[10] = 10`` and p95 is
``x[19] = 19``. A fractional rank is always rounded *up* (``N = 5``: the p50
rank is ``ceil(2.5) = 3``), never to the nearest integer. The rank is
computed in integer arithmetic, so float rounding can never shift it by one.
Because the rank grows with ``P``, p50 <= p95 always holds, as the schema
requires.

Name normalisation
------------------
Tool names and guardrail flags are stripped of surrounding whitespace before
they are counted. ``MetricsSnapshot`` strips its dictionary keys too, so
without this ``"search"`` and ``" search "`` would be counted separately and
then silently collapse into one key, losing counts.

Errors
------
Every method rejects invalid input with ``ValueError`` *before* changing any
counter, so a rejected call leaves the registry exactly as it was:

* ``latency_window < 1`` and a ``wall_clock`` returning a naive ``datetime``
  (construction);
* a negative, ``nan`` or infinite ``latency_ms``;
* a blank (empty or whitespace-only) ``tool_name`` or ``flag``.

Thread safety
-------------
FastAPI serves requests from several threads, and LangChain dispatches
callbacks from worker threads, so every method may be called concurrently.
One lock guards all mutable state. Each ``record_*`` call is applied
atomically, and ``snapshot()`` copies every counter under the same lock, so a
snapshot always reflects one instant: no record is ever half-visible (for
example ``requests_failed`` can never exceed ``requests_total``). The lock is
held only to update or copy counters; sorting latencies and building the
pydantic models happen after it is released.

What this module deliberately does not do
-----------------------------------------
* It does not persist anything; ``session_recorder.py`` writes snapshots to
  disk.
* It does not parse LangChain objects; ``callbacks.py`` does that and calls
  ``record_llm_call`` / ``record_tool_call``.
* It does not check that guardrail flags are known ``GuardrailFlag`` values:
  ``utils`` is app-agnostic, so callers pass the flag's string value.
* It does not reset counters: a registry lives as long as its process.
"""

import math
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime

from marathon_coach.utils.clock import Clock, utc_now
from marathon_coach.utils.schemas.system import MetricsSnapshot, ToolStats
from marathon_coach.utils.schemas.usage import TokenUsage

# =============================================================================
# Types and constants
# =============================================================================

type MonotonicClock = Callable[[], float]

DEFAULT_LATENCY_WINDOW = 1000

# Private: the snapshot schema fixes which percentiles exist (p50 and p95).
_MEDIAN_PERCENTILE = 50
_TAIL_PERCENTILE = 95


# =============================================================================
# Input validation
# =============================================================================


def _require_non_blank(value: str, description: str) -> str:
    """Return ``value`` stripped; raise ``ValueError`` if nothing is left."""

    stripped_value = value.strip()

    if not stripped_value:
        raise ValueError(f"{description} must not be blank (got {value!r})")

    return stripped_value


def _require_valid_latency(latency_ms: float) -> float:
    """Return ``latency_ms`` as a float; raise ``ValueError`` if negative or non-finite."""

    if not math.isfinite(latency_ms):
        raise ValueError(f"latency_ms must be finite (got {latency_ms!r})")

    if latency_ms < 0:
        raise ValueError(f"latency_ms must not be negative (got {latency_ms!r})")

    return float(latency_ms)


# =============================================================================
# Percentiles
# =============================================================================


def _nearest_rank_percentile(sorted_values: Sequence[float], percentile: int) -> float:
    """Return the nearest-rank ``percentile`` (1..100) of non-empty, ascending values.

    The rank is ``ceil(percentile / 100 * N)``, computed with integers only so
    float rounding can never move it.
    """

    value_count = len(sorted_values)

    # Nearest-rank method: the rank is percentile * N / 100 rounded UP.
    # Integer ceiling division: adding (100 - 1) before the floor division
    # carries any non-zero remainder up to the next whole rank.
    nearest_rank = (percentile * value_count + 99) // 100

    # Ranks are 1-based; list indices are 0-based.
    return sorted_values[nearest_rank - 1]


# =============================================================================
# Registry
# =============================================================================


@dataclass(slots=True)
class _ToolCounters:
    """Mutable per-tool counters; only touched while holding the registry lock."""

    calls: int = 0
    failures: int = 0


class MetricsRegistry:
    """Thread-safe, in-memory process metrics; see the module docstring."""

    def __init__(
        self,
        monotonic_clock: MonotonicClock = time.monotonic,
        wall_clock: Clock = utc_now,
        latency_window: int = DEFAULT_LATENCY_WINDOW,
    ) -> None:
        """Start a new metrics session.

        Raises:
            ValueError: ``latency_window`` is below 1, or ``wall_clock``
                returned a naive ``datetime``.
        """

        if latency_window < 1:
            raise ValueError(f"latency_window must be at least 1 (got {latency_window})")

        started_at = wall_clock()

        if started_at.tzinfo is None or started_at.utcoffset() is None:
            raise ValueError(
                f"wall_clock must return a timezone-aware datetime (got {started_at!r})"
            )

        # ----- Session identity (immutable after construction) -----
        self._session_id = uuid.uuid4().hex
        self._started_at = started_at
        self._monotonic_clock = monotonic_clock
        self._started_monotonic_seconds = monotonic_clock()

        # ----- Counters: every field below is guarded by _lock -----
        self._lock = threading.Lock()

        self._requests_total = 0
        self._requests_failed = 0
        self._recent_latencies_ms: deque[float] = deque(maxlen=latency_window)

        self._llm_calls = 0
        self._token_usage = TokenUsage.zero()

        self._tool_counters: dict[str, _ToolCounters] = {}
        self._guardrail_triggers: dict[str, int] = {}

    # -------------------------------------------------------------------------
    # Identity
    # -------------------------------------------------------------------------

    @property
    def session_id(self) -> str:
        """The ``uuid4().hex`` identifying this registry's session."""

        return self._session_id

    @property
    def started_at(self) -> datetime:
        """The timezone-aware wall-clock time at which this session started."""

        return self._started_at

    # -------------------------------------------------------------------------
    # Recording
    # -------------------------------------------------------------------------

    def record_request(self, succeeded: bool, latency_ms: float) -> None:
        """Count one request and add its latency to the percentile window.

        Raises:
            ValueError: ``latency_ms`` is negative, ``nan`` or infinite.
        """

        validated_latency_ms = _require_valid_latency(latency_ms)

        with self._lock:
            self._requests_total += 1

            if not succeeded:
                self._requests_failed += 1

            # A bounded deque evicts the oldest latency once the window is full.
            self._recent_latencies_ms.append(validated_latency_ms)

    def record_llm_call(self, usage: TokenUsage) -> None:
        """Count one LLM call and add its token usage to the running total."""

        with self._lock:
            self._llm_calls += 1
            self._token_usage = self._token_usage.combine(usage)

    def record_tool_call(self, tool_name: str, succeeded: bool) -> None:
        """Count one call of ``tool_name`` and, if it failed, one failure.

        Raises:
            ValueError: ``tool_name`` is blank.
        """

        normalised_tool_name = _require_non_blank(tool_name, "tool_name")

        with self._lock:
            counters = self._tool_counters.get(normalised_tool_name)

            if counters is None:
                counters = _ToolCounters()
                self._tool_counters[normalised_tool_name] = counters

            counters.calls += 1

            if not succeeded:
                counters.failures += 1

    def record_guardrail(self, flag: str) -> None:
        """Count one trigger of the guardrail ``flag``.

        Raises:
            ValueError: ``flag`` is blank.
        """

        normalised_flag = _require_non_blank(flag, "flag")

        with self._lock:
            previous_count = self._guardrail_triggers.get(normalised_flag, 0)
            self._guardrail_triggers[normalised_flag] = previous_count + 1

    # -------------------------------------------------------------------------
    # Reading
    # -------------------------------------------------------------------------

    def snapshot(self) -> MetricsSnapshot:
        """Return a consistent, validated copy of every counter."""

        # ----- Copy everything under the lock, so the copy is one instant -----
        with self._lock:
            uptime_seconds = self._monotonic_clock() - self._started_monotonic_seconds

            requests_total = self._requests_total
            requests_failed = self._requests_failed
            latencies_ms = list(self._recent_latencies_ms)

            llm_calls = self._llm_calls
            token_usage = self._token_usage

            tool_counts = {
                tool_name: (counters.calls, counters.failures)
                for tool_name, counters in self._tool_counters.items()
            }
            guardrail_triggers = dict(self._guardrail_triggers)

        # ----- Derive the snapshot from the private copies, lock released -----
        per_tool = {
            tool_name: ToolStats(calls=calls, failures=failures)
            for tool_name, (calls, failures) in tool_counts.items()
        }

        tool_calls = sum(stats.calls for stats in per_tool.values())
        tool_failures = sum(stats.failures for stats in per_tool.values())

        median_latency_ms: float | None = None
        tail_latency_ms: float | None = None

        if latencies_ms:
            latencies_ms.sort()
            median_latency_ms = _nearest_rank_percentile(latencies_ms, _MEDIAN_PERCENTILE)
            tail_latency_ms = _nearest_rank_percentile(latencies_ms, _TAIL_PERCENTILE)

        return MetricsSnapshot(
            session_id=self._session_id,
            started_at=self._started_at,
            uptime_seconds=uptime_seconds,
            requests_total=requests_total,
            requests_failed=requests_failed,
            llm_calls=llm_calls,
            token_usage=token_usage,
            tool_calls=tool_calls,
            tool_failures=tool_failures,
            per_tool=per_tool,
            guardrail_triggers=guardrail_triggers,
            latency_ms_p50=median_latency_ms,
            latency_ms_p95=tail_latency_ms,
        )
