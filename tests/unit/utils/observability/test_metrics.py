"""Unit tests for ``marathon_coach.utils.observability.metrics``.

What is verified
----------------
Construction
    * ``session_id`` is a uuid4 hex string, different for every registry;
    * ``started_at`` (property and every snapshot) is the injected wall
      clock's value, read once;
    * ``uptime_seconds`` comes from the injected monotonic clock, read at
      construction and at every snapshot;
    * ``latency_window`` below 1 and a naive wall clock raise ``ValueError``.

Recording (each method with its rejected inputs)
    * ``record_request`` counts requests and failures; a negative, ``nan`` or
      infinite latency raises ``ValueError`` and changes nothing;
    * ``record_llm_call`` counts calls and sums token usage;
    * ``record_tool_call`` counts per tool, derives the totals from the
      per-tool counters, strips names (so ``" search "`` and ``"search"``
      are one tool), and rejects blank names without changing anything;
    * ``record_guardrail`` counts per flag, strips flags, rejects blank flags.

Percentiles (nearest rank, hand-computed)
    * no requests -> both ``None``;
    * one latency -> both equal to it;
    * ``1..20`` recorded in shuffled order -> p50 = 10, p95 = 19 (ranks that
      are exact integers);
    * ``10, 20, 30`` -> p50 = 20 (rank ceil(1.5) = 2), p95 = 30
      (rank ceil(2.85) = 3);
    * ``10, 20, ..., 10N`` for N = 5, 7, 13: fractional ranks are rounded
      *up*, where rounding to the nearest integer would differ (N = 5 p50,
      N = 13 p50 and p95);
    * ``1..100`` -> p50 = 50, p95 = 95;
    * every count 1..150 of seeded random latencies matches an independent
      reference computed with exact ``Fraction`` arithmetic.

Window eviction
    Only the last ``latency_window`` latencies count towards the
    percentiles; request counters are never windowed.

Snapshot
    * a populated snapshot survives a JSON round trip through
      ``MetricsSnapshot`` (schema validity), including the computed rates;
    * a snapshot is a copy: later records do not change it.

Concurrency
    * Deterministic: while a snapshot is held open (its injected monotonic
      clock blocks), each kind of record waits for it, and the held snapshot
      does not include the record. A stress test alone cannot prove the
      locking on CPython 3.13, because the GIL only switches threads at
      calls and backward jumps, so an unlocked ``counter += 1`` practically
      never interleaves.
    * Stress, with a 1 microsecond GIL switch interval: 16 threads recording
      every kind of metric produce exact totals (this catches the unlocked
      read-modify-write of the token usage, which calls into Python);
    * a reader taking snapshots while writers record failed requests always
      sees ``requests_failed == requests_total``.
"""

import math
import random
import sys
import threading
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta, timezone
from fractions import Fraction

import pytest

from marathon_coach.utils.observability.metrics import MetricsRegistry
from marathon_coach.utils.schemas.system import MetricsSnapshot
from marathon_coach.utils.schemas.usage import TokenUsage

FIXED_START = datetime(2026, 12, 14, 9, 30, tzinfo=UTC)

# =============================================================================
# Fixtures and helpers
# =============================================================================


class SteppingMonotonicClock:
    """A fake monotonic clock returning the given readings in order."""

    def __init__(self, readings: list[float]) -> None:
        self._readings = iter(readings)

    def __call__(self) -> float:
        return next(self._readings)


def fixed_wall_clock() -> datetime:
    return FIXED_START


def build_registry(latency_window: int = 1000) -> MetricsRegistry:
    """A registry with a fixed start time and a constant monotonic clock."""

    return MetricsRegistry(
        monotonic_clock=lambda: 50.0,
        wall_clock=fixed_wall_clock,
        latency_window=latency_window,
    )


def usage(input_tokens: int, output_tokens: int) -> TokenUsage:
    return TokenUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=input_tokens + output_tokens,
    )


@pytest.fixture
def tiny_switch_interval() -> Iterator[None]:
    """Switch threads every microsecond so unlocked races actually happen."""

    previous_interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)

    yield

    sys.setswitchinterval(previous_interval)


def run_in_threads(thread_count: int, work: Callable[[], None]) -> None:
    """Start ``thread_count`` threads together (barrier) and wait for all of them."""

    barrier = threading.Barrier(thread_count)
    failures: list[BaseException] = []

    def run() -> None:
        barrier.wait()

        try:
            work()

        except BaseException as error:
            failures.append(error)

    threads = [threading.Thread(target=run) for _ in range(thread_count)]

    for thread in threads:
        thread.start()

    for thread in threads:
        thread.join()

    assert failures == []


# =============================================================================
# Construction
# =============================================================================


def test_session_id_is_a_uuid4_hex_and_unique_per_registry() -> None:
    first_registry = build_registry()
    second_registry = build_registry()

    session_id = first_registry.session_id

    assert len(session_id) == 32
    assert set(session_id) <= set("0123456789abcdef")
    # The version nibble of a uuid4 is "4".
    assert session_id[12] == "4"
    assert first_registry.session_id != second_registry.session_id
    assert first_registry.snapshot().session_id == session_id


def test_started_at_is_the_wall_clock_reading_at_construction() -> None:
    wall_clock_readings = iter([FIXED_START, FIXED_START + timedelta(hours=1)])

    registry = MetricsRegistry(wall_clock=lambda: next(wall_clock_readings))

    assert registry.started_at == FIXED_START
    assert registry.snapshot().started_at == FIXED_START
    assert registry.snapshot().started_at == FIXED_START
    assert registry.started_at == FIXED_START


def test_started_at_accepts_any_aware_timezone() -> None:
    plus_two_hours = timezone(timedelta(hours=2))
    start_in_plus_two = datetime(2026, 12, 14, 11, 30, tzinfo=plus_two_hours)

    registry = MetricsRegistry(wall_clock=lambda: start_in_plus_two)

    assert registry.snapshot().started_at == start_in_plus_two


def test_uptime_is_measured_with_the_monotonic_clock_at_each_snapshot() -> None:
    registry = MetricsRegistry(
        monotonic_clock=SteppingMonotonicClock([100.0, 102.5, 160.0]),
        wall_clock=fixed_wall_clock,
    )

    assert registry.snapshot().uptime_seconds == 2.5
    assert registry.snapshot().uptime_seconds == 60.0


@pytest.mark.parametrize("latency_window", [0, -1])
def test_latency_window_below_one_is_rejected(latency_window: int) -> None:
    with pytest.raises(ValueError, match="latency_window"):
        build_registry(latency_window=latency_window)


def test_latency_window_of_one_is_accepted() -> None:
    registry = build_registry(latency_window=1)

    registry.record_request(succeeded=True, latency_ms=7.0)

    assert registry.snapshot().latency_ms_p50 == 7.0


def test_naive_wall_clock_is_rejected() -> None:
    naive_start = datetime(2026, 12, 14, 9, 30)

    with pytest.raises(ValueError, match="timezone-aware"):
        MetricsRegistry(wall_clock=lambda: naive_start)


def test_a_fresh_registry_snapshot_is_all_zero() -> None:
    snapshot = build_registry().snapshot()

    assert snapshot.started_at == FIXED_START
    assert snapshot.uptime_seconds == 0.0
    assert snapshot.requests_total == 0
    assert snapshot.requests_failed == 0
    assert snapshot.llm_calls == 0
    assert snapshot.token_usage == TokenUsage.zero()
    assert snapshot.tool_calls == 0
    assert snapshot.tool_failures == 0
    assert snapshot.tool_failure_rate == 0.0
    assert snapshot.per_tool == {}
    assert snapshot.guardrail_triggers == {}
    assert snapshot.latency_ms_p50 is None
    assert snapshot.latency_ms_p95 is None


# =============================================================================
# Requests
# =============================================================================


def test_record_request_counts_requests_and_failures() -> None:
    registry = build_registry()

    registry.record_request(succeeded=True, latency_ms=10.0)
    registry.record_request(succeeded=False, latency_ms=20.0)
    registry.record_request(succeeded=True, latency_ms=0.0)

    snapshot = registry.snapshot()

    assert snapshot.requests_total == 3
    assert snapshot.requests_failed == 1


def test_record_request_accepts_an_integer_latency() -> None:
    registry = build_registry()

    registry.record_request(succeeded=True, latency_ms=12)

    assert registry.snapshot().latency_ms_p50 == 12.0


@pytest.mark.parametrize(
    "invalid_latency_ms",
    [-0.001, -5.0, math.nan, math.inf, -math.inf],
)
def test_record_request_rejects_negative_and_non_finite_latency(
    invalid_latency_ms: float,
) -> None:
    registry = build_registry()
    registry.record_request(succeeded=True, latency_ms=5.0)

    with pytest.raises(ValueError, match="latency_ms"):
        registry.record_request(succeeded=False, latency_ms=invalid_latency_ms)

    # The rejected call changed nothing.
    snapshot = registry.snapshot()

    assert snapshot.requests_total == 1
    assert snapshot.requests_failed == 0
    assert snapshot.latency_ms_p50 == 5.0
    assert snapshot.latency_ms_p95 == 5.0


# =============================================================================
# Percentiles (nearest rank)
# =============================================================================


def record_latencies(registry: MetricsRegistry, latencies_ms: list[float]) -> None:
    for latency_ms in latencies_ms:
        registry.record_request(succeeded=True, latency_ms=latency_ms)


def test_percentiles_are_none_without_requests() -> None:
    snapshot = build_registry().snapshot()

    assert snapshot.latency_ms_p50 is None
    assert snapshot.latency_ms_p95 is None


def test_percentiles_of_a_single_latency_are_that_latency() -> None:
    registry = build_registry()

    record_latencies(registry, [42.5])

    snapshot = registry.snapshot()

    assert snapshot.latency_ms_p50 == 42.5
    assert snapshot.latency_ms_p95 == 42.5


def test_percentiles_of_one_to_twenty_in_shuffled_order() -> None:
    # Sorted: x[1]=1 ... x[20]=20. p50 rank = ceil(0.50 * 20) = 10 -> 10;
    # p95 rank = ceil(0.95 * 20) = 19 -> 19.
    latencies_ms = [float(value) for value in range(1, 21)]
    random.Random(7).shuffle(latencies_ms)

    registry = build_registry()
    record_latencies(registry, latencies_ms)

    snapshot = registry.snapshot()

    assert snapshot.latency_ms_p50 == 10.0
    assert snapshot.latency_ms_p95 == 19.0


def test_percentiles_round_a_fractional_rank_up() -> None:
    # Sorted: 10, 20, 30. p50 rank = ceil(1.5) = 2 -> 20;
    # p95 rank = ceil(2.85) = 3 -> 30.
    registry = build_registry()
    record_latencies(registry, [30.0, 10.0, 20.0])

    snapshot = registry.snapshot()

    assert snapshot.latency_ms_p50 == 20.0
    assert snapshot.latency_ms_p95 == 30.0


@pytest.mark.parametrize(
    ("value_count", "expected_median_ms", "expected_tail_ms"),
    [
        # N=5:  p50 rank ceil(2.5)=3  (rounding would give 2);  p95 rank ceil(4.75)=5.
        (5, 30.0, 50.0),
        # N=7:  p50 rank ceil(3.5)=4;                           p95 rank ceil(6.65)=7.
        (7, 40.0, 70.0),
        # N=13: p50 rank ceil(6.5)=7  (rounding would give 6);  p95 rank ceil(12.35)=13
        #       (rounding would give 12).
        (13, 70.0, 130.0),
    ],
)
def test_a_fractional_rank_is_always_rounded_up_never_to_nearest(
    value_count: int,
    expected_median_ms: float,
    expected_tail_ms: float,
) -> None:
    # Latencies 10, 20, ..., 10 * N, so x[rank] == 10 * rank.
    registry = build_registry()
    record_latencies(registry, [10.0 * position for position in range(value_count, 0, -1)])

    snapshot = registry.snapshot()

    assert snapshot.latency_ms_p50 == expected_median_ms
    assert snapshot.latency_ms_p95 == expected_tail_ms


def reference_nearest_rank(sorted_values: list[float], percentile: int) -> float:
    """Independent reference: exact rational arithmetic, then the textbook ceiling."""

    rank = math.ceil(Fraction(percentile, 100) * len(sorted_values))
    return sorted_values[rank - 1]


def test_percentiles_match_an_exact_reference_for_every_count_up_to_150() -> None:
    random_source = random.Random(20261214)

    for value_count in range(1, 151):
        latencies_ms = [round(random_source.uniform(0, 5000), 3) for _ in range(value_count)]

        registry = build_registry()
        record_latencies(registry, latencies_ms)
        snapshot = registry.snapshot()

        sorted_latencies_ms = sorted(latencies_ms)

        assert snapshot.latency_ms_p50 == reference_nearest_rank(sorted_latencies_ms, 50)
        assert snapshot.latency_ms_p95 == reference_nearest_rank(sorted_latencies_ms, 95)


def test_percentiles_of_one_to_one_hundred() -> None:
    # p50 rank = 50 -> 50; p95 rank = 95 -> 95.
    registry = build_registry()
    record_latencies(registry, [float(value) for value in range(100, 0, -1)])

    snapshot = registry.snapshot()

    assert snapshot.latency_ms_p50 == 50.0
    assert snapshot.latency_ms_p95 == 95.0


def test_failed_requests_count_towards_the_percentiles() -> None:
    registry = build_registry()

    registry.record_request(succeeded=True, latency_ms=1.0)
    registry.record_request(succeeded=False, latency_ms=900.0)

    # Sorted: 1, 900. p95 rank = ceil(1.9) = 2 -> 900.
    assert registry.snapshot().latency_ms_p95 == 900.0


# =============================================================================
# Window eviction
# =============================================================================


def test_only_the_most_recent_latencies_count_towards_the_percentiles() -> None:
    registry = build_registry(latency_window=3)

    # 1000 is evicted when the fourth latency arrives; the window is 1, 2, 3.
    record_latencies(registry, [1000.0, 1.0, 2.0, 3.0])

    snapshot = registry.snapshot()

    assert snapshot.latency_ms_p50 == 2.0
    assert snapshot.latency_ms_p95 == 3.0


def test_eviction_does_not_affect_the_request_counters() -> None:
    registry = build_registry(latency_window=2)

    for _ in range(5):
        registry.record_request(succeeded=False, latency_ms=1.0)

    snapshot = registry.snapshot()

    assert snapshot.requests_total == 5
    assert snapshot.requests_failed == 5


# =============================================================================
# LLM calls
# =============================================================================


def test_record_llm_call_counts_calls_and_sums_usage() -> None:
    registry = build_registry()

    registry.record_llm_call(usage(input_tokens=10, output_tokens=5))
    registry.record_llm_call(usage(input_tokens=7, output_tokens=0))
    registry.record_llm_call(TokenUsage.zero())

    snapshot = registry.snapshot()

    assert snapshot.llm_calls == 3
    assert snapshot.token_usage == usage(input_tokens=17, output_tokens=5)


# =============================================================================
# Tool calls
# =============================================================================


def test_record_tool_call_counts_per_tool_and_derives_totals() -> None:
    registry = build_registry()

    registry.record_tool_call("search", succeeded=True)
    registry.record_tool_call("search", succeeded=False)
    registry.record_tool_call("search", succeeded=True)
    registry.record_tool_call("pace", succeeded=False)

    snapshot = registry.snapshot()

    assert snapshot.per_tool["search"].calls == 3
    assert snapshot.per_tool["search"].failures == 1
    assert snapshot.per_tool["pace"].calls == 1
    assert snapshot.per_tool["pace"].failures == 1
    assert snapshot.tool_calls == 4
    assert snapshot.tool_failures == 2
    assert snapshot.tool_failure_rate == 0.5


def test_record_tool_call_strips_the_tool_name() -> None:
    registry = build_registry()

    registry.record_tool_call(" search ", succeeded=True)
    registry.record_tool_call("search", succeeded=False)

    snapshot = registry.snapshot()

    assert set(snapshot.per_tool) == {"search"}
    assert snapshot.per_tool["search"].calls == 2
    assert snapshot.per_tool["search"].failures == 1
    assert snapshot.tool_calls == 2


@pytest.mark.parametrize("blank_name", ["", "   ", "\t\n"])
def test_record_tool_call_rejects_a_blank_name(blank_name: str) -> None:
    registry = build_registry()

    with pytest.raises(ValueError, match="tool_name"):
        registry.record_tool_call(blank_name, succeeded=False)

    snapshot = registry.snapshot()

    assert snapshot.per_tool == {}
    assert snapshot.tool_calls == 0


# =============================================================================
# Guardrails
# =============================================================================


def test_record_guardrail_counts_each_flag() -> None:
    registry = build_registry()

    registry.record_guardrail("pii_redacted")
    registry.record_guardrail("pii_redacted")
    registry.record_guardrail("empty_input")

    assert registry.snapshot().guardrail_triggers == {"pii_redacted": 2, "empty_input": 1}


def test_record_guardrail_strips_the_flag() -> None:
    registry = build_registry()

    registry.record_guardrail(" pii_redacted ")
    registry.record_guardrail("pii_redacted")

    assert registry.snapshot().guardrail_triggers == {"pii_redacted": 2}


@pytest.mark.parametrize("blank_flag", ["", "  "])
def test_record_guardrail_rejects_a_blank_flag(blank_flag: str) -> None:
    registry = build_registry()

    with pytest.raises(ValueError, match="flag"):
        registry.record_guardrail(blank_flag)

    assert registry.snapshot().guardrail_triggers == {}


# =============================================================================
# Snapshot
# =============================================================================


def populate(registry: MetricsRegistry) -> None:
    registry.record_request(succeeded=True, latency_ms=12.5)
    registry.record_request(succeeded=False, latency_ms=80.0)
    registry.record_llm_call(usage(input_tokens=100, output_tokens=20))
    registry.record_tool_call("search", succeeded=True)
    registry.record_tool_call("search", succeeded=False)
    registry.record_guardrail("pii_redacted")


def test_a_populated_snapshot_round_trips_through_json() -> None:
    registry = build_registry()
    populate(registry)

    snapshot = registry.snapshot()
    parsed_snapshot = MetricsSnapshot.model_validate_json(snapshot.model_dump_json())

    assert parsed_snapshot == snapshot
    assert parsed_snapshot.per_tool["search"].failure_rate == 0.5
    assert parsed_snapshot.tool_failure_rate == 0.5
    assert parsed_snapshot.latency_ms_p50 == 12.5
    assert parsed_snapshot.latency_ms_p95 == 80.0


def test_a_snapshot_is_not_changed_by_later_records() -> None:
    registry = build_registry()
    populate(registry)

    earlier_snapshot = registry.snapshot()
    earlier_dump = earlier_snapshot.model_dump(mode="json")

    populate(registry)

    assert earlier_snapshot.model_dump(mode="json") == earlier_dump
    assert registry.snapshot().requests_total == 4


# =============================================================================
# Concurrency
# =============================================================================


THREAD_COUNT = 16
ITERATIONS_PER_THREAD = 300


@pytest.mark.usefixtures("tiny_switch_interval")
def test_concurrent_records_produce_exact_totals() -> None:
    registry = build_registry(latency_window=THREAD_COUNT * ITERATIONS_PER_THREAD)

    def record_everything() -> None:
        for iteration in range(ITERATIONS_PER_THREAD):
            succeeded = iteration % 3 != 0

            registry.record_request(succeeded=succeeded, latency_ms=float(iteration))
            registry.record_llm_call(usage(input_tokens=2, output_tokens=1))
            registry.record_tool_call("search", succeeded=succeeded)
            registry.record_guardrail("pii_redacted")

    run_in_threads(THREAD_COUNT, record_everything)

    snapshot = registry.snapshot()

    total_operations = THREAD_COUNT * ITERATIONS_PER_THREAD
    failures_per_thread = len(range(0, ITERATIONS_PER_THREAD, 3))
    total_failures = THREAD_COUNT * failures_per_thread

    assert snapshot.requests_total == total_operations
    assert snapshot.requests_failed == total_failures
    assert snapshot.llm_calls == total_operations
    assert snapshot.token_usage == usage(
        input_tokens=2 * total_operations,
        output_tokens=total_operations,
    )
    assert snapshot.per_tool["search"].calls == total_operations
    assert snapshot.per_tool["search"].failures == total_failures
    assert snapshot.guardrail_triggers == {"pii_redacted": total_operations}

    # Every thread recorded latencies 0..299, so the window holds 16 copies.
    assert snapshot.latency_ms_p50 == 149.0
    assert snapshot.latency_ms_p95 == 284.0


RECORD_ACTIONS: dict[str, Callable[[MetricsRegistry], None]] = {
    "request": lambda registry: registry.record_request(succeeded=False, latency_ms=1.0),
    "llm_call": lambda registry: registry.record_llm_call(usage(input_tokens=1, output_tokens=1)),
    "tool_call": lambda registry: registry.record_tool_call("search", succeeded=False),
    "guardrail": lambda registry: registry.record_guardrail("pii_redacted"),
}


class BlockingMonotonicClock:
    """A monotonic clock that, once armed, blocks inside ``snapshot()`` until released."""

    def __init__(self) -> None:
        self.armed = False
        self.entered = threading.Event()
        self.release = threading.Event()

    def __call__(self) -> float:
        if self.armed:
            self.entered.set()
            self.release.wait(timeout=10)

        return 0.0


@pytest.mark.parametrize("action_name", sorted(RECORD_ACTIONS))
def test_a_record_waits_while_a_snapshot_is_being_taken(action_name: str) -> None:
    # Deterministic check that records and snapshots exclude each other. A
    # stress test alone cannot prove this on CPython 3.13: the GIL only
    # switches threads at calls and backward jumps, so an unlocked
    # ``self.counter += 1`` practically never interleaves. Here the snapshot
    # is held open (its clock blocks) while another thread tries to record.
    record_action = RECORD_ACTIONS[action_name]
    clock = BlockingMonotonicClock()
    registry = MetricsRegistry(monotonic_clock=clock, wall_clock=fixed_wall_clock)
    empty_dump = registry.snapshot().model_dump(mode="json", exclude={"uptime_seconds"})

    clock.armed = True
    held_snapshots: list[MetricsSnapshot] = []
    record_finished = threading.Event()

    snapshot_thread = threading.Thread(target=lambda: held_snapshots.append(registry.snapshot()))
    snapshot_thread.start()
    assert clock.entered.wait(timeout=10)

    def record_then_signal() -> None:
        record_action(registry)
        record_finished.set()

    record_thread = threading.Thread(target=record_then_signal)
    record_thread.start()

    try:
        # While the snapshot is in progress, the record must not get through.
        assert not record_finished.wait(timeout=0.2)

    finally:
        clock.armed = False
        clock.release.set()
        snapshot_thread.join()
        record_thread.join()

    assert record_finished.is_set()

    # The held snapshot is from before the record; the next one includes it.
    held_dump = held_snapshots[0].model_dump(mode="json", exclude={"uptime_seconds"})

    assert held_dump == empty_dump
    assert registry.snapshot().model_dump(mode="json") != held_snapshots[0].model_dump(mode="json")


@pytest.mark.usefixtures("tiny_switch_interval")
def test_snapshots_taken_during_concurrent_writes_are_consistent() -> None:
    registry = build_registry()
    writers_done = threading.Event()
    inconsistencies: list[str] = []
    snapshot_count = 0

    def write_failed_requests() -> None:
        for _ in range(2000):
            registry.record_request(succeeded=False, latency_ms=1.0)

    def read_snapshots() -> None:
        nonlocal snapshot_count

        while not writers_done.is_set():
            # An inconsistent copy can also fail MetricsSnapshot validation
            # (failed > total), so a raised error is an inconsistency too.
            try:
                snapshot = registry.snapshot()

            except ValueError as error:
                inconsistencies.append(repr(error))
                continue

            snapshot_count += 1

            if snapshot.requests_failed != snapshot.requests_total:
                inconsistencies.append(
                    f"total={snapshot.requests_total} failed={snapshot.requests_failed}"
                )

    reader = threading.Thread(target=read_snapshots)
    reader.start()

    try:
        run_in_threads(4, write_failed_requests)

    finally:
        writers_done.set()
        reader.join()

    assert snapshot_count > 0
    assert inconsistencies == []
    assert registry.snapshot().requests_failed == 8000
