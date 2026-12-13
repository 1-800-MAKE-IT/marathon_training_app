"""Unit tests for ``marathon_coach.utils.schemas.system``.

Contract under test
-------------------
* ``HealthStatus``: ``status`` is ``ok`` / ``degraded``, ``version`` is
  non-empty, counts are ``>= 0``.
* ``ToolStats``: non-negative counters with ``failures <= calls`` (equality is
  the accepted boundary); computed ``failure_rate`` is ``0.0`` without calls.
* ``MetricsSnapshot``: non-negative counters, ``requests_failed <=
  requests_total``, ``tool_failures <= tool_calls``, timezone-aware
  ``started_at``, finite non-negative ``uptime_seconds`` and latency
  percentiles, non-negative guardrail trigger counts, and computed
  ``tool_failure_rate``. The percentiles are both ``None`` or both set, with
  ``p50 <= p95`` (equality is the accepted boundary).
* ``ErrorResponse``: non-empty ``error_code`` and ``message``; ``request_id``
  is ``OptionalText``: it defaults to ``None`` and blank input becomes ``None``.
* Computed fields appear in dumps; an incoming computed value is discarded
  and recomputed, while unknown fields are still rejected.
* Models forbid reassignment and survive a JSON round trip, including nested
  computed fields.

No test reads the wall clock: every date and time below is a fixed literal.
"""

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from marathon_coach.utils.schemas.system import (
    ErrorResponse,
    HealthStatus,
    MetricsSnapshot,
    ToolStats,
)
from marathon_coach.utils.schemas.usage import TokenUsage

# =============================================================================
# Helpers
# =============================================================================


def valid_health_fields() -> dict[str, object]:
    return {
        "status": "ok",
        "version": "0.1.0",
        "knowledge_base_ready": True,
        "document_count": 12,
        "chunk_count": 340,
    }


def valid_snapshot_fields() -> dict[str, object]:
    """A snapshot mapping that passes every validator; tests override single keys."""
    return {
        "session_id": "5d41402abc4b2a76b9719d911017c592",
        "started_at": "2026-12-13T08:00:00Z",
        "uptime_seconds": 3600.0,
        "requests_total": 10,
        "requests_failed": 1,
        "llm_calls": 25,
        "token_usage": {"input_tokens": 9000, "output_tokens": 1000, "total_tokens": 10000},
        "tool_calls": 8,
        "tool_failures": 2,
        "per_tool": {
            "consult_research": {"calls": 6, "failures": 2},
            "calculate_pace": {"calls": 2, "failures": 0},
        },
        "guardrail_triggers": {"pii_redacted": 3},
        "latency_ms_p50": 850.0,
        "latency_ms_p95": 2400.0,
    }


def snapshot_with(field_name: str, value: object) -> MetricsSnapshot:
    return MetricsSnapshot.model_validate(valid_snapshot_fields() | {field_name: value})


# =============================================================================
# HealthStatus
# =============================================================================


@pytest.mark.parametrize("status", ["ok", "degraded"])
def test_health_accepts_both_statuses(status: str) -> None:
    health = HealthStatus.model_validate(valid_health_fields() | {"status": status})

    assert health.status == status


def test_health_rejects_unknown_status() -> None:
    with pytest.raises(ValidationError):
        HealthStatus.model_validate(valid_health_fields() | {"status": "down"})


@pytest.mark.parametrize("field_name", ["document_count", "chunk_count"])
def test_health_accepts_zero_counts(field_name: str) -> None:
    health = HealthStatus.model_validate(valid_health_fields() | {field_name: 0})

    assert getattr(health, field_name) == 0


@pytest.mark.parametrize("field_name", ["document_count", "chunk_count"])
def test_health_rejects_negative_counts(field_name: str) -> None:
    with pytest.raises(ValidationError):
        HealthStatus.model_validate(valid_health_fields() | {field_name: -1})


def test_health_rejects_empty_version() -> None:
    with pytest.raises(ValidationError):
        HealthStatus.model_validate(valid_health_fields() | {"version": " "})


def test_health_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError, match="extra"):
        HealthStatus.model_validate(valid_health_fields() | {"uptime": 1})


def test_health_json_round_trip() -> None:
    health = HealthStatus(
        status="degraded",
        version="0.1.0",
        knowledge_base_ready=False,
        document_count=0,
        chunk_count=0,
    )

    assert HealthStatus.model_validate_json(health.model_dump_json()) == health


# =============================================================================
# ToolStats
# =============================================================================


def test_tool_stats_accept_failures_equal_to_calls() -> None:
    stats = ToolStats(calls=3, failures=3)

    assert stats.failure_rate == 1.0


def test_tool_stats_reject_failures_above_calls() -> None:
    with pytest.raises(ValidationError, match="must not exceed calls"):
        ToolStats(calls=3, failures=4)


@pytest.mark.parametrize(("calls", "failures"), [(-1, 0), (0, -1)])
def test_tool_stats_reject_negative_counters(calls: int, failures: int) -> None:
    with pytest.raises(ValidationError):
        ToolStats(calls=calls, failures=failures)


def test_tool_stats_failure_rate_is_zero_without_calls() -> None:
    assert ToolStats(calls=0, failures=0).failure_rate == 0.0


def test_tool_stats_failure_rate_is_failures_over_calls() -> None:
    assert ToolStats(calls=4, failures=1).failure_rate == 0.25


def test_tool_stats_failure_rate_appears_in_dumps() -> None:
    stats = ToolStats(calls=4, failures=1)

    assert stats.model_dump() == {"calls": 4, "failures": 1, "failure_rate": 0.25}


def test_tool_stats_discard_incoming_failure_rate() -> None:
    stats = ToolStats.model_validate({"calls": 4, "failures": 1, "failure_rate": 0.9})

    assert stats.failure_rate == 0.25


def test_tool_stats_still_reject_unknown_fields() -> None:
    with pytest.raises(ValidationError, match="extra"):
        ToolStats.model_validate({"calls": 4, "failures": 1, "successes": 3})


def test_tool_stats_json_round_trip() -> None:
    stats = ToolStats(calls=4, failures=1)

    assert ToolStats.model_validate_json(stats.model_dump_json()) == stats


# =============================================================================
# MetricsSnapshot: happy path and computed rate
# =============================================================================


def test_snapshot_accepts_valid_fields() -> None:
    snapshot = MetricsSnapshot(
        session_id="5d41402abc4b2a76b9719d911017c592",
        started_at=datetime(2026, 12, 13, 8, 0, tzinfo=UTC),
        uptime_seconds=0.0,
        requests_total=0,
        requests_failed=0,
        llm_calls=0,
        token_usage=TokenUsage.zero(),
        tool_calls=0,
        tool_failures=0,
        per_tool={},
        guardrail_triggers={},
    )

    # Percentiles default to ``None`` before any request has been recorded.
    assert snapshot.latency_ms_p50 is None
    assert snapshot.latency_ms_p95 is None
    assert snapshot.tool_failure_rate == 0.0


def test_snapshot_tool_failure_rate_is_failures_over_calls() -> None:
    snapshot = MetricsSnapshot.model_validate(valid_snapshot_fields())

    assert snapshot.tool_failure_rate == 0.25
    assert snapshot.per_tool["consult_research"].failure_rate == pytest.approx(1 / 3)


def test_snapshot_discards_incoming_tool_failure_rate() -> None:
    assert snapshot_with("tool_failure_rate", 0.99).tool_failure_rate == 0.25


# =============================================================================
# MetricsSnapshot: invariants and constraints
# =============================================================================


def test_snapshot_accepts_failed_requests_equal_to_total() -> None:
    assert snapshot_with("requests_failed", 10).requests_failed == 10


def test_snapshot_rejects_failed_requests_above_total() -> None:
    with pytest.raises(ValidationError, match="requests_failed"):
        snapshot_with("requests_failed", 11)


def test_snapshot_accepts_tool_failures_equal_to_tool_calls() -> None:
    assert snapshot_with("tool_failures", 8).tool_failure_rate == 1.0


def test_snapshot_rejects_tool_failures_above_tool_calls() -> None:
    with pytest.raises(ValidationError, match="tool_failures"):
        snapshot_with("tool_failures", 9)


@pytest.mark.parametrize(
    "field_name",
    ["requests_total", "requests_failed", "llm_calls", "tool_calls", "tool_failures"],
)
def test_snapshot_rejects_negative_counters(field_name: str) -> None:
    with pytest.raises(ValidationError):
        snapshot_with(field_name, -1)


def test_snapshot_rejects_naive_started_at() -> None:
    with pytest.raises(ValidationError):
        snapshot_with("started_at", datetime(2026, 12, 13, 8, 0))


@pytest.mark.parametrize("uptime_seconds", [-0.001, float("inf"), float("nan")])
def test_snapshot_rejects_negative_or_non_finite_uptime(uptime_seconds: float) -> None:
    with pytest.raises(ValidationError):
        snapshot_with("uptime_seconds", uptime_seconds)


def snapshot_with_percentiles(
    median_latency_ms: float | None, tail_latency_ms: float | None
) -> MetricsSnapshot:
    return MetricsSnapshot.model_validate(
        valid_snapshot_fields()
        | {"latency_ms_p50": median_latency_ms, "latency_ms_p95": tail_latency_ms}
    )


@pytest.mark.parametrize(
    ("median_latency_ms", "tail_latency_ms"),
    [(None, None), (0.0, 0.0), (500.0, 500.0), (100.0, 900.0)],
)
def test_snapshot_accepts_consistent_percentiles(
    median_latency_ms: float | None, tail_latency_ms: float | None
) -> None:
    snapshot = snapshot_with_percentiles(median_latency_ms, tail_latency_ms)

    assert snapshot.latency_ms_p50 == median_latency_ms
    assert snapshot.latency_ms_p95 == tail_latency_ms


@pytest.mark.parametrize(("median_latency_ms", "tail_latency_ms"), [(100.0, None), (None, 900.0)])
def test_snapshot_rejects_only_one_percentile_set(
    median_latency_ms: float | None, tail_latency_ms: float | None
) -> None:
    with pytest.raises(ValidationError, match="both be set or both be None"):
        snapshot_with_percentiles(median_latency_ms, tail_latency_ms)


def test_snapshot_rejects_median_above_tail_latency() -> None:
    with pytest.raises(ValidationError, match="must not exceed latency_ms_p95"):
        snapshot_with_percentiles(500.001, 500.0)


@pytest.mark.parametrize("field_name", ["latency_ms_p50", "latency_ms_p95"])
@pytest.mark.parametrize("latency_ms", [-0.001, float("inf"), float("nan")])
def test_snapshot_rejects_negative_or_non_finite_latency(
    field_name: str, latency_ms: float
) -> None:
    with pytest.raises(ValidationError):
        snapshot_with(field_name, latency_ms)


def test_snapshot_rejects_negative_guardrail_trigger_counts() -> None:
    with pytest.raises(ValidationError):
        snapshot_with("guardrail_triggers", {"pii_redacted": -1})


def test_snapshot_rejects_invalid_nested_tool_stats() -> None:
    with pytest.raises(ValidationError, match="must not exceed calls"):
        snapshot_with("per_tool", {"calculate_pace": {"calls": 1, "failures": 2}})


def test_snapshot_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError, match="extra"):
        snapshot_with("memory_bytes", 1024)


def test_snapshot_is_immutable() -> None:
    snapshot = MetricsSnapshot.model_validate(valid_snapshot_fields())

    with pytest.raises(ValidationError):
        snapshot.requests_total = 99  # type: ignore[misc]


# =============================================================================
# MetricsSnapshot: serialisation
# =============================================================================


def test_snapshot_json_round_trip_includes_every_computed_rate() -> None:
    snapshot = MetricsSnapshot.model_validate(valid_snapshot_fields())

    dumped = snapshot.model_dump_json()
    restored = MetricsSnapshot.model_validate_json(dumped)

    assert '"tool_failure_rate":0.25' in dumped
    assert '"failure_rate":0.0' in dumped
    assert restored == snapshot


def test_snapshot_python_dump_round_trip() -> None:
    snapshot = MetricsSnapshot.model_validate(valid_snapshot_fields())

    assert MetricsSnapshot.model_validate(snapshot.model_dump()) == snapshot


# =============================================================================
# ErrorResponse
# =============================================================================


def test_error_response_request_id_defaults_to_none() -> None:
    error = ErrorResponse(error_code="not_found", message="No such entry.")

    assert error.request_id is None


@pytest.mark.parametrize("blank_request_id", ["", "   "])
def test_error_response_blank_request_id_becomes_none(blank_request_id: str) -> None:
    error = ErrorResponse(
        error_code="not_found", message="No such entry.", request_id=blank_request_id
    )

    assert error.request_id is None


@pytest.mark.parametrize("field_name", ["error_code", "message"])
def test_error_response_rejects_empty_text(field_name: str) -> None:
    fields: dict[str, object] = {"error_code": "not_found", "message": "No such entry."}

    with pytest.raises(ValidationError):
        ErrorResponse.model_validate(fields | {field_name: ""})


def test_error_response_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError, match="extra"):
        ErrorResponse.model_validate({"error_code": "x", "message": "y", "detail": "z"})


def test_error_response_is_immutable() -> None:
    error = ErrorResponse(error_code="not_found", message="No such entry.")

    with pytest.raises(ValidationError):
        error.message = "Changed"  # type: ignore[misc]


def test_error_response_json_round_trip() -> None:
    error = ErrorResponse(error_code="upstream_failure", message="Model error.", request_id="r-1")

    assert ErrorResponse.model_validate_json(error.model_dump_json()) == error
