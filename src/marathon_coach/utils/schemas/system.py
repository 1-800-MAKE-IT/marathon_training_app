"""System boundary contracts: health, metrics snapshots and error bodies.

These models travel over ``GET /v1/health``, ``GET /v1/metrics`` and every
non-2xx response (see ``docs/architecture.md`` section 5.2). The metrics
registry in ``utils/observability`` produces ``MetricsSnapshot``.

Contract
--------
``HealthStatus{status, version, knowledge_base_ready, document_count, chunk_count}``
    ``status`` is ``"ok"`` or ``"degraded"``; ``version`` is non-empty; the
    counts are ``>= 0``. No cross-field rule is enforced: the backend decides
    what "degraded" means.

``ToolStats{calls, failures}`` + computed ``failure_rate``
    Per-tool call counters. ``calls >= 0``, ``failures >= 0`` and
    ``failures <= calls``. ``failure_rate`` is ``failures / calls``, or ``0.0``
    when there have been no calls.

``MetricsSnapshot`` + computed ``tool_failure_rate``
    A point-in-time copy of the process-wide metrics.

    Fields
        ``session_id``          non-empty identifier of the backend process run.
        ``started_at``          timezone-aware ``datetime`` of the session start.
        ``uptime_seconds``      finite float ``>= 0``.
        ``requests_total``      ``>= 0``.
        ``requests_failed``     ``>= 0`` and ``<= requests_total``.
        ``llm_calls``           ``>= 0``.
        ``token_usage``         cumulative ``TokenUsage``.
        ``tool_calls``          ``>= 0``.
        ``tool_failures``       ``>= 0`` and ``<= tool_calls``.
        ``per_tool``            tool name -> ``ToolStats``.
        ``guardrail_triggers``  guardrail flag value -> count ``>= 0``.
        ``latency_ms_p50``      finite float ``>= 0``, or ``None`` before the
        ``latency_ms_p95``      first request has been recorded.

    Invariants (each violation raises ``pydantic.ValidationError``)
        * ``requests_failed <= requests_total``.
        * ``tool_failures <= tool_calls``.
        * ``latency_ms_p50`` and ``latency_ms_p95`` are both ``None`` or both
          set (they come from the same latency window), and when set
          ``latency_ms_p50 <= latency_ms_p95``.

    ``tool_failure_rate`` is ``tool_failures / tool_calls``, or ``0.0`` when
    there have been no tool calls.

    ``per_tool`` and ``guardrail_triggers`` are ``dict`` fields, so (as
    documented in ``base.py``) their contents are read-only by convention only.

``ErrorResponse{error_code, message, request_id}``
    The body of every error response. ``error_code`` and ``message`` are
    non-empty; ``request_id`` is ``OptionalText``: ``None`` (never ``""``) when
    the error happened before a request id was assigned.

Computed fields
---------------
Rates are computed fields rather than stored fields, so they can never
disagree with the counters they are derived from. They appear in every dump
(``model_dump`` / ``model_dump_json``), so clients receive them.
``StrictModel`` (see ``base.py``) drops computed field names from mapping input
before validation, so an incoming rate is ignored and recomputed while any
other unknown field is still rejected. Producers never need to send them.

Errors
------
Every violated constraint raises ``pydantic.ValidationError``.

What this module deliberately does not do
-----------------------------------------
* It does not collect metrics or compute percentiles; that is the metrics
  registry's job.
* It does not check that ``per_tool`` sums to ``tool_calls`` or that
  ``guardrail_triggers`` keys are known flags: the snapshot reports what the
  registry recorded.
"""

from typing import Literal, Self

from pydantic import AwareDatetime, Field, NonNegativeInt, computed_field, model_validator

from marathon_coach.utils.schemas.base import OptionalText, StrictModel
from marathon_coach.utils.schemas.usage import TokenUsage

# =============================================================================
# Helpers
# =============================================================================


def _failure_rate(failures: int, attempts: int) -> float:
    """Fraction of failed attempts; ``0.0`` when nothing has been attempted."""
    if attempts == 0:
        return 0.0

    return failures / attempts


# =============================================================================
# Health
# =============================================================================


class HealthStatus(StrictModel):
    """Liveness and readiness information for ``GET /v1/health``."""

    status: Literal["ok", "degraded"]
    version: str = Field(min_length=1)
    knowledge_base_ready: bool
    document_count: int = Field(ge=0)
    chunk_count: int = Field(ge=0)


# =============================================================================
# Metrics
# =============================================================================


class ToolStats(StrictModel):
    """Call and failure counters for one tool, with the derived failure rate."""

    calls: int = Field(ge=0)
    failures: int = Field(ge=0)

    @model_validator(mode="after")
    def check_failures_within_calls(self) -> Self:
        """A tool cannot fail more often than it was called."""
        if self.failures > self.calls:
            raise ValueError(f"failures ({self.failures}) must not exceed calls ({self.calls})")

        return self

    @computed_field  # type: ignore[prop-decorator]
    @property
    def failure_rate(self) -> float:
        """``failures / calls``, or ``0.0`` when there have been no calls."""
        return _failure_rate(failures=self.failures, attempts=self.calls)


class MetricsSnapshot(StrictModel):
    """A point-in-time copy of the backend's process-wide metrics."""

    session_id: str = Field(min_length=1)
    started_at: AwareDatetime

    # ``allow_inf_nan=False`` on unbounded floats because JSON cannot represent
    # inf/NaN, so such a value would not survive the HTTP boundary.
    uptime_seconds: float = Field(ge=0, allow_inf_nan=False)

    requests_total: int = Field(ge=0)
    requests_failed: int = Field(ge=0)
    llm_calls: int = Field(ge=0)
    token_usage: TokenUsage
    tool_calls: int = Field(ge=0)
    tool_failures: int = Field(ge=0)
    per_tool: dict[str, ToolStats]
    guardrail_triggers: dict[str, NonNegativeInt]
    latency_ms_p50: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    latency_ms_p95: float | None = Field(default=None, ge=0, allow_inf_nan=False)

    # -------------------------------------------------------------------------
    # Invariants
    # -------------------------------------------------------------------------

    @model_validator(mode="after")
    def check_failed_requests_within_total(self) -> Self:
        """More requests cannot fail than were received."""
        if self.requests_failed > self.requests_total:
            raise ValueError(
                f"requests_failed ({self.requests_failed}) must not exceed "
                f"requests_total ({self.requests_total})"
            )

        return self

    @model_validator(mode="after")
    def check_tool_failures_within_calls(self) -> Self:
        """Tools cannot fail more often than they were called."""
        if self.tool_failures > self.tool_calls:
            raise ValueError(
                f"tool_failures ({self.tool_failures}) must not exceed "
                f"tool_calls ({self.tool_calls})"
            )

        return self

    @model_validator(mode="after")
    def check_latency_percentiles_are_consistent(self) -> Self:
        """Percentiles come from one latency window: both exist or neither, and p50 <= p95."""
        median_latency_ms = self.latency_ms_p50
        tail_latency_ms = self.latency_ms_p95

        if median_latency_ms is None and tail_latency_ms is None:
            return self

        if median_latency_ms is None or tail_latency_ms is None:
            raise ValueError(
                "latency_ms_p50 and latency_ms_p95 must both be set or both be None "
                f"(got p50={median_latency_ms}, p95={tail_latency_ms})"
            )

        if median_latency_ms > tail_latency_ms:
            raise ValueError(
                f"latency_ms_p50 ({median_latency_ms}) must not exceed "
                f"latency_ms_p95 ({tail_latency_ms})"
            )

        return self

    # -------------------------------------------------------------------------
    # Derived values
    # -------------------------------------------------------------------------

    @computed_field  # type: ignore[prop-decorator]
    @property
    def tool_failure_rate(self) -> float:
        """``tool_failures / tool_calls``, or ``0.0`` when there have been no tool calls."""
        return _failure_rate(failures=self.tool_failures, attempts=self.tool_calls)


# =============================================================================
# Errors
# =============================================================================


class ErrorResponse(StrictModel):
    """The JSON body of every non-2xx API response."""

    error_code: str = Field(min_length=1)
    message: str = Field(min_length=1)
    request_id: OptionalText = None
