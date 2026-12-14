"""LangChain callback handler that feeds LLM and tool metrics into a registry.

The backend's ``ChatService`` creates one ``MetricsCallbackHandler`` per chat
request and passes it in the run config (``config={"callbacks": [handler]}``).
LangChain and LangGraph then report every model call and every tool run of
that request (including nested subagents) to the handler, which forwards
them to the process-wide ``MetricsRegistry`` and also keeps the request's own
token total in ``handler.usage``.

Contract
--------
``UNKNOWN_TOOL_NAME``
    ``"unknown_tool"``: the name a tool call is recorded under when LangChain
    reports no usable tool name.

``MetricsCallbackHandler(registry: MetricsRegistry)``
    A ``langchain_core.callbacks.BaseCallbackHandler`` (subclassing it is the
    framework's required extension point; all behaviour lives in the
    composed registry). ``run_inline = True`` (see "Sync and async runs").

    ``usage: TokenUsage`` (read-only property)
        The tokens of every LLM call this handler has seen, starting from
        ``TokenUsage.zero()``. One handler per request therefore gives
        per-request usage, while the registry accumulates the process total.

    ``on_chat_model_start(serialized, messages, ...)``
        An explicit no-op. ``BaseCallbackHandler``'s version raises
        ``NotImplementedError``, which LangChain's callback manager catches on
        every chat-model call to fall back to ``on_llm_start``, first
        rendering the whole message history with ``get_buffer_string``
        (``handle_event`` and ``_ahandle_event_for_handler`` in
        ``langchain_core/callbacks/manager.py``). Defining it skips that
        wasted work.

    ``on_llm_end(response, ...)``
        **Always** counts exactly one LLM call (``registry.record_llm_call``),
        with the call's token usage, chosen by these rules:

        1. The ``usage_metadata`` of the *first* generation whose message is an
           ``AIMessage`` carrying it. (``input_tokens``, ``output_tokens``,
           ``total_tokens``.)
        2. Only if no generation carries it: ``response.llm_output
           ["token_usage"]`` (``prompt_tokens``, ``completion_tokens``,
           ``total_tokens``), the legacy OpenAI-style report.
        3. Otherwise zero tokens.

        A report that is ``None`` or an empty mapping counts as *absent* (an
        empty ``token_usage`` is what ``LLMResult.flatten()`` gives every
        prompt after the first, and what some providers send).

        One model call produces one usage report, so the usage is never
        summed over generations: the first generation carrying
        ``usage_metadata`` is used. The reason: ``langchain-openai`` copies
        the *whole response's* usage onto *every* choice when ``n > 1``
        (``ChatOpenAI._create_chat_result``), so summing would multiply the
        count by ``n``; ``langchain_core``'s own
        ``UsageMetadataCallbackHandler`` likewise reads only the first
        generation. Rule 2 is never added to rule 1 for the same call, so
        nothing is double counted.

        Both sources go through one validation step. A present report that
        cannot form a valid ``TokenUsage`` (not a mapping, missing keys,
        non-integer or negative counts, or a total different from input +
        output) is logged as **one** warning and counted as zero tokens; the
        call is still counted. ``AIMessage`` validates ``usage_metadata`` only
        at construction, and providers assign it afterwards
        (``langchain-openai`` does), so a malformed report can reach the
        handler.

    ``on_tool_start(serialized, input_str, ..., run_id)``
        Remembers the tool's name (``serialized["name"]``, or
        ``UNKNOWN_TOOL_NAME`` when it is missing or blank) under ``run_id``.

    ``on_tool_end(output, ..., run_id)`` / ``on_tool_error(error, ..., run_id)``
        Records one call for the remembered tool name
        (``registry.record_tool_call``) and forgets the ``run_id``. The call
        is a **failure** when ``on_tool_error`` fired, **or** when
        ``on_tool_end``'s output is a ``ToolMessage`` with
        ``status == "error"``. Any other output is a success. A ``run_id``
        that was never started (or already finished) is logged as a warning
        and not counted, so a call is never counted twice.

How tool failures reach callbacks
---------------------------------
Verified against the installed source of langchain-core 1.9.4,
langgraph-prebuilt 1.1.3 and langchain 1.6.0:

* ``BaseTool.run`` / ``arun`` (``langchain_core/tools/base.py``): an
  exception the tool does not handle, including invalid arguments
  (``ValidationError`` with ``handle_validation_error`` unset), fires
  ``on_tool_error`` and is re-raised.
* A ``ToolException`` handled by the tool's own ``handle_tool_error`` (or a
  ``ValidationError`` handled by ``handle_validation_error``) does **not**
  fire ``on_tool_error``: it fires ``on_tool_end`` with
  ``status="error"``. The output is a ``ToolMessage(status="error")`` only
  when the tool was invoked with a tool call (it has a ``tool_call_id``), as
  LangGraph's ``ToolNode`` and ``create_agent`` always do. When a tool is
  invoked with plain arguments, the output is the bare error text and the
  failure is invisible to every callback handler; it is counted as a
  success. Without the ``ToolMessage`` rule above, every handled tool error
  in an agent would read as a success and the failure rate would be 0.
* ``ToolNode`` (``langgraph/prebuilt/tool_node.py``, used by
  ``langchain.agents.create_agent``) calls ``tool.invoke``; when the tool
  raises, the tool's run has already fired ``on_tool_error`` before
  ``ToolNode`` turns the exception into an error ``ToolMessage`` (that
  message is never passed to callbacks, so nothing is counted twice).
* Known blind spot: a model call naming a tool that does not exist gets an
  error ``ToolMessage`` from ``ToolNode._validate_tool_call`` without any
  tool run starting, so no callback fires and it is not counted.
* A tool run cancelled by asyncio, or interrupted by a LangGraph
  ``interrupt()``, ends through ``on_tool_error`` and counts as a failure.
* Failed LLM calls (``on_llm_error``) are not counted as LLM calls; they
  surface as failed requests.

Sync and async runs, and thread safety
--------------------------------------
In sync runs LangChain calls handler methods on the thread running the
chain. In async runs (``ainvoke``), ``_ahandle_event_for_handler`` in
``langchain_core/callbacks/manager.py`` runs each method of a sync handler
like this one on the event loop's default thread pool
(``run_in_executor``), unless the handler sets ``run_inline = True``, in
which case it is called directly on the event loop thread. Either way each
event is awaited before the run continues, so ``on_tool_start`` always
completes before the matching ``on_tool_end``.

This handler sets ``run_inline = True`` (as LangChain's own tracer does):
its methods never block (they only take short locks; with
``on_chat_model_start`` defined, LangChain's fallback that renders the
message history is never run on the event loop), so the thread hop would be
pure overhead, and on the shared default executor callbacks would
queue behind sync tools, which LangChain also runs there. ``run_inline`` is
not what makes the handler correct, though: parallel tool calls and
concurrent requests can still call it from several threads at once, so one
lock guards its own state (the run-id map and ``usage``) and the registry
has its own lock.

Errors
------
LangChain catches exceptions raised by callback handlers and only logs them
(``raise_error`` is left ``False``): a metrics problem must never break a chat
request. This handler does not rely on that: invalid usage reports and
unknown run ids are handled and logged here, as described above.

What this module deliberately does not do
-----------------------------------------
* It does not record requests, latency or guardrails; the API middleware and
  the guardrails call the registry directly.
* It does not track model names, costs or per-model usage.
* It does not keep tool inputs or outputs (they may contain user data).
"""

import logging
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from pydantic import ValidationError

from marathon_coach.utils.observability.metrics import MetricsRegistry
from marathon_coach.utils.schemas.usage import TokenUsage

_logger = logging.getLogger(__name__)

UNKNOWN_TOOL_NAME = "unknown_tool"


# =============================================================================
# Token usage extraction
# =============================================================================


class _InvalidUsageReportError(ValueError):
    """A provider's usage report cannot be turned into a valid ``TokenUsage``."""


@dataclass(frozen=True, slots=True)
class _UsageReportFormat:
    """Where a usage report comes from and which keys hold its three counts."""

    source: str
    input_key: str
    output_key: str
    total_key: str


_MESSAGE_USAGE_FORMAT = _UsageReportFormat(
    source="usage_metadata",
    input_key="input_tokens",
    output_key="output_tokens",
    total_key="total_tokens",
)

_LEGACY_USAGE_FORMAT = _UsageReportFormat(
    source="llm_output['token_usage']",
    input_key="prompt_tokens",
    output_key="completion_tokens",
    total_key="total_tokens",
)


def _usage_from_report(report: object, report_format: _UsageReportFormat) -> TokenUsage | None:
    """Validate one usage report, from either source, into a ``TokenUsage``.

    This is the single validation step for both report formats. Returns
    ``None`` when the report is absent: ``None`` or an empty mapping.

    Raises:
        _InvalidUsageReportError: the report is present but is not a mapping,
            or its counts do not form a valid ``TokenUsage``.
    """

    if report is None:
        return None

    if not isinstance(report, Mapping):
        raise _InvalidUsageReportError(f"{report_format.source} must be a mapping (got {report!r})")

    if not report:
        return None

    # .get (not [...]): a missing key becomes None and fails validation below,
    # instead of escaping as a KeyError that LangChain would swallow.
    try:
        return TokenUsage.model_validate(
            {
                "input_tokens": report.get(report_format.input_key),
                "output_tokens": report.get(report_format.output_key),
                "total_tokens": report.get(report_format.total_key),
            }
        )

    except ValidationError as validation_error:
        raise _InvalidUsageReportError(
            f"{report_format.source} {dict(report)!r} is not a valid token usage"
        ) from validation_error


def _first_message_usage(response: LLMResult) -> TokenUsage | None:
    """Rule 1: the usage of the first generation whose ``AIMessage`` reports one.

    Raises:
        _InvalidUsageReportError: that first report is invalid.
    """

    for generations_of_one_prompt in response.generations:
        for generation in generations_of_one_prompt:
            if not isinstance(generation, ChatGeneration):
                continue

            if not isinstance(generation.message, AIMessage):
                continue

            usage = _usage_from_report(generation.message.usage_metadata, _MESSAGE_USAGE_FORMAT)

            if usage is not None:
                return usage

    return None


def _legacy_llm_output_usage(response: LLMResult) -> TokenUsage | None:
    """Rule 2: the usage in ``llm_output["token_usage"]``, if one is reported.

    Raises:
        _InvalidUsageReportError: the report is invalid.
    """

    if response.llm_output is None:
        return None

    return _usage_from_report(response.llm_output.get("token_usage"), _LEGACY_USAGE_FORMAT)


def _token_usage_of(response: LLMResult) -> TokenUsage:
    """The usage of one LLM call, by the rules in the module docstring."""

    try:
        usage = _first_message_usage(response)

        # The fallback is consulted only when no generation reported usage,
        # so one call's tokens are never taken from two sources.
        if usage is None:
            usage = _legacy_llm_output_usage(response)

    except _InvalidUsageReportError as invalid_report:
        _logger.warning("Counting an LLM call as zero tokens: %s", invalid_report)
        return TokenUsage.zero()

    if usage is None:
        return TokenUsage.zero()

    return usage


# =============================================================================
# Tool helpers
# =============================================================================


def _tool_name_of(serialized: Mapping[str, Any]) -> str:
    """The tool name LangChain reports in ``on_tool_start``, or ``UNKNOWN_TOOL_NAME``."""

    tool_name = serialized.get("name")

    if isinstance(tool_name, str) and tool_name.strip():
        return tool_name

    return UNKNOWN_TOOL_NAME


def _is_error_tool_message(output: object) -> bool:
    """Whether a tool's output is a ``ToolMessage`` marking a handled failure."""

    return isinstance(output, ToolMessage) and output.status == "error"


# =============================================================================
# Callback handler
# =============================================================================


class MetricsCallbackHandler(BaseCallbackHandler):
    """Forwards LLM and tool events to a ``MetricsRegistry``; see the module docstring."""

    # Called directly on the event loop in async runs: the methods never block,
    # so a thread-pool hop per event would be pure overhead (see the docstring).
    run_inline = True

    def __init__(self, registry: MetricsRegistry) -> None:
        super().__init__()

        self._registry = registry

        # ----- Guarded by _lock -----
        self._lock = threading.Lock()
        self._usage = TokenUsage.zero()
        self._tool_names_by_run_id: dict[UUID, str] = {}

    # -------------------------------------------------------------------------
    # Per-handler usage
    # -------------------------------------------------------------------------

    @property
    def usage(self) -> TokenUsage:
        """Tokens of every LLM call this handler has seen."""

        with self._lock:
            return self._usage

    # -------------------------------------------------------------------------
    # LLM events
    # -------------------------------------------------------------------------

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Do nothing, so LangChain skips its ``on_llm_start`` fallback (see the docstring)."""

    def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        """Count one LLM call with its token usage."""

        usage = _token_usage_of(response)

        self._registry.record_llm_call(usage)

        with self._lock:
            self._usage = self._usage.combine(usage)

    # -------------------------------------------------------------------------
    # Tool events
    # -------------------------------------------------------------------------

    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        inputs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Remember which tool ``run_id`` belongs to until it ends."""

        tool_name = _tool_name_of(serialized)

        with self._lock:
            self._tool_names_by_run_id[run_id] = tool_name

    def on_tool_end(
        self,
        output: Any,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        """Count the tool call; an error ``ToolMessage`` is a handled failure."""

        self._finish_tool_run(run_id, succeeded=not _is_error_tool_message(output))

    def on_tool_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        """Count the tool call as a failure."""

        self._finish_tool_run(run_id, succeeded=False)

    def _finish_tool_run(self, run_id: UUID, succeeded: bool) -> None:
        """Record the call for the tool started under ``run_id`` and forget the run."""

        with self._lock:
            tool_name = self._tool_names_by_run_id.pop(run_id, None)

        if tool_name is None:
            _logger.warning("Tool run %s ended without a recorded start; not counted", run_id)
            return

        self._registry.record_tool_call(tool_name, succeeded=succeeded)
