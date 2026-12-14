"""Unit tests for ``marathon_coach.utils.observability.callbacks``.

The handler is driven by real LangChain and LangGraph objects wherever
possible: fake chat models from ``langchain_core`` (``GenericFakeChatModel``,
``FakeMessagesListChatModel``) whose messages carry ``usage_metadata``, real
``@tool`` / ``StructuredTool`` tools invoked with ``config={"callbacks": ...}``,
LangGraph's ``ToolNode``, and a full ``langchain.agents.create_agent`` run.
Only the rules for parsing an ``LLMResult`` are exercised by calling
``on_llm_end`` directly, with real ``langchain_core.outputs`` objects shaped
the way providers build them (for example ``n > 1`` choices sharing one usage
report, exactly as ``ChatOpenAI._create_chat_result`` does).

What is verified
----------------
LLM calls
    * sync ``invoke`` and async ``ainvoke`` of a real fake chat model count one
      call with the message's ``usage_metadata``, in the registry and in
      ``handler.usage``;
    * a message without usage counts the call with zero tokens;
    * ``handler.usage`` is per handler, the registry total is shared;
    * a model whose result carries only ``llm_output["token_usage"]`` uses
      that fallback;
    * parsing rules: usage from the first generation that carries it, also
      when later generations carry *different* usage; ``n`` generations
      sharing one report count it once; ``usage_metadata`` wins over a
      *different* ``llm_output`` report (never summed, never preferred);
      ``llm_output`` without ``token_usage``, with ``None`` or with an empty
      ``{}``, means zero tokens and no warning; an empty ``usage_metadata``
      is absent too, so the next generation is used; a legacy ``Generation``
      without a message falls back to ``llm_output``;
    * invalid reports (total mismatch, negative counts, missing keys,
      non-mapping reports, from either source) are logged as exactly one
      warning and count zero tokens while the call is still counted; an
      invalid ``usage_metadata`` does not fall back to ``llm_output``;
    * a real chat model whose provider assigns a *partial* ``usage_metadata``
      after constructing the message (as ``langchain-openai`` assigns it)
      still has its call counted, with one warning.

Chat model start
    ``on_chat_model_start`` is implemented, so LangChain never falls back to
    calling ``on_llm_start`` for a chat model (sync and async).

Tool calls
    * a successful tool counts a success;
    * a tool raising an unhandled error (sync and async) counts a failure and
      the error still propagates;
    * invalid arguments count a failure;
    * a ``handle_tool_error=True`` tool invoked with a tool call returns a
      ``ToolMessage(status="error")`` and counts a failure;
    * the same tool invoked with plain arguments returns bare text, which no
      callback can tell from success (documented blind spot);
    * ``ToolNode`` (sync and async) with successful, handled, unhandled and
      invalid-argument calls counts each correctly and never twice, while a
      call to an unknown tool is not counted (documented blind spot);
    * a full ``create_agent`` run (sync and async) counts both model calls
      with their usage and both tool calls with one handled failure.

Handler bookkeeping
    * an end or error for an unknown or already finished ``run_id`` is
      logged and not counted;
    * a missing or blank tool name is recorded as ``unknown_tool``;
    * in async runs the handler runs inline on the event loop thread
      (``run_inline``);
    * concurrency: 16 threads, and a sync ``ToolNode`` running 40 parallel
      tool calls on its thread pool, produce exact totals.
"""

import asyncio
import logging
import sys
import threading
from collections.abc import Iterator
from typing import Any
from uuid import uuid4

import pytest
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import (
    FakeMessagesListChatModel,
    GenericFakeChatModel,
)
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.messages.tool import tool_call
from langchain_core.outputs import ChatGeneration, ChatResult, Generation, LLMResult
from langchain_core.tools import StructuredTool, ToolException, tool
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from marathon_coach.utils.observability.callbacks import (
    UNKNOWN_TOOL_NAME,
    MetricsCallbackHandler,
)
from marathon_coach.utils.observability.metrics import MetricsRegistry
from marathon_coach.utils.schemas.usage import TokenUsage

CALLBACKS_LOGGER_NAME = "marathon_coach.utils.observability.callbacks"

# =============================================================================
# Fixtures and helpers
# =============================================================================


def usage_metadata(input_tokens: int, output_tokens: int) -> dict[str, int]:
    """A LangChain ``UsageMetadata`` payload with a consistent total."""

    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
    }


def token_usage(input_tokens: int, output_tokens: int) -> TokenUsage:
    return TokenUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=input_tokens + output_tokens,
    )


def openai_token_usage(prompt_tokens: int, completion_tokens: int) -> dict[str, Any]:
    """The legacy ``llm_output["token_usage"]`` shape, with OpenAI's detail keys."""

    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "completion_tokens_details": {"reasoning_tokens": 0},
    }


def build_handler() -> tuple[MetricsRegistry, MetricsCallbackHandler]:
    registry = MetricsRegistry()
    return registry, MetricsCallbackHandler(registry)


def callbacks_config(handler: MetricsCallbackHandler) -> Any:
    return {"callbacks": [handler]}


def warning_messages(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == CALLBACKS_LOGGER_NAME and record.levelno == logging.WARNING
    ]


@pytest.fixture
def tiny_switch_interval() -> Iterator[None]:
    """Switch threads every microsecond so unlocked races actually happen."""

    previous_interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)

    yield

    sys.setswitchinterval(previous_interval)


class ToolCallingFakeChatModel(FakeMessagesListChatModel):
    """``FakeMessagesListChatModel`` that ``create_agent`` can bind tools to.

    The scripted responses already contain the tool calls, so binding is a
    no-op; everything else (callbacks, generation) is the real base class.
    """

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        return self


class LegacyUsageFakeChatModel(FakeMessagesListChatModel):
    """A real fake chat model whose result reports usage only in ``llm_output``."""

    def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any):
        result = super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

        return ChatResult(
            generations=result.generations,
            llm_output={"token_usage": openai_token_usage(prompt_tokens=11, completion_tokens=4)},
        )


class ThreadRecordingRegistry(MetricsRegistry):
    """A real registry that also remembers which thread recorded each LLM call."""

    def __init__(self) -> None:
        super().__init__()
        self.recording_thread_ids: list[int] = []

    def record_llm_call(self, usage: TokenUsage) -> None:
        self.recording_thread_ids.append(threading.get_ident())
        super().record_llm_call(usage)


class PartialUsageFakeChatModel(FakeMessagesListChatModel):
    """A real fake chat model whose "provider" assigns usage after building the message.

    ``langchain-openai`` assigns ``message.usage_metadata = ...`` the same way.
    Pydantic does not validate assignments here, so a partial report gets
    through to the callbacks.
    """

    def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any):
        result = super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

        message: Any = result.generations[0].message
        message.usage_metadata = {"input_tokens": 5}

        return result


class LlmStartRecordingHandler(MetricsCallbackHandler):
    """The real handler, also counting the ``on_llm_start`` events LangChain sends it."""

    def __init__(self, registry: MetricsRegistry) -> None:
        super().__init__(registry)
        self.llm_start_calls = 0

    def on_llm_start(self, serialized: Any, prompts: Any, **kwargs: Any) -> None:
        self.llm_start_calls += 1


# ----- Tools -----


@tool
def add_numbers(first: int, second: int) -> int:
    """Add two integers."""

    return first + second


@tool
def broken_lookup(query: str) -> str:
    """Always fails with an error the tool does not handle."""

    raise RuntimeError(f"database offline for {query}")


@tool
async def async_broken_lookup(query: str) -> str:
    """Asynchronously fails with an error the tool does not handle."""

    raise RuntimeError(f"database offline for {query}")


def _raise_handled_tool_error(query: str) -> str:
    """Always fails with a ToolException, which the tool itself handles."""

    raise ToolException(f"service unavailable for {query}")


handled_failure = StructuredTool.from_function(
    func=_raise_handled_tool_error,
    name="handled_failure",
    handle_tool_error=True,
)


# =============================================================================
# LLM calls through real fake chat models
# =============================================================================


def test_sync_chat_model_call_is_counted_with_its_usage() -> None:
    registry, handler = build_handler()
    model = GenericFakeChatModel(
        messages=iter([AIMessage(content="Run easy.", usage_metadata=usage_metadata(12, 3))])
    )

    model.invoke("How fast?", config=callbacks_config(handler))

    snapshot = registry.snapshot()

    assert snapshot.llm_calls == 1
    assert snapshot.token_usage == token_usage(12, 3)
    assert handler.usage == token_usage(12, 3)


def test_async_chat_model_call_is_counted_with_its_usage() -> None:
    registry, handler = build_handler()
    model = GenericFakeChatModel(
        messages=iter([AIMessage(content="Run easy.", usage_metadata=usage_metadata(9, 6))])
    )

    asyncio.run(model.ainvoke("How fast?", config=callbacks_config(handler)))

    assert registry.snapshot().llm_calls == 1
    assert registry.snapshot().token_usage == token_usage(9, 6)
    assert handler.usage == token_usage(9, 6)


def test_a_message_without_usage_counts_the_call_with_zero_tokens() -> None:
    registry, handler = build_handler()
    model = FakeMessagesListChatModel(responses=[AIMessage(content="No usage reported.")])

    model.invoke("Hello", config=callbacks_config(handler))

    assert registry.snapshot().llm_calls == 1
    assert registry.snapshot().token_usage == TokenUsage.zero()
    assert handler.usage == TokenUsage.zero()


def test_usage_is_per_handler_while_the_registry_total_is_shared() -> None:
    registry = MetricsRegistry()
    first_request_handler = MetricsCallbackHandler(registry)
    second_request_handler = MetricsCallbackHandler(registry)
    model = FakeMessagesListChatModel(
        responses=[
            AIMessage(content="one", usage_metadata=usage_metadata(10, 1)),
            AIMessage(content="two", usage_metadata=usage_metadata(20, 2)),
            AIMessage(content="three", usage_metadata=usage_metadata(30, 3)),
        ]
    )

    model.invoke("first", config=callbacks_config(first_request_handler))
    model.invoke("second", config=callbacks_config(first_request_handler))
    model.invoke("third", config=callbacks_config(second_request_handler))

    assert first_request_handler.usage == token_usage(30, 3)
    assert second_request_handler.usage == token_usage(30, 3)
    assert registry.snapshot().llm_calls == 3
    assert registry.snapshot().token_usage == token_usage(60, 6)


def test_a_chat_model_reporting_only_llm_output_uses_the_fallback() -> None:
    registry, handler = build_handler()
    model = LegacyUsageFakeChatModel(responses=[AIMessage(content="Legacy provider.")])

    model.invoke("Hello", config=callbacks_config(handler))

    assert registry.snapshot().llm_calls == 1
    assert handler.usage == token_usage(11, 4)


def test_a_partial_usage_assigned_by_the_provider_still_counts_the_call(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING)
    registry, handler = build_handler()
    model = PartialUsageFakeChatModel(responses=[AIMessage(content="Partial usage.")])

    model.invoke("Hello", config=callbacks_config(handler))

    assert registry.snapshot().llm_calls == 1
    assert handler.usage == TokenUsage.zero()
    assert len(warning_messages(caplog)) == 1


# =============================================================================
# Chat model start: no fallback to on_llm_start
# =============================================================================


def test_a_sync_chat_model_call_never_falls_back_to_on_llm_start() -> None:
    registry = MetricsRegistry()
    handler = LlmStartRecordingHandler(registry)
    model = GenericFakeChatModel(messages=iter([AIMessage(content="hi")]))

    model.invoke("Hello", config=callbacks_config(handler))

    assert handler.llm_start_calls == 0
    assert registry.snapshot().llm_calls == 1


def test_an_async_chat_model_call_never_falls_back_to_on_llm_start() -> None:
    registry = MetricsRegistry()
    handler = LlmStartRecordingHandler(registry)
    model = GenericFakeChatModel(messages=iter([AIMessage(content="hi")]))

    asyncio.run(model.ainvoke("Hello", config=callbacks_config(handler)))

    assert handler.llm_start_calls == 0
    assert registry.snapshot().llm_calls == 1


# =============================================================================
# LLM usage parsing rules (real LLMResult objects)
# =============================================================================


def chat_generation(usage: object) -> ChatGeneration:
    """A generation whose message carries ``usage`` exactly as given.

    The usage is assigned after the message is built, as providers do, so
    payloads that ``AIMessage``'s constructor would reject can be tested too.
    """

    message: Any = AIMessage(content="answer")
    message.usage_metadata = usage

    return ChatGeneration(message=message)


def send_llm_end(handler: MetricsCallbackHandler, result: LLMResult) -> None:
    handler.on_llm_end(result, run_id=uuid4())


def test_choices_sharing_one_usage_report_are_counted_once() -> None:
    # ChatOpenAI with n=2 attaches the whole response's usage to every choice.
    registry, handler = build_handler()
    shared_usage = usage_metadata(50, 10)

    send_llm_end(
        handler,
        LLMResult(generations=[[chat_generation(shared_usage), chat_generation(shared_usage)]]),
    )

    assert handler.usage == token_usage(50, 10)
    assert registry.snapshot().llm_calls == 1
    assert registry.snapshot().token_usage == token_usage(50, 10)


def test_usage_comes_from_the_first_generation_that_carries_it() -> None:
    _, handler = build_handler()

    send_llm_end(
        handler,
        LLMResult(generations=[[chat_generation(None), chat_generation(usage_metadata(7, 2))]]),
    )

    assert handler.usage == token_usage(7, 2)


def test_the_first_generation_wins_when_generations_report_different_usage() -> None:
    _, handler = build_handler()

    send_llm_end(
        handler,
        LLMResult(
            generations=[
                [chat_generation(usage_metadata(7, 2)), chat_generation(usage_metadata(50, 10))]
            ]
        ),
    )

    assert handler.usage == token_usage(7, 2)


def test_an_empty_message_usage_is_absent_so_the_next_generation_is_used(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING)
    _, handler = build_handler()

    send_llm_end(
        handler,
        LLMResult(generations=[[chat_generation({}), chat_generation(usage_metadata(4, 1))]]),
    )

    assert handler.usage == token_usage(4, 1)
    assert warning_messages(caplog) == []


def test_message_usage_wins_over_a_different_llm_output_and_is_never_summed_with_it() -> None:
    _, handler = build_handler()

    send_llm_end(
        handler,
        LLMResult(
            generations=[[chat_generation(usage_metadata(12, 3))]],
            llm_output={"token_usage": openai_token_usage(prompt_tokens=40, completion_tokens=8)},
        ),
    )

    assert handler.usage == token_usage(12, 3)


def test_llm_output_is_the_fallback_when_no_message_carries_usage() -> None:
    _, handler = build_handler()

    send_llm_end(
        handler,
        LLMResult(
            generations=[[chat_generation(None)]],
            llm_output={"token_usage": openai_token_usage(prompt_tokens=40, completion_tokens=8)},
        ),
    )

    assert handler.usage == token_usage(40, 8)


def test_a_legacy_text_generation_falls_back_to_llm_output() -> None:
    _, handler = build_handler()

    send_llm_end(
        handler,
        LLMResult(
            generations=[[Generation(text="completion")]],
            llm_output={"token_usage": openai_token_usage(prompt_tokens=5, completion_tokens=5)},
        ),
    )

    assert handler.usage == token_usage(5, 5)


@pytest.mark.parametrize(
    "llm_output",
    [None, {}, {"token_usage": None}, {"token_usage": {}}, {"model_name": "gpt"}],
    ids=["no-llm-output", "empty", "token-usage-none", "token-usage-empty", "no-token-usage"],
)
def test_no_usage_anywhere_counts_the_call_with_zero_tokens(
    llm_output: dict[str, Any] | None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING)
    registry, handler = build_handler()

    send_llm_end(handler, LLMResult(generations=[[chat_generation(None)]], llm_output=llm_output))

    assert registry.snapshot().llm_calls == 1
    assert handler.usage == TokenUsage.zero()
    assert warning_messages(caplog) == []


@pytest.mark.parametrize(
    "invalid_usage",
    [
        {"input_tokens": 1, "output_tokens": 2, "total_tokens": 7},
        {"input_tokens": -1, "output_tokens": 2, "total_tokens": 1},
        {"input_tokens": 5},
        {"input_tokens": "many", "output_tokens": 2, "total_tokens": 2},
        "not a mapping",
    ],
    ids=["total-mismatch", "negative", "missing-keys", "non-integer", "not-a-mapping"],
)
def test_invalid_message_usage_is_logged_and_counts_zero_tokens(
    invalid_usage: object,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING)
    registry, handler = build_handler()

    # A valid llm_output is present too: an invalid usage_metadata still
    # "reported usage", so the fallback must not be consulted.
    send_llm_end(
        handler,
        LLMResult(
            generations=[[chat_generation(invalid_usage)]],
            llm_output={"token_usage": openai_token_usage(prompt_tokens=3, completion_tokens=3)},
        ),
    )

    assert registry.snapshot().llm_calls == 1
    assert registry.snapshot().token_usage == TokenUsage.zero()
    assert handler.usage == TokenUsage.zero()

    messages = warning_messages(caplog)

    assert len(messages) == 1
    assert "usage_metadata" in messages[0]


@pytest.mark.parametrize(
    "invalid_token_usage",
    [
        {"prompt_tokens": 3, "completion_tokens": 2},
        {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 9},
        "not a mapping",
    ],
    ids=["missing-total", "total-mismatch", "not-a-mapping"],
)
def test_invalid_llm_output_usage_is_logged_and_counts_zero_tokens(
    invalid_token_usage: object,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING)
    registry, handler = build_handler()

    send_llm_end(
        handler,
        LLMResult(
            generations=[[chat_generation(None)]],
            llm_output={"token_usage": invalid_token_usage},
        ),
    )

    assert registry.snapshot().llm_calls == 1
    assert handler.usage == TokenUsage.zero()

    messages = warning_messages(caplog)

    assert len(messages) == 1
    assert "token_usage" in messages[0]


# =============================================================================
# Tools invoked directly
# =============================================================================


def test_a_successful_tool_counts_a_success() -> None:
    registry, handler = build_handler()

    add_numbers.invoke({"first": 2, "second": 3}, config=callbacks_config(handler))

    snapshot = registry.snapshot()

    assert snapshot.per_tool["add_numbers"].calls == 1
    assert snapshot.per_tool["add_numbers"].failures == 0


def test_an_unhandled_tool_error_counts_a_failure_and_still_propagates() -> None:
    registry, handler = build_handler()

    with pytest.raises(RuntimeError, match="database offline"):
        broken_lookup.invoke({"query": "vo2max"}, config=callbacks_config(handler))

    snapshot = registry.snapshot()

    assert snapshot.per_tool["broken_lookup"].calls == 1
    assert snapshot.per_tool["broken_lookup"].failures == 1


def test_an_unhandled_async_tool_error_counts_a_failure() -> None:
    registry, handler = build_handler()

    with pytest.raises(RuntimeError, match="database offline"):
        asyncio.run(async_broken_lookup.ainvoke({"query": "x"}, config=callbacks_config(handler)))

    assert registry.snapshot().per_tool["async_broken_lookup"].failures == 1


def test_invalid_tool_arguments_count_a_failure() -> None:
    registry, handler = build_handler()

    with pytest.raises(ValueError, match="validation error"):
        add_numbers.invoke({"first": "not a number"}, config=callbacks_config(handler))

    assert registry.snapshot().per_tool["add_numbers"].failures == 1


def test_a_handled_tool_error_with_a_tool_call_id_counts_a_failure() -> None:
    registry, handler = build_handler()

    output = handled_failure.invoke(
        tool_call(name="handled_failure", args={"query": "x"}, id="call_1"),
        config=callbacks_config(handler),
    )

    # The tool handled its own error: nothing was raised, and LangChain fired
    # on_tool_end (not on_tool_error) with an error ToolMessage.
    assert isinstance(output, ToolMessage)
    assert output.status == "error"

    snapshot = registry.snapshot()

    assert snapshot.per_tool["handled_failure"].calls == 1
    assert snapshot.per_tool["handled_failure"].failures == 1


def test_a_handled_tool_error_without_a_tool_call_id_is_invisible_to_callbacks() -> None:
    # Documented blind spot: without a tool_call_id LangChain returns the bare
    # error text, which no callback handler can tell apart from success.
    registry, handler = build_handler()

    output = handled_failure.invoke({"query": "x"}, config=callbacks_config(handler))

    assert output == "service unavailable for x"
    assert registry.snapshot().per_tool["handled_failure"].calls == 1
    assert registry.snapshot().per_tool["handled_failure"].failures == 0


# =============================================================================
# LangGraph ToolNode
# =============================================================================


def tool_node_input() -> dict[str, Any]:
    return {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[
                    tool_call(name="add_numbers", args={"first": 1, "second": 2}, id="call_1"),
                    tool_call(name="handled_failure", args={"query": "x"}, id="call_2"),
                    tool_call(name="broken_lookup", args={"query": "y"}, id="call_3"),
                    tool_call(name="add_numbers", args={"first": "oops"}, id="call_4"),
                    tool_call(name="does_not_exist", args={}, id="call_5"),
                ],
            )
        ]
    }


def assert_tool_node_counts(registry: MetricsRegistry, result: dict[str, Any]) -> None:
    statuses = {
        message.tool_call_id: message.status
        for message in result["messages"]
        if isinstance(message, ToolMessage)
    }

    # ToolNode turned every failure into an error ToolMessage for the model.
    assert statuses == {
        "call_1": "success",
        "call_2": "error",
        "call_3": "error",
        "call_4": "error",
        "call_5": "error",
    }

    snapshot = registry.snapshot()

    assert snapshot.per_tool["add_numbers"].calls == 2
    assert snapshot.per_tool["add_numbers"].failures == 1
    assert snapshot.per_tool["handled_failure"].failures == 1
    assert snapshot.per_tool["broken_lookup"].failures == 1

    # The unknown tool never started a run, so no callback saw it.
    assert "does_not_exist" not in snapshot.per_tool
    assert snapshot.tool_calls == 4
    assert snapshot.tool_failures == 3


def build_tool_graph() -> Any:
    """A compiled graph whose only node is a real ``ToolNode`` (it needs a graph runtime)."""

    tool_node = ToolNode([add_numbers, handled_failure, broken_lookup], handle_tool_errors=True)

    graph = StateGraph(MessagesState)
    graph.add_node("tools", tool_node)
    graph.add_edge(START, "tools")
    graph.add_edge("tools", END)

    return graph.compile()


def test_tool_node_counts_every_failure_kind_once() -> None:
    registry, handler = build_handler()

    result = build_tool_graph().invoke(tool_node_input(), config=callbacks_config(handler))

    assert_tool_node_counts(registry, result)


def test_async_tool_node_counts_every_failure_kind_once() -> None:
    registry, handler = build_handler()

    result = asyncio.run(
        build_tool_graph().ainvoke(tool_node_input(), config=callbacks_config(handler))
    )

    assert_tool_node_counts(registry, result)


# =============================================================================
# A full create_agent run
# =============================================================================


def build_agent() -> Any:
    model = ToolCallingFakeChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    tool_call(name="add_numbers", args={"first": 1, "second": 2}, id="call_1"),
                    tool_call(name="handled_failure", args={"query": "x"}, id="call_2"),
                ],
                usage_metadata=usage_metadata(10, 5),
            ),
            AIMessage(content="Done.", usage_metadata=usage_metadata(20, 3)),
        ]
    )

    return create_agent(model, tools=[add_numbers, handled_failure])


def assert_agent_counts(registry: MetricsRegistry, handler: MetricsCallbackHandler) -> None:
    snapshot = registry.snapshot()

    assert snapshot.llm_calls == 2
    assert snapshot.token_usage == token_usage(30, 8)
    assert handler.usage == token_usage(30, 8)
    assert snapshot.tool_calls == 2
    assert snapshot.tool_failures == 1
    assert snapshot.per_tool["handled_failure"].failures == 1


def test_a_create_agent_run_is_fully_counted() -> None:
    registry, handler = build_handler()

    build_agent().invoke(
        {"messages": [HumanMessage("Add 1 and 2.")]}, config=callbacks_config(handler)
    )

    assert_agent_counts(registry, handler)


def test_an_async_create_agent_run_is_fully_counted() -> None:
    registry, handler = build_handler()

    asyncio.run(
        build_agent().ainvoke(
            {"messages": [HumanMessage("Add 1 and 2.")]}, config=callbacks_config(handler)
        )
    )

    assert_agent_counts(registry, handler)


# =============================================================================
# Handler bookkeeping
# =============================================================================


def test_an_end_for_an_unknown_run_id_is_logged_and_not_counted(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING)
    registry, handler = build_handler()

    handler.on_tool_end("output", run_id=uuid4())
    handler.on_tool_error(RuntimeError("boom"), run_id=uuid4())

    assert registry.snapshot().tool_calls == 0
    assert len(warning_messages(caplog)) == 2


def test_a_run_is_counted_once_even_if_it_ends_twice(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.WARNING)
    registry, handler = build_handler()
    run_id = uuid4()

    handler.on_tool_start({"name": "search"}, "query", run_id=run_id)
    handler.on_tool_end("result", run_id=run_id)
    handler.on_tool_error(RuntimeError("late"), run_id=run_id)

    snapshot = registry.snapshot()

    assert snapshot.per_tool["search"].calls == 1
    assert snapshot.per_tool["search"].failures == 0
    assert len(warning_messages(caplog)) == 1


@pytest.mark.parametrize(
    "serialized",
    [{}, {"name": ""}, {"name": "   "}, {"name": None}],
    ids=["missing", "empty", "blank", "none"],
)
def test_a_missing_or_blank_tool_name_is_recorded_as_unknown(serialized: dict[str, Any]) -> None:
    registry, handler = build_handler()
    run_id = uuid4()

    handler.on_tool_start(serialized, "input", run_id=run_id)
    handler.on_tool_end("output", run_id=run_id)

    assert registry.snapshot().per_tool[UNKNOWN_TOOL_NAME].calls == 1


def test_an_error_tool_message_output_is_a_failure_and_any_other_output_a_success() -> None:
    registry, handler = build_handler()
    outputs = [
        ToolMessage(content="bad", tool_call_id="call_1", status="error"),
        ToolMessage(content="good", tool_call_id="call_2", status="success"),
        "plain text",
        {"structured": "output"},
    ]

    for output in outputs:
        run_id = uuid4()
        handler.on_tool_start({"name": "search"}, "query", run_id=run_id)
        handler.on_tool_end(output, run_id=run_id)

    assert registry.snapshot().per_tool["search"].calls == 4
    assert registry.snapshot().per_tool["search"].failures == 1


def test_async_runs_call_the_handler_inline_on_the_event_loop_thread() -> None:
    registry = ThreadRecordingRegistry()
    handler = MetricsCallbackHandler(registry)
    model = GenericFakeChatModel(
        messages=iter([AIMessage(content="hi", usage_metadata=usage_metadata(1, 1))])
    )

    async def invoke_and_report_loop_thread() -> int:
        await model.ainvoke("Hello", config=callbacks_config(handler))
        return threading.get_ident()

    event_loop_thread_id = asyncio.run(invoke_and_report_loop_thread())

    assert registry.recording_thread_ids == [event_loop_thread_id]


# =============================================================================
# Concurrency
# =============================================================================


THREAD_COUNT = 16
ITERATIONS_PER_THREAD = 200


@pytest.mark.usefixtures("tiny_switch_interval")
def test_concurrent_events_produce_exact_totals() -> None:
    registry, handler = build_handler()
    llm_result = LLMResult(generations=[[chat_generation(usage_metadata(3, 2))]])
    barrier = threading.Barrier(THREAD_COUNT)
    errors: list[BaseException] = []

    def send_events() -> None:
        barrier.wait()

        try:
            for iteration in range(ITERATIONS_PER_THREAD):
                run_id = uuid4()
                status = "error" if iteration % 2 == 0 else "success"

                handler.on_tool_start({"name": "search"}, "query", run_id=run_id)
                handler.on_tool_end(
                    ToolMessage(content="x", tool_call_id="call", status=status),
                    run_id=run_id,
                )
                handler.on_llm_end(llm_result, run_id=uuid4())

        except BaseException as error:
            errors.append(error)

    threads = [threading.Thread(target=send_events) for _ in range(THREAD_COUNT)]

    for thread in threads:
        thread.start()

    for thread in threads:
        thread.join()

    total_events = THREAD_COUNT * ITERATIONS_PER_THREAD
    snapshot = registry.snapshot()

    assert errors == []
    assert snapshot.per_tool["search"].calls == total_events
    assert snapshot.per_tool["search"].failures == total_events // 2
    assert snapshot.llm_calls == total_events
    assert snapshot.token_usage == token_usage(3 * total_events, 2 * total_events)
    assert handler.usage == token_usage(3 * total_events, 2 * total_events)


def test_a_sync_tool_node_running_parallel_calls_on_threads_is_counted_exactly() -> None:
    # A sync ToolNode runs the tool calls of one message on a thread pool, so
    # the handler really is called from several threads at once here.
    registry, handler = build_handler()
    call_count = 40
    tool_calls = [
        tool_call(name="add_numbers", args={"first": index, "second": 1}, id=f"add_{index}")
        if index % 2 == 0
        else tool_call(name="handled_failure", args={"query": str(index)}, id=f"fail_{index}")
        for index in range(call_count)
    ]

    build_tool_graph().invoke(
        {"messages": [AIMessage(content="", tool_calls=tool_calls)]},
        config=callbacks_config(handler),
    )

    snapshot = registry.snapshot()

    assert snapshot.tool_calls == call_count
    assert snapshot.tool_failures == call_count // 2
    assert snapshot.per_tool["handled_failure"].failures == call_count // 2
