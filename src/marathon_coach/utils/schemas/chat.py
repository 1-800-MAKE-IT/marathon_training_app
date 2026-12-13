"""Chat boundary contracts: requests, responses, citations, guardrail flags, transcripts.

These models travel over ``POST /v1/users/{user_id}/chat`` and
``GET /v1/users/{user_id}/threads/{thread_id}`` (see ``docs/architecture.md``
sections 4 and 5.2), and are read by the evals pipeline.

Contract
--------
``ChatRole``
    ``Literal["user", "assistant"]``: who wrote a turn.

``ChatTurn{role, content}``
    One message in a conversation. ``content`` must be non-empty after
    whitespace stripping. There is no upper length limit here because
    assistant answers are bounded by the output guardrail, not by this type.

``ChatRequest{thread_id, message}``
    What the frontend sends. ``thread_id`` is a ``ThreadId``; ``message`` is
    1..``MAX_MESSAGE_CHARACTERS`` (4000) characters, measured *after*
    whitespace stripping, so a whitespace-only message is rejected.

``Citation{document_id, title, url, chunk_id, quote}``
    A reference to a retrieved corpus chunk. The backend builds these from the
    knowledge base; the LLM never writes titles or URLs. Every text field must
    be non-empty, ``url`` must be an ``http``/``https`` URL, and ``quote`` is at
    most ``MAX_QUOTE_CHARACTERS`` (500) characters.

``GuardrailFlag``
    ``StrEnum`` of every guardrail outcome the backend can report:
    ``input_too_long``, ``empty_input``, ``prompt_injection_suspected``,
    ``pii_redacted``, ``uncited_claims_removed``, ``system_prompt_leak``,
    ``answer_truncated``, ``research_incomplete``. Members compare equal to
    their string values, so they serialise as plain strings in JSON.

``ChatStatus``
    ``Literal["answered", "refused"]``.

``ChatResponse{request_id, thread_id, status, answer, citations, safety_note,
guardrail_flags, usage, latency_ms, prompt_versions}``
    What the backend returns for one chat turn.

    * ``request_id`` and ``answer`` are non-empty. A refusal still carries an
      ``answer``: the refusal message shown to the runner.
    * ``safety_note`` is ``OptionalText``: ``None`` when absent, and an empty
      or whitespace-only note (common in LLM structured output) also becomes
      ``None``, so consumers only need ``is not None``.
    * ``usage`` is the ``TokenUsage`` of the whole turn.
    * ``latency_ms`` is a finite float ``>= 0``.
    * ``prompt_versions`` maps prompt names to their recorded versions.

    Invariants (each violation raises ``pydantic.ValidationError``):

    1. ``status == "refused"`` implies ``citations`` is empty: a refusal makes
       no evidence-based claims, so it cannot cite anything.
    2. ``guardrail_flags`` contains no duplicates: a flag records *that* a
       guardrail fired, not how often.
    3. ``citations`` have unique ``chunk_id`` values: the same chunk is never
       cited twice in one answer. Several chunks of one document are allowed.

``ThreadTranscript{thread_id, turns}``
    The visible history of one thread, oldest turn first. ``turns`` may be
    empty for a thread with no visible messages.

Conventions
-----------
* Every model inherits ``StrictModel`` (no reassignment, unknown fields
  rejected, strings stripped).
* Sequence fields (``citations``, ``guardrail_flags``, ``turns``) are tuples:
  JSON arrays on the wire, but a validated instance cannot be appended to, so
  the invariants above cannot be broken after construction.
* Collections are required fields, never defaulted: the producer must state
  "no citations" explicitly. Only optional scalars (``X | None``) default to
  ``None``.

What this module deliberately does not do
-----------------------------------------
* It does not decide *when* a guardrail fires or what a refusal says; that is
  the backend's ``guardrails`` package.
* It does not resolve citation ids against the knowledge base.
"""

from collections import Counter
from collections.abc import Iterable
from enum import StrEnum
from typing import Literal, Self

from pydantic import Field, HttpUrl, model_validator

from marathon_coach.utils.schemas.base import OptionalText, StrictModel, ThreadId
from marathon_coach.utils.schemas.usage import TokenUsage

# =============================================================================
# Limits and literal types
# =============================================================================

# Public so the frontend can mirror the limit in its input widget.
MAX_MESSAGE_CHARACTERS = 4000

MAX_QUOTE_CHARACTERS = 500

type ChatRole = Literal["user", "assistant"]

type ChatStatus = Literal["answered", "refused"]


# =============================================================================
# Helpers
# =============================================================================


def _duplicated_values(values: Iterable[str]) -> list[str]:
    """Return every value that occurs more than once, in first-seen order, as plain strings."""
    occurrence_counts = Counter(values)

    # ``str()`` turns ``StrEnum`` members into their bare values for readable errors.
    return [str(value) for value, count in occurrence_counts.items() if count > 1]


# =============================================================================
# Conversation turns and requests
# =============================================================================


class ChatTurn(StrictModel):
    """One message in a conversation, written by the runner or the coach."""

    role: ChatRole
    content: str = Field(min_length=1)


class ChatRequest(StrictModel):
    """A runner's message for one thread, as sent by the frontend."""

    thread_id: ThreadId
    message: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARACTERS)


# =============================================================================
# Citations and guardrail flags
# =============================================================================


class Citation(StrictModel):
    """A reference to one retrieved corpus chunk that supports the answer."""

    document_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    url: HttpUrl
    chunk_id: str = Field(min_length=1)
    quote: str = Field(min_length=1, max_length=MAX_QUOTE_CHARACTERS)


class GuardrailFlag(StrEnum):
    """Every guardrail outcome the backend can attach to a response."""

    INPUT_TOO_LONG = "input_too_long"
    EMPTY_INPUT = "empty_input"
    PROMPT_INJECTION_SUSPECTED = "prompt_injection_suspected"
    PII_REDACTED = "pii_redacted"
    UNCITED_CLAIMS_REMOVED = "uncited_claims_removed"
    SYSTEM_PROMPT_LEAK = "system_prompt_leak"
    ANSWER_TRUNCATED = "answer_truncated"
    RESEARCH_INCOMPLETE = "research_incomplete"


# =============================================================================
# Responses
# =============================================================================


class ChatResponse(StrictModel):
    """The backend's reply to one ``ChatRequest``, with provenance and telemetry."""

    request_id: str = Field(min_length=1)
    thread_id: ThreadId
    status: ChatStatus
    answer: str = Field(min_length=1)
    citations: tuple[Citation, ...]
    safety_note: OptionalText = None
    guardrail_flags: tuple[GuardrailFlag, ...]
    usage: TokenUsage

    # ``allow_inf_nan=False`` because JSON cannot represent inf/NaN, so such a
    # value would not survive the HTTP boundary.
    latency_ms: float = Field(ge=0, allow_inf_nan=False)

    prompt_versions: dict[str, str]

    # -------------------------------------------------------------------------
    # Invariants
    # -------------------------------------------------------------------------

    @model_validator(mode="after")
    def check_refusal_has_no_citations(self) -> Self:
        """A refusal makes no evidence-based claims, so it must not cite anything."""
        if self.status == "refused" and self.citations:
            raise ValueError("a refused response must not carry citations")

        return self

    @model_validator(mode="after")
    def check_guardrail_flags_are_unique(self) -> Self:
        """Each flag records that a guardrail fired; listing it twice is a producer bug."""
        duplicated_flags = _duplicated_values(self.guardrail_flags)

        if duplicated_flags:
            raise ValueError(f"guardrail_flags contains duplicates: {duplicated_flags}")

        return self

    @model_validator(mode="after")
    def check_citation_chunk_ids_are_unique(self) -> Self:
        """The same chunk must not be cited twice in one answer."""
        duplicated_chunk_ids = _duplicated_values(citation.chunk_id for citation in self.citations)

        if duplicated_chunk_ids:
            raise ValueError(f"citations repeat chunk ids: {duplicated_chunk_ids}")

        return self


# =============================================================================
# Transcripts
# =============================================================================


class ThreadTranscript(StrictModel):
    """The visible message history of one thread, oldest turn first."""

    thread_id: ThreadId
    turns: tuple[ChatTurn, ...]
