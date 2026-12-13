"""Unit tests for ``marathon_coach.utils.schemas.chat``.

Contract under test
-------------------
* ``ChatTurn``: only the roles ``user`` / ``assistant``; content must be
  non-empty after whitespace stripping.
* ``ChatRequest``: ``thread_id`` follows ``ThreadId`` (8..64 characters from
  letters, digits and ``-``); ``message`` is 1..4000 characters measured after
  stripping.
* ``Citation``: non-empty identifiers and title, an http(s) URL, and a
  non-empty quote of at most 500 characters.
* ``GuardrailFlag``: exactly the eight values listed in
  ``docs/architecture.md``, each equal to its string value.
* ``ChatResponse``: field constraints plus the three invariants (refused means
  no citations; no duplicate guardrail flags; unique citation chunk ids).
  ``safety_note`` is ``OptionalText``: blank input becomes ``None``.
* ``ThreadTranscript``: holds ordered turns; an empty transcript is valid.
* Sequence fields are tuples (deeply immutable) that still travel as JSON
  arrays.
* Every model forbids reassignment, rejects unknown fields, and survives a
  JSON round trip unchanged.
* The public limits are pinned to the literals documented in
  ``docs/architecture.md`` (4000 and 500), so changing a constant cannot
  silently change the contract.

Valid baseline objects come from the ``valid_*_fields`` helpers below; each
negative test overrides exactly one key so that it fails for one reason only.
"""

import pytest
from pydantic import HttpUrl, ValidationError

from marathon_coach.utils.schemas.chat import (
    MAX_MESSAGE_CHARACTERS,
    MAX_QUOTE_CHARACTERS,
    ChatRequest,
    ChatResponse,
    ChatTurn,
    Citation,
    GuardrailFlag,
    ThreadTranscript,
)
from marathon_coach.utils.schemas.usage import TokenUsage

# =============================================================================
# Helpers
# =============================================================================

VALID_THREAD_ID = "3f2b8c1e-4d5a-4b6c-9e7f-0a1b2c3d4e5f"


def valid_citation_fields(chunk_id: str = "doc-1:chunk-0") -> dict[str, object]:
    """A citation mapping that passes every validator."""
    return {
        "document_id": "doc-1",
        "title": "Tapering and marathon performance",
        "url": "https://arxiv.org/abs/2101.00001",
        "chunk_id": chunk_id,
        "quote": "A two-week taper improved race times.",
    }


def valid_response_fields() -> dict[str, object]:
    """An answered response mapping that passes every validator."""
    return {
        "request_id": "request-123",
        "thread_id": VALID_THREAD_ID,
        "status": "answered",
        "answer": "Taper for about two weeks before the race.",
        "citations": [valid_citation_fields()],
        "safety_note": None,
        "guardrail_flags": ["pii_redacted"],
        "usage": {"input_tokens": 100, "output_tokens": 50, "total_tokens": 150},
        "latency_ms": 1234.5,
        "prompt_versions": {"coach_system": "3"},
    }


def build_citation(chunk_id: str = "doc-1:chunk-0") -> Citation:
    return Citation(
        document_id="doc-1",
        title="Tapering and marathon performance",
        url=HttpUrl("https://arxiv.org/abs/2101.00001"),
        chunk_id=chunk_id,
        quote="A two-week taper improved race times.",
    )


# =============================================================================
# ChatTurn
# =============================================================================


@pytest.mark.parametrize("role", ["user", "assistant"])
def test_chat_turn_accepts_both_roles(role: str) -> None:
    turn = ChatTurn.model_validate({"role": role, "content": "Hello"})

    assert turn.role == role


def test_chat_turn_rejects_unknown_role() -> None:
    with pytest.raises(ValidationError):
        ChatTurn.model_validate({"role": "system", "content": "Hello"})


@pytest.mark.parametrize("content", ["", "   \n\t"])
def test_chat_turn_rejects_empty_content(content: str) -> None:
    with pytest.raises(ValidationError):
        ChatTurn(role="user", content=content)


def test_chat_turn_strips_surrounding_whitespace() -> None:
    assert ChatTurn(role="user", content="  Hello  ").content == "Hello"


# =============================================================================
# ChatRequest
# =============================================================================


def test_documented_limits_are_pinned() -> None:
    assert MAX_MESSAGE_CHARACTERS == 4000
    assert MAX_QUOTE_CHARACTERS == 500


@pytest.mark.parametrize("length", [1, MAX_MESSAGE_CHARACTERS])
def test_chat_request_accepts_message_length_boundaries(length: int) -> None:
    request = ChatRequest(thread_id=VALID_THREAD_ID, message="a" * length)

    assert len(request.message) == length


@pytest.mark.parametrize("message", ["", "    ", "a" * (MAX_MESSAGE_CHARACTERS + 1)])
def test_chat_request_rejects_messages_outside_length_bounds(message: str) -> None:
    with pytest.raises(ValidationError):
        ChatRequest(thread_id=VALID_THREAD_ID, message=message)


def test_chat_request_measures_length_after_stripping() -> None:
    padded_message = "  " + "a" * MAX_MESSAGE_CHARACTERS + "  "

    request = ChatRequest(thread_id=VALID_THREAD_ID, message=padded_message)

    assert len(request.message) == MAX_MESSAGE_CHARACTERS


@pytest.mark.parametrize("thread_id", ["a" * 8, "A" * 64, VALID_THREAD_ID])
def test_chat_request_accepts_valid_thread_ids(thread_id: str) -> None:
    assert ChatRequest(thread_id=thread_id, message="Hi").thread_id == thread_id


@pytest.mark.parametrize("thread_id", ["a" * 7, "a" * 65, "thread_with_underscore", "thread id!"])
def test_chat_request_rejects_invalid_thread_ids(thread_id: str) -> None:
    with pytest.raises(ValidationError):
        ChatRequest(thread_id=thread_id, message="Hi")


def test_chat_request_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError, match="extra"):
        ChatRequest.model_validate({"thread_id": VALID_THREAD_ID, "message": "Hi", "user": "x"})


def test_chat_request_is_immutable() -> None:
    request = ChatRequest(thread_id=VALID_THREAD_ID, message="Hi")

    with pytest.raises(ValidationError):
        request.message = "Changed"  # type: ignore[misc]


# =============================================================================
# Citation
# =============================================================================


def test_citation_accepts_valid_fields() -> None:
    citation = Citation.model_validate(valid_citation_fields())

    assert citation == build_citation()
    assert str(citation.url) == "https://arxiv.org/abs/2101.00001"


def test_citation_accepts_quote_at_maximum_length() -> None:
    fields = valid_citation_fields() | {"quote": "q" * MAX_QUOTE_CHARACTERS}

    assert len(Citation.model_validate(fields).quote) == MAX_QUOTE_CHARACTERS


def test_citation_rejects_quote_over_maximum_length() -> None:
    fields = valid_citation_fields() | {"quote": "q" * (MAX_QUOTE_CHARACTERS + 1)}

    with pytest.raises(ValidationError):
        Citation.model_validate(fields)


@pytest.mark.parametrize("field_name", ["document_id", "title", "chunk_id", "quote"])
def test_citation_rejects_empty_text_fields(field_name: str) -> None:
    with pytest.raises(ValidationError):
        Citation.model_validate(valid_citation_fields() | {field_name: "  "})


@pytest.mark.parametrize("url", ["not a url", "ftp://arxiv.org/abs/1", ""])
def test_citation_rejects_non_http_urls(url: str) -> None:
    with pytest.raises(ValidationError):
        Citation.model_validate(valid_citation_fields() | {"url": url})


def test_citation_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError, match="extra"):
        Citation.model_validate(valid_citation_fields() | {"score": 0.9})


# =============================================================================
# GuardrailFlag
# =============================================================================


def test_guardrail_flag_has_exactly_the_documented_values() -> None:
    documented_values = {
        "input_too_long",
        "empty_input",
        "prompt_injection_suspected",
        "pii_redacted",
        "uncited_claims_removed",
        "system_prompt_leak",
        "answer_truncated",
        "research_incomplete",
    }

    assert {flag.value for flag in GuardrailFlag} == documented_values


def test_guardrail_flag_members_behave_as_their_string_values() -> None:
    assert isinstance(GuardrailFlag.PII_REDACTED, str)
    assert str(GuardrailFlag.PII_REDACTED) == "pii_redacted"
    assert GuardrailFlag("system_prompt_leak") is GuardrailFlag.SYSTEM_PROMPT_LEAK


# =============================================================================
# ChatResponse: happy paths
# =============================================================================


def test_chat_response_accepts_an_answered_response() -> None:
    response = ChatResponse(
        request_id="request-123",
        thread_id=VALID_THREAD_ID,
        status="answered",
        answer="Taper for about two weeks before the race.",
        citations=(build_citation("doc-1:chunk-0"), build_citation("doc-1:chunk-1")),
        safety_note="Consult a doctor if pain persists.",
        guardrail_flags=(GuardrailFlag.PII_REDACTED, GuardrailFlag.ANSWER_TRUNCATED),
        usage=TokenUsage(input_tokens=100, output_tokens=50, total_tokens=150),
        latency_ms=1234.5,
        prompt_versions={"coach_system": "3"},
    )

    # Several chunks of the same document are allowed.
    assert [citation.chunk_id for citation in response.citations] == [
        "doc-1:chunk-0",
        "doc-1:chunk-1",
    ]
    assert response.guardrail_flags == (
        GuardrailFlag.PII_REDACTED,
        GuardrailFlag.ANSWER_TRUNCATED,
    )


def test_chat_response_accepts_a_refusal_without_citations() -> None:
    fields = valid_response_fields() | {
        "status": "refused",
        "answer": "I can only help with running questions.",
        "citations": [],
        "guardrail_flags": ["prompt_injection_suspected"],
    }

    response = ChatResponse.model_validate(fields)

    assert response.status == "refused"
    assert response.citations == ()


def test_chat_response_safety_note_defaults_to_none() -> None:
    fields = valid_response_fields()
    del fields["safety_note"]

    assert ChatResponse.model_validate(fields).safety_note is None


@pytest.mark.parametrize("blank_note", ["", "   ", "\n"])
def test_chat_response_blank_safety_note_becomes_none(blank_note: str) -> None:
    fields = valid_response_fields() | {"safety_note": blank_note}

    assert ChatResponse.model_validate(fields).safety_note is None


def test_chat_response_accepts_zero_latency() -> None:
    fields = valid_response_fields() | {"latency_ms": 0.0}

    assert ChatResponse.model_validate(fields).latency_ms == 0.0


# =============================================================================
# ChatResponse: invariants and constraints
# =============================================================================


def test_chat_response_rejects_refusal_with_citations() -> None:
    fields = valid_response_fields() | {"status": "refused"}

    with pytest.raises(ValidationError, match="refused"):
        ChatResponse.model_validate(fields)


def test_chat_response_rejects_duplicate_guardrail_flags() -> None:
    fields = valid_response_fields() | {"guardrail_flags": ["pii_redacted", "pii_redacted"]}

    with pytest.raises(ValidationError, match="guardrail_flags contains duplicates"):
        ChatResponse.model_validate(fields)


def test_chat_response_rejects_duplicate_citation_chunk_ids() -> None:
    duplicated_citations = [valid_citation_fields("chunk-7"), valid_citation_fields("chunk-7")]
    fields = valid_response_fields() | {"citations": duplicated_citations}

    with pytest.raises(ValidationError, match="chunk-7"):
        ChatResponse.model_validate(fields)


def test_chat_response_rejects_unknown_guardrail_flag() -> None:
    fields = valid_response_fields() | {"guardrail_flags": ["made_up_flag"]}

    with pytest.raises(ValidationError):
        ChatResponse.model_validate(fields)


@pytest.mark.parametrize("status", ["error", "ANSWERED", ""])
def test_chat_response_rejects_unknown_status(status: str) -> None:
    with pytest.raises(ValidationError):
        ChatResponse.model_validate(valid_response_fields() | {"status": status})


@pytest.mark.parametrize("latency_ms", [-0.001, float("inf"), float("nan")])
def test_chat_response_rejects_negative_or_non_finite_latency(latency_ms: float) -> None:
    with pytest.raises(ValidationError):
        ChatResponse.model_validate(valid_response_fields() | {"latency_ms": latency_ms})


@pytest.mark.parametrize("field_name", ["request_id", "answer"])
def test_chat_response_rejects_empty_required_text(field_name: str) -> None:
    with pytest.raises(ValidationError):
        ChatResponse.model_validate(valid_response_fields() | {field_name: ""})


@pytest.mark.parametrize("field_name", ["citations", "guardrail_flags", "prompt_versions"])
def test_chat_response_requires_collections_explicitly(field_name: str) -> None:
    fields = valid_response_fields()
    del fields[field_name]

    with pytest.raises(ValidationError, match="missing"):
        ChatResponse.model_validate(fields)


def test_chat_response_rejects_inconsistent_usage() -> None:
    inconsistent_usage = {"input_tokens": 1, "output_tokens": 1, "total_tokens": 5}

    with pytest.raises(ValidationError, match="total_tokens"):
        ChatResponse.model_validate(valid_response_fields() | {"usage": inconsistent_usage})


def test_chat_response_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError, match="extra"):
        ChatResponse.model_validate(valid_response_fields() | {"debug": True})


def test_chat_response_is_immutable() -> None:
    response = ChatResponse.model_validate(valid_response_fields())

    with pytest.raises(ValidationError):
        response.answer = "Changed"  # type: ignore[misc]


def test_chat_response_sequences_are_tuples_so_invariants_cannot_be_broken() -> None:
    # A list field could be appended to after validation, re-introducing a
    # duplicate chunk id or flag; a tuple has no mutating methods at all.
    response = ChatResponse.model_validate(valid_response_fields())

    assert isinstance(response.citations, tuple)
    assert isinstance(response.guardrail_flags, tuple)


def test_chat_response_sequences_serialise_as_json_arrays() -> None:
    response = ChatResponse.model_validate(valid_response_fields())

    assert '"guardrail_flags":["pii_redacted"]' in response.model_dump_json()


def test_chat_response_json_round_trip_preserves_every_field() -> None:
    response = ChatResponse.model_validate(
        valid_response_fields() | {"safety_note": "Stop if you feel chest pain."}
    )

    restored = ChatResponse.model_validate_json(response.model_dump_json())

    assert restored == response
    assert restored.guardrail_flags == (GuardrailFlag.PII_REDACTED,)


# =============================================================================
# ThreadTranscript
# =============================================================================


def test_thread_transcript_keeps_turn_order() -> None:
    transcript = ThreadTranscript(
        thread_id=VALID_THREAD_ID,
        turns=(
            ChatTurn(role="user", content="How long should I taper?"),
            ChatTurn(role="assistant", content="About two weeks."),
        ),
    )

    assert [turn.role for turn in transcript.turns] == ["user", "assistant"]


def test_thread_transcript_accepts_no_turns() -> None:
    assert ThreadTranscript(thread_id=VALID_THREAD_ID, turns=()).turns == ()


def test_thread_transcript_parses_a_json_array_into_a_tuple() -> None:
    payload = (
        '{"thread_id": "' + VALID_THREAD_ID + '", "turns": [{"role": "user", "content": "Hi"}]}'
    )

    transcript = ThreadTranscript.model_validate_json(payload)

    assert transcript.turns == (ChatTurn(role="user", content="Hi"),)


def test_thread_transcript_rejects_invalid_thread_id() -> None:
    with pytest.raises(ValidationError):
        ThreadTranscript(thread_id="short", turns=())


def test_thread_transcript_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError, match="extra"):
        ThreadTranscript.model_validate({"thread_id": VALID_THREAD_ID, "turns": [], "title": "x"})


def test_thread_transcript_json_round_trip() -> None:
    transcript = ThreadTranscript(
        thread_id=VALID_THREAD_ID,
        turns=(ChatTurn(role="user", content="Hi"), ChatTurn(role="assistant", content="Hello")),
    )

    restored = ThreadTranscript.model_validate_json(transcript.model_dump_json())

    assert restored == transcript
