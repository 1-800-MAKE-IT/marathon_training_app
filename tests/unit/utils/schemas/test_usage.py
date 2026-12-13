"""Unit tests for ``marathon_coach.utils.schemas.usage.TokenUsage``.

Contract under test
-------------------
* Counts are non-negative integers; zero is the inclusive lower boundary.
* ``total_tokens`` must equal ``input_tokens + output_tokens``; totals that are
  one too low or one too high are rejected.
* ``TokenUsage.zero()`` has every count at zero and is the neutral element of
  ``combine``.
* ``combine`` returns a new instance with element-wise sums and leaves both
  operands unchanged.
* Instances are immutable, unknown fields are rejected, and a JSON dump
  validates back into an equal instance.

These tests use only the public API; they do not depend on pydantic internals
beyond ``ValidationError``.
"""

import pytest
from pydantic import ValidationError

from marathon_coach.utils.schemas.usage import TokenUsage

# =============================================================================
# Helpers
# =============================================================================


def valid_usage_fields() -> dict[str, object]:
    """A field mapping that passes every validator; tests override single keys."""
    return {"input_tokens": 120, "output_tokens": 30, "total_tokens": 150}


# =============================================================================
# Construction and invariants
# =============================================================================


def test_valid_usage_keeps_its_counts() -> None:
    usage = TokenUsage(input_tokens=120, output_tokens=30, total_tokens=150)

    assert usage.input_tokens == 120
    assert usage.output_tokens == 30
    assert usage.total_tokens == 150


@pytest.mark.parametrize("wrong_total", [149, 151])
def test_total_must_equal_input_plus_output(wrong_total: int) -> None:
    with pytest.raises(ValidationError, match="total_tokens"):
        TokenUsage.model_validate(valid_usage_fields() | {"total_tokens": wrong_total})


@pytest.mark.parametrize("field_name", ["input_tokens", "output_tokens", "total_tokens"])
def test_negative_counts_are_rejected(field_name: str) -> None:
    with pytest.raises(ValidationError):
        TokenUsage.model_validate(valid_usage_fields() | {field_name: -1})


def test_zero_counts_are_accepted() -> None:
    usage = TokenUsage(input_tokens=0, output_tokens=0, total_tokens=0)

    assert usage.total_tokens == 0


def test_unknown_fields_are_rejected() -> None:
    with pytest.raises(ValidationError, match="extra"):
        TokenUsage.model_validate(valid_usage_fields() | {"cached_tokens": 5})


def test_usage_is_immutable() -> None:
    usage = TokenUsage.zero()

    with pytest.raises(ValidationError):
        usage.input_tokens = 5  # type: ignore[misc]


# =============================================================================
# zero() and combine()
# =============================================================================


def test_zero_has_every_count_at_zero() -> None:
    assert TokenUsage.zero() == TokenUsage(input_tokens=0, output_tokens=0, total_tokens=0)


def test_combine_sums_each_count_into_a_new_instance() -> None:
    first = TokenUsage(input_tokens=100, output_tokens=20, total_tokens=120)
    second = TokenUsage(input_tokens=7, output_tokens=3, total_tokens=10)

    combined = first.combine(second)

    assert combined == TokenUsage(input_tokens=107, output_tokens=23, total_tokens=130)
    assert combined is not first
    assert combined is not second

    # Operands are unchanged (they are frozen, but check the values explicitly).
    assert first == TokenUsage(input_tokens=100, output_tokens=20, total_tokens=120)
    assert second == TokenUsage(input_tokens=7, output_tokens=3, total_tokens=10)


def test_zero_is_the_neutral_element_of_combine() -> None:
    usage = TokenUsage(input_tokens=5, output_tokens=6, total_tokens=11)

    assert usage.combine(TokenUsage.zero()) == usage
    assert TokenUsage.zero().combine(usage) == usage


# =============================================================================
# Serialisation
# =============================================================================


def test_json_round_trip_preserves_usage() -> None:
    usage = TokenUsage(input_tokens=120, output_tokens=30, total_tokens=150)

    restored = TokenUsage.model_validate_json(usage.model_dump_json())

    assert restored == usage
