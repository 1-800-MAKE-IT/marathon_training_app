"""Token accounting shared by the backend, the metrics registry and the evals.

Contract
--------
``TokenUsage``
    An immutable count of the tokens consumed by one or more LLM calls.

    Fields
        ``input_tokens``    tokens sent to the model (prompt), ``>= 0``.
        ``output_tokens``   tokens produced by the model (completion), ``>= 0``.
        ``total_tokens``    ``>= 0`` and always exactly
                            ``input_tokens + output_tokens``.

    Invariant
        ``total_tokens == input_tokens + output_tokens``. A mismatch raises a
        ``pydantic.ValidationError`` at construction time, so a ``TokenUsage``
        that exists is always internally consistent. The total is stored rather
        than computed because LLM providers report it, and validating the
        reported value catches mis-parsed provider payloads early.

    Operations
        ``TokenUsage.zero()``       the neutral element: every count is zero.
        ``usage.combine(other)``    a *new* instance whose counts are the
                                    element-wise sums. Neither operand changes
                                    (instances are frozen). ``zero()`` combined
                                    with any usage returns an equal usage, so
                                    per-request totals can be accumulated with
                                    ``zero()`` as the starting value.

What this module deliberately does not do
-----------------------------------------
* It does not parse provider-specific payloads (for example LangChain's
  ``usage_metadata``); that belongs to the callback handler in
  ``utils/observability``.
* It does not track cost or model names.
"""

from typing import Self

from pydantic import Field, model_validator

from marathon_coach.utils.schemas.base import StrictModel

# =============================================================================
# Token usage
# =============================================================================


class TokenUsage(StrictModel):
    """Immutable token counts whose total always equals input plus output."""

    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)

    # -------------------------------------------------------------------------
    # Validation
    # -------------------------------------------------------------------------

    @model_validator(mode="after")
    def check_total_equals_sum(self) -> Self:
        """Reject usage whose total disagrees with its parts."""
        expected_total = self.input_tokens + self.output_tokens

        if self.total_tokens != expected_total:
            raise ValueError(
                f"total_tokens ({self.total_tokens}) must equal input_tokens + output_tokens "
                f"({self.input_tokens} + {self.output_tokens} = {expected_total})"
            )

        return self

    # -------------------------------------------------------------------------
    # Construction and arithmetic
    # -------------------------------------------------------------------------

    @classmethod
    def zero(cls) -> Self:
        """Return usage with every count set to zero (the neutral element of ``combine``)."""
        return cls(input_tokens=0, output_tokens=0, total_tokens=0)

    def combine(self, other: Self) -> Self:
        """Return a new usage holding the element-wise sum of ``self`` and ``other``."""
        return type(self)(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
        )
