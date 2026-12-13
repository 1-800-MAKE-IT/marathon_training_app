"""Base model configuration and shared constrained types for boundary contracts.

Contract
--------
``StrictModel``
    The base class for every boundary model in ``marathon_coach.utils.schemas``
    and for typed configuration models elsewhere. It fixes four behaviours:

    * ``extra="forbid"``          unknown fields raise a validation error, so a
                                  typo in a payload or YAML file fails loudly.
    * ``frozen=True``             fields cannot be reassigned after construction
                                  (see "Immutability" below for what that does
                                  and does not cover).
    * ``str_strip_whitespace``    leading/trailing whitespace is removed from
                                  every string field before validation.
    * computed fields ignored     when a subclass declares ``@computed_field``
      on input                    properties, their names are removed from
                                  mapping input before validation.

    Immutability
        ``frozen=True`` only blocks attribute reassignment. To make instances
        deeply immutable, boundary models declare every sequence field as
        ``tuple[X, ...]`` rather than ``list[X]``: JSON still carries an array,
        but nobody can ``append`` to a validated instance and break its
        invariants. Mapping fields (``dict``) stay shallow: their contents can
        be mutated in place, so treat them as read-only by convention. Hashing
        is not guaranteed: ``hash()`` works only when every field value is
        hashable, which is false for models with ``dict`` fields.

    Computed fields on input
        Computed fields appear in every dump (``model_dump`` /
        ``model_dump_json``), so a model's own dump would otherwise be rejected
        by ``extra="forbid"``. Dumps must round-trip, because the frontend and
        evals parse the backend's JSON responses with these same models. An
        incoming computed value is never trusted: it is discarded and
        recomputed from the stored fields, so it can never disagree with them.
        Every other unknown key is still rejected. Any ``Mapping`` input is
        accepted (a plain ``dict`` is returned); non-mapping input (for example
        an existing model instance) and models without computed fields are
        passed through unchanged. Subclasses must not define a method named
        ``discard_computed_fields``, which would replace this validator.

    Strict mode is unsupported
        Because every subclass has a ``mode="before"`` model validator, pydantic
        validates JSON input in Python mode. ``model_validate_json(...,
        strict=True)`` therefore rejects ISO date/datetime strings *and* every
        JSON array destined for a ``tuple`` field. Always use the default lax
        mode, as FastAPI, the httpx client and the evals do. Python-mode
        ``model_dump()`` returns tuples for sequence fields; compare dumps with
        ``model_dump(mode="json")`` when list equality matters.

    Subclassing ``StrictModel`` shares configuration and this one input
    normalisation step only; no domain behaviour is inherited, which keeps the
    composition-over-inheritance rule intact.

``UserId``
    Lower-case username used as the identity key across the system: 1-32
    characters from ``a-z``, ``0-9``, ``_`` and ``-``. Frontend usernames must
    satisfy this so they can be used directly in URLs and storage keys.

``ThreadId``
    Conversation identifier chosen by the frontend (typically a UUID4 string):
    8-64 characters from letters, digits and ``-``.

``OptionalText``
    Optional free text (``str | None``) where "absent" has exactly one
    representation: ``None``. An empty or whitespace-only string becomes
    ``None``; other text is stripped as usual. A maximum length can be added
    per field with ``Field(default=None, max_length=...)``; it is measured
    after stripping and never applies to ``None``.

Neither identifier type performs I/O or normalisation beyond stripping
whitespace; callers that accept mixed-case usernames must lower-case them
before constructing models.
"""

from collections.abc import Mapping
from typing import Annotated, Any

from pydantic import BaseModel, BeforeValidator, ConfigDict, StringConstraints, model_validator

# =============================================================================
# Base configuration
# =============================================================================


class StrictModel(BaseModel):
    """Pydantic model that forbids reassignment and unknown fields, and strips strings."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        str_strip_whitespace=True,
    )

    @model_validator(mode="before")
    @classmethod
    def discard_computed_fields(cls, data: Any) -> Any:
        """Remove the subclass's computed field names from mapping input.

        Computed fields appear in every dump, so without this a model's own
        dump would fail ``extra="forbid"``. Incoming computed values are never
        trusted: they are dropped here and recomputed from the stored fields.
        """
        # ``cls`` is the concrete subclass being validated, so this one
        # validator serves every model, each with its own computed fields.
        computed_field_names = cls.model_computed_fields.keys()

        if not isinstance(data, Mapping) or not computed_field_names:
            return data

        # Always a new plain dict: the caller's mapping is never mutated, and
        # read-only mappings such as ``MappingProxyType`` work too.
        return {
            field_name: value
            for field_name, value in data.items()
            if field_name not in computed_field_names
        }


# =============================================================================
# Constrained identifiers
# =============================================================================

type UserId = Annotated[str, StringConstraints(pattern=r"^[a-z0-9_-]{1,32}$")]

type ThreadId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9-]{8,64}$")]


# =============================================================================
# Optional text
# =============================================================================


def _blank_text_to_none(value: object) -> object:
    """Turn an empty or whitespace-only string into ``None``; pass anything else on."""
    # This runs before ``str_strip_whitespace``, so it must strip by itself.
    if isinstance(value, str) and value.strip() == "":
        return None

    return value


# A plain ``Annotated`` alias, not a PEP 695 ``type`` statement: pydantic cannot
# apply per-field ``Field(max_length=...)`` constraints to a ``type`` alias.
OptionalText = Annotated[str | None, BeforeValidator(_blank_text_to_none)]
