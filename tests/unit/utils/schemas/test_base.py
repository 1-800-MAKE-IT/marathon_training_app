"""Unit tests for the shared base behaviour in ``marathon_coach.utils.schemas.base``.

Contract under test
-------------------
``StrictModel.discard_computed_fields``, the one generic "before" validator
that every subclass inherits:

* A key on mapping input that names one of the model's own computed fields is
  ignored, and the value is recomputed from the stored fields.
* Any ``Mapping`` is handled, not only ``dict`` (for example a read-only
  ``MappingProxyType``).
* Every other unknown key is still rejected by ``extra="forbid"``, including a
  key that is a computed field of a *different* model.
* Non-mapping input passes through unchanged: an existing model instance is
  kept as-is, and other non-mapping input still produces pydantic's normal
  type error rather than a crash inside the validator.
* Models without computed fields are unaffected.
* The caller's input mapping is never mutated.
* Dumps of models with computed fields, nested or not, validate back into
  equal instances (JSON and Python mode).

``OptionalText``:

* Empty and whitespace-only strings become ``None``; ``None`` stays ``None``.
* Other text is stripped of surrounding whitespace.
* A per-field ``Field(max_length=...)`` is measured after stripping, is
  enforced on both sides of the boundary, and never applies to ``None``.
* Non-string input is still rejected.

The validator is exercised only through public validation calls: calling it
directly is not typed by mypy (pydantic wraps it in a descriptor proxy). The
models below are synthetic, so these tests pin the base-class behaviour
independently of any real boundary schema.
"""

from types import MappingProxyType

import pytest
from pydantic import Field, ValidationError, computed_field

from marathon_coach.utils.schemas.base import OptionalText, StrictModel

# =============================================================================
# Synthetic models
# =============================================================================


class Rectangle(StrictModel):
    """A model with one computed field."""

    width: int
    height: int

    @computed_field  # type: ignore[prop-decorator]
    @property
    def area(self) -> int:
        return self.width * self.height


class Label(StrictModel):
    """A model without computed fields."""

    text: str


class Drawing(StrictModel):
    """A model that nests a model with a computed field."""

    title: str
    rectangle: Rectangle


class Comment(StrictModel):
    """A model with one bounded and one unbounded ``OptionalText`` field."""

    short_text: OptionalText = Field(default=None, max_length=5)
    long_text: OptionalText = None


# =============================================================================
# Computed-field keys on input
# =============================================================================


def test_incoming_computed_value_is_ignored_and_recomputed() -> None:
    rectangle = Rectangle.model_validate({"width": 2, "height": 3, "area": 999})

    assert rectangle.area == 6


def test_input_mapping_is_not_mutated() -> None:
    raw_input: dict[str, object] = {"width": 2, "height": 3, "area": 6}

    Rectangle.model_validate(raw_input)

    assert raw_input == {"width": 2, "height": 3, "area": 6}


def test_computed_key_in_a_read_only_mapping_is_ignored() -> None:
    read_only_input = MappingProxyType({"width": 2, "height": 3, "area": 999})

    assert Rectangle.model_validate(read_only_input) == Rectangle(width=2, height=3)


def test_other_unknown_keys_are_still_rejected() -> None:
    with pytest.raises(ValidationError, match="depth"):
        Rectangle.model_validate({"width": 2, "height": 3, "area": 6, "depth": 1})


# =============================================================================
# Pass-through cases
# =============================================================================


def test_model_instance_input_passes_through_unchanged() -> None:
    rectangle = Rectangle(width=2, height=3)

    assert Rectangle.model_validate(rectangle) is rectangle
    assert Drawing(title="Plan", rectangle=rectangle).rectangle is rectangle


@pytest.mark.parametrize("non_mapping_input", ["not a mapping", 42, [("width", 2)]])
def test_non_mapping_input_reaches_normal_type_validation(non_mapping_input: object) -> None:
    # "Before" model validators run inside the model schema, so this input does
    # reach ``discard_computed_fields``. It must hand the input on untouched:
    # pydantic then reports its usual type error instead of the validator
    # crashing with an AttributeError.
    with pytest.raises(ValidationError, match="valid dictionary"):
        Rectangle.model_validate(non_mapping_input)


def test_model_without_computed_fields_is_unaffected() -> None:
    raw_input: dict[str, object] = {"text": "hello"}

    assert Label.model_validate(raw_input) == Label(text="hello")
    assert Label.model_validate_json(Label(text="hello").model_dump_json()) == Label(text="hello")


def test_computed_field_of_another_model_is_rejected_as_unknown() -> None:
    with pytest.raises(ValidationError, match="extra"):
        Label.model_validate({"text": "hello", "area": 6})


# =============================================================================
# Round trips
# =============================================================================


def test_json_dump_with_computed_field_round_trips() -> None:
    rectangle = Rectangle(width=2, height=3)

    dumped = rectangle.model_dump_json()

    assert '"area":6' in dumped
    assert Rectangle.model_validate_json(dumped) == rectangle


def test_nested_dumps_round_trip_in_json_and_python_mode() -> None:
    drawing = Drawing(title="Plan", rectangle=Rectangle(width=4, height=5))

    assert Drawing.model_validate_json(drawing.model_dump_json()) == drawing
    assert Drawing.model_validate(drawing.model_dump()) == drawing


# =============================================================================
# OptionalText
# =============================================================================


@pytest.mark.parametrize("blank_text", ["", " ", "\n\t  ", None])
@pytest.mark.parametrize("field_name", ["short_text", "long_text"])
def test_optional_text_turns_blank_input_into_none(field_name: str, blank_text: str | None) -> None:
    comment = Comment.model_validate({field_name: blank_text})

    assert getattr(comment, field_name) is None


def test_optional_text_defaults_to_none() -> None:
    assert Comment() == Comment(short_text=None, long_text=None)


def test_optional_text_strips_surrounding_whitespace() -> None:
    assert Comment(long_text="  hello  ").long_text == "hello"


def test_optional_text_accepts_text_at_the_field_maximum_after_stripping() -> None:
    assert Comment(short_text="  abcde  ").short_text == "abcde"


def test_optional_text_rejects_text_over_the_field_maximum() -> None:
    with pytest.raises(ValidationError, match="at most 5 characters"):
        Comment(short_text="abcdef")


def test_optional_text_rejects_non_string_input() -> None:
    with pytest.raises(ValidationError):
        Comment.model_validate({"long_text": 42})


def test_optional_text_json_round_trip() -> None:
    comment = Comment(short_text="abc", long_text=None)

    assert Comment.model_validate_json(comment.model_dump_json()) == comment
