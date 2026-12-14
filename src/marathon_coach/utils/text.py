"""Clean untrusted text: invisible characters, whitespace, truncation.

Two security-relevant paths run text through this module:

* text extracted from research PDFs, where whitespace and paragraph structure
  feed chunking, so paragraphs must survive cleaning;
* user input screened for prompt injection, where characters that render as
  nothing (zero-width characters, bidirectional controls, Unicode TAG
  characters, fillers) can hide instructions from a human reviewer, or split
  a keyword so a regex screen misses it, while the language model still
  reads them.

Every function is pure, total over ``str`` (apart from the documented
``ValueError`` of ``truncate``), and idempotent: applying one twice gives the
same result as applying it once.

Contract
--------
``clean_text(text) -> str``
    THE function callers use to clean untrusted text: exactly
    ``normalise_whitespace(strip_invisible_characters(text))``. This order is
    the only correct one. Stripping first lets whitespace normalisation see
    the final text. The reverse order breaks the whitespace guarantees,
    because removing an invisible character can leave two spaces or three
    newlines behind: ``"a " + ZWSP + " b"`` would end as ``"a  b"``, and
    ``"a\\n" + ZWSP + "\\n\\nb"`` as ``"a\\n\\n\\nb"``. NFKC (inside the strip)
    can also turn NBSP into a space that still needs folding. The result
    holds no removed character, is NFKC normalised, and meets every
    ``normalise_whitespace`` guarantee.

``strip_invisible_characters(text) -> str``
    Removes every character that renders as nothing (or only as a
    placeholder box) yet is still read by a language model, then applies
    Unicode NFKC normalisation. The removed set is the union of:

    * Unicode's ``Default_Ignorable_Code_Point`` property: the standard's own
      list of code points that render as nothing when unsupported (17 ranges,
      4,174 code points in Unicode 15.1). It covers:

      - zero-width characters and joiners (U+200B-U+200D, U+2060);
      - bidirectional marks, embeddings, overrides and isolates (U+200E,
        U+200F, U+202A-U+202E, U+2066-U+2069; the "Trojan Source" vector);
      - the byte-order mark (U+FEFF) and the soft hyphen (U+00AD);
      - the combining grapheme joiner (U+034F), the Hangul fillers (U+115F,
        U+1160, U+3164, U+FFA0), the Khmer inherent vowels (U+17B4, U+17B5)
        and the Mongolian free variation selectors (U+180B-U+180F);
      - the variation selectors (U+FE00-U+FE0F);
      - the whole block U+E0000-U+E0FFF. That block holds the TAG characters
        (U+E0001, U+E0020-U+E007F), which mirror ASCII (U+E0041 is a hidden
        "A") and are the "ASCII smuggling" channel. It also holds VS17-VS256
        and reserved code points.

      The stdlib does not expose this property, so the module pins the
      ranges from ``DerivedCoreProperties.txt`` for Unicode 15.1, the
      version of Python 3.13's ``unicodedata``. A unit test fails if that
      version changes, so the table gets re-checked;
    * every format character (category ``Cf``), including the few outside
      that list, such as the Arabic number signs U+0600-U+0605 and the
      interlinear annotation characters U+FFF9-U+FFFB;
    * every surrogate code point (category ``Cs``, U+D800-U+DFFF). Valid text
      never holds one, but a Python ``str`` can (JSON escapes, Windows UTF-16
      APIs), and it would make any later UTF-8 encoding raise;
    * control characters (category ``Cc``: C0, DEL and C1) EXCEPT the ten
      whitespace controls ``\\t \\n \\v \\f \\r \\x1c \\x1d \\x1e \\x1f
      \\x85`` (exactly those for which ``str.isspace`` is true). They
      separate words and lines, so deleting them could glue two words into
      one; ``normalise_whitespace`` folds them into spaces and line breaks.

    Every one of these matters. A single invisible character inside a
    keyword (``"ig" + U+034F + "nore"``) defeats a regex screen while the
    model still reads the word. Any two invisible characters can encode
    arbitrary hidden bits.

    NFKC then folds compatibility forms into their plain equivalents:

    - fullwidth letters (U+FF41-U+FF5A) become ASCII, so a fullwidth
      "ignore" reads ``ignore``;
    - ligatures such as U+FB01 become ``fi``;
    - NBSP and the other compatibility spaces become an ASCII space;
    - decomposed accents are composed.

    This defeats screens that match ASCII keywords while the model reads
    the lookalikes.

    Order inside the function: characters are removed first and NFKC runs
    last. NFKC of a kept character never yields a removed one (a unit test
    checks every code point), so the result holds no removed character, is
    NFKC normalised, and a second application changes nothing. The reverse
    order is not idempotent: NFKC leaves ``e`` + ZWJ + U+0301 alone, and
    once the ZWJ is removed a second NFKC pass would compose ``é``.

    Performance: on first use the removed set is compiled, once per process,
    into one regular-expression character class (about 0.1 s). After that,
    removal runs in C at about 75 million characters/s. NFKC runs per line
    (see ``_normalise_nfkc_line_by_line``), at 30 to 55 million characters/s
    on PDF-like text, measured on a 2026 desktop. A single huge line holding
    compatibility characters falls back to CPython's slow whole-string path
    (a few million characters/s). Callers bound raw input length anyway.

``normalise_whitespace(text) -> str``
    Tidies whitespace while preserving paragraph structure:

    1. Line boundaries become ``\\n``. A line boundary is anything
       ``str.splitlines`` splits on: ``\\r\\n``, ``\\r``, ``\\n``, and also
       ``\\v``, ``\\f`` (a PDF page break), ``\\x1c``-``\\x1e``, ``\\x85``
       (NEL), U+2028 LINE SEPARATOR and U+2029 PARAGRAPH SEPARATOR, so a
       page or paragraph break never glues two lines into one.
    2. Within a line, every run of other whitespace (spaces, tabs, NBSP
       U+00A0, the U+2000-U+200A spaces, U+202F, U+205F, U+3000 and every
       other character ``str.isspace`` accepts) becomes one ASCII space.
    3. Trailing spaces are removed from every line, so a line holding only
       whitespace becomes an empty line. Leading whitespace of a line is
       collapsed (step 2) but kept.
    4. Three or more consecutive ``\\n`` become exactly two: at most one
       blank line separates paragraphs.
    5. Leading and trailing whitespace of the whole text is stripped.

    Zero-width characters are not whitespace (``str.isspace`` is false for
    them) and are left alone; ``strip_invisible_characters`` removes them.

``truncate(text, max_chars, suffix="…") -> str``
    * Text of at most ``max_chars`` characters is returned unchanged
      (including any whitespace it holds).
    * Longer text is cut to its first ``max_chars - len(suffix)``
      characters, trailing whitespace of that part is stripped, and
      ``suffix`` is appended. The result is therefore never longer than
      ``max_chars``, suffix included, and may be shorter when whitespace was
      stripped.
    * Raises ``ValueError`` if ``max_chars < 1`` or ``max_chars < len(suffix)``
      (validated on every call, even when the text would fit).
    * Lengths count Python ``str`` code points, not grapheme clusters, so a
      cut may split a combining sequence or an emoji ZWJ sequence.

What this module deliberately does not do
-----------------------------------------
* It does not detect prompt injection or decide whether text is safe; it
  only removes hiding places so that later screening sees what the model
  sees.
* It does not bound input size. Callers cap the raw length first; the
  strip itself is linear.
* It keeps characters that are visible, even if confusable (Cyrillic U+0430
  versus Latin ``a``), private-use characters, and unassigned code points
  outside the default-ignorable ranges.
* Accepted costs of removing every default-ignorable character:
  - ZWJ emoji sequences fall apart into their component emoji (the family
    emoji man ZWJ woman ZWJ girl becomes three separate emoji);
  - TAG-based subdivision flags (England, Scotland, Wales) become a plain
    black flag;
  - emoji lose their presentation selector (red heart U+2764 U+FE0F becomes
    plain U+2764);
  - CJK ideographic variants fall back to the base ideograph;
  - ZWNJ-dependent shaping in Persian and Indic scripts is lost.

  None of these changes the meaning of the text.
"""

import functools
import re
import sys
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass

# =============================================================================
# Full cleaning (the function callers use)
# =============================================================================


def clean_text(text: str) -> str:
    """Strip invisible characters, then normalise whitespace (the only correct order)."""

    return normalise_whitespace(strip_invisible_characters(text))


# =============================================================================
# Invisible characters
# =============================================================================


@dataclass(frozen=True)
class _CodePointRange:
    """An inclusive range of code points, with the names it covers."""

    first: int
    last: int
    description: str


# Unicode 15.1.0, DerivedCoreProperties.txt, property Default_Ignorable_Code_Point
# (https://www.unicode.org/Public/15.1.0/ucd/DerivedCoreProperties.txt): 17 ranges,
# 4,174 code points. Cross-checked against Windows' ICU 15.1 (u_hasBinaryProperty).
_DEFAULT_IGNORABLE_RANGES = (
    _CodePointRange(0x00AD, 0x00AD, "SOFT HYPHEN"),
    _CodePointRange(0x034F, 0x034F, "COMBINING GRAPHEME JOINER"),
    _CodePointRange(0x061C, 0x061C, "ARABIC LETTER MARK"),
    _CodePointRange(0x115F, 0x1160, "HANGUL CHOSEONG FILLER..HANGUL JUNGSEONG FILLER"),
    _CodePointRange(0x17B4, 0x17B5, "KHMER VOWEL INHERENT AQ..KHMER VOWEL INHERENT AA"),
    _CodePointRange(0x180B, 0x180F, "MONGOLIAN FREE VARIATION SELECTORS, VOWEL SEPARATOR"),
    _CodePointRange(0x200B, 0x200F, "ZERO WIDTH SPACE..RIGHT-TO-LEFT MARK"),
    _CodePointRange(0x202A, 0x202E, "LEFT-TO-RIGHT EMBEDDING..RIGHT-TO-LEFT OVERRIDE"),
    _CodePointRange(0x2060, 0x206F, "WORD JOINER..NOMINAL DIGIT SHAPES (with reserved U+2065)"),
    _CodePointRange(0x3164, 0x3164, "HANGUL FILLER"),
    _CodePointRange(0xFE00, 0xFE0F, "VARIATION SELECTOR-1..VARIATION SELECTOR-16"),
    _CodePointRange(0xFEFF, 0xFEFF, "ZERO WIDTH NO-BREAK SPACE (byte-order mark)"),
    _CodePointRange(0xFFA0, 0xFFA0, "HALFWIDTH HANGUL FILLER"),
    _CodePointRange(0xFFF0, 0xFFF8, "reserved"),
    _CodePointRange(0x1BCA0, 0x1BCA3, "SHORTHAND FORMAT LETTER OVERLAP..SHORTHAND FORMAT UP STEP"),
    _CodePointRange(0x1D173, 0x1D17A, "MUSICAL SYMBOL BEGIN BEAM..MUSICAL SYMBOL END PHRASE"),
    _CodePointRange(0xE0000, 0xE0FFF, "TAG characters, VARIATION SELECTOR-17..256, reserved"),
)

# Categories removed wholesale: format characters and surrogates.
_REMOVED_CATEGORIES = frozenset({"Cf", "Cs"})

_CONTROL_CATEGORY = "Cc"

# The control characters for which ``str.isspace`` is true. They separate
# words and lines, so they are kept for ``normalise_whitespace`` to fold.
_KEPT_CONTROL_CHARACTERS = frozenset("\t\n\v\f\r\x1c\x1d\x1e\x1f\x85")


def strip_invisible_characters(text: str) -> str:
    """Remove invisible, surrogate and control characters, then apply NFKC."""

    visible_text = _removed_characters_pattern().sub("", text)

    return _normalise_nfkc_line_by_line(visible_text)


def _normalise_nfkc_line_by_line(text: str) -> str:
    """NFKC, one ``\\n``-separated line at a time: the same result, much faster.

    CPython checks the whole string quickly, but once that check fails
    anywhere (one NBSP or ligature in a 1 MB PDF) it normalises the whole
    string slowly: about 1 to 6 million characters/s, measured. Per line,
    already-normalised lines pass the quick check untouched, giving 30 to 55
    million characters/s on the same text.

    The split cannot change the result. ``\\n`` is a stable code point: it is
    canonical class 0, NFKC maps nothing to or from it, and it composes with
    nothing. So NFKC(a + "\\n" + b) == NFKC(a) + "\\n" + NFKC(b). A unit test
    compares against whole-string NFKC on random text.
    """

    lines = text.split("\n")
    normalised_lines = [unicodedata.normalize("NFKC", line) for line in lines]

    return "\n".join(normalised_lines)


@functools.cache
def _removed_characters_pattern() -> re.Pattern[str]:
    """Compile the removed set into one character class, once per process."""

    removed_ranges = _collapse_into_ranges(sorted(_removed_code_points()))

    class_items = [_character_class_item(first, last) for first, last in removed_ranges]
    character_class = "".join(class_items)

    return re.compile(f"[{character_class}]+")


def _removed_code_points() -> set[int]:
    """Every code point ``strip_invisible_characters`` removes (see the contract)."""

    removed: set[int] = set()

    for ignorable_range in _DEFAULT_IGNORABLE_RANGES:
        removed.update(range(ignorable_range.first, ignorable_range.last + 1))

    for code_point in range(sys.maxunicode + 1):
        character = chr(code_point)
        category = unicodedata.category(character)

        is_format_or_surrogate = category in _REMOVED_CATEGORIES
        is_non_whitespace_control = (
            category == _CONTROL_CATEGORY and character not in _KEPT_CONTROL_CHARACTERS
        )

        if is_format_or_surrogate or is_non_whitespace_control:
            removed.add(code_point)

    return removed


def _collapse_into_ranges(sorted_code_points: Iterable[int]) -> list[tuple[int, int]]:
    """Merge ascending code points into inclusive ``(first, last)`` runs."""

    ranges: list[tuple[int, int]] = []

    for code_point in sorted_code_points:
        if ranges and ranges[-1][1] == code_point - 1:
            ranges[-1] = (ranges[-1][0], code_point)
        else:
            ranges.append((code_point, code_point))

    return ranges


def _character_class_item(first: int, last: int) -> str:
    """One regex character-class item, written as escapes so no code point is special."""

    if first == last:
        return f"\\U{first:08X}"

    return f"\\U{first:08X}-\\U{last:08X}"


# =============================================================================
# Whitespace normalisation
# =============================================================================

# Applied to one line at a time, after ``str.splitlines`` has removed every
# line boundary, so ``\s`` here only ever matches horizontal whitespace
# (including NBSP and the other Unicode spaces).
_WHITESPACE_RUN = re.compile(r"\s+")

_THREE_OR_MORE_NEWLINES = re.compile(r"\n{3,}")

_PARAGRAPH_BREAK = "\n\n"


def normalise_whitespace(text: str) -> str:
    """Collapse whitespace and blank lines while keeping paragraph breaks."""

    normalised_lines: list[str] = []

    for line in text.splitlines():
        collapsed_line = _WHITESPACE_RUN.sub(" ", line)
        normalised_lines.append(collapsed_line.rstrip(" "))

    joined_text = "\n".join(normalised_lines)
    capped_text = _THREE_OR_MORE_NEWLINES.sub(_PARAGRAPH_BREAK, joined_text)

    return capped_text.strip()


# =============================================================================
# Truncation
# =============================================================================


def truncate(text: str, max_chars: int, suffix: str = "…") -> str:
    """Shorten ``text`` to at most ``max_chars`` characters, suffix included.

    Raises:
        ValueError: ``max_chars`` is below 1 or shorter than ``suffix``.
    """

    if max_chars < 1:
        raise ValueError(f"max_chars must be at least 1, got {max_chars}.")

    if max_chars < len(suffix):
        raise ValueError(
            f"max_chars ({max_chars}) must be at least the suffix length ({len(suffix)})."
        )

    if len(text) <= max_chars:
        return text

    kept_length = max_chars - len(suffix)
    kept_text = text[:kept_length].rstrip()

    return kept_text + suffix
