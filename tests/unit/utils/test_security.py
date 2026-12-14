"""Unit tests for ``marathon_coach.utils.security``.

Contract under test
-------------------
* ``hash_password`` emits ``scrypt$<n>$<r>$<p>$<salt_b64>$<hash_b64>`` with the
  documented defaults (n = 2**16, r = 8, p = 2, a 16-byte salt, a 32-byte key).
  The key matches an independent ``hashlib.scrypt`` computation, and every
  call uses a fresh salt.
* ``verify_password`` round-trips, rejects wrong passwords, reads the
  parameters from the stored string (older parameter sets still verify),
  NFKC-normalises passwords, compares keys with ``hmac.compare_digest``, and
  raises ``InvalidPasswordHashError`` for every malformed or out-of-bounds
  hash BEFORE running scrypt (denial-of-service protection). A tampered
  field holding a well-formed value makes it return ``False`` instead.
* Passwords that break the password rules (empty, over-long, a lone
  surrogate) make ``hash_password`` raise ``ValueError`` and make
  ``verify_password`` return ``False`` without any scrypt work. A malformed
  stored hash still raises, whatever the password.
* ``generate_api_key`` returns 43 URL-safe characters carrying 32 random bytes.
* ``constant_time_equals`` compares UTF-8 bytes with ``hmac.compare_digest``
  and never raises, even for lone surrogates.
* ``main`` and ``python -m marathon_coach.utils.security`` prompt twice, join
  Windows surrogate pairs, print only the hash, and exit 1 with a clear stderr
  message on a mismatch or a rule-breaking password (empty, over-long, lone
  surrogate).
* Every bound is pinned at its limit (accepted) and at the smallest value
  past it (rejected before scrypt); the digit rule refuses non-ASCII digits
  anywhere and an eleventh digit; over-long passwords are rejected without
  scanning their characters.

Reference hashes are built with ``hashlib.scrypt`` directly (an oracle sharing
no code with the module) and cheap parameters, except where the default or
boundary parameters themselves are under test.
"""

import base64
import getpass
import hashlib
import hmac
import re
import runpy
from collections.abc import Iterator

import pytest

from marathon_coach.utils.security import (
    DEFAULT_SCRYPT_PARAMETERS,
    MAXIMUM_PASSWORD_LENGTH,
    InvalidPasswordHashError,
    constant_time_equals,
    generate_api_key,
    hash_password,
    main,
    verify_password,
)

# =============================================================================
# Oracle helpers (independent of the module under test)
# =============================================================================

KNOWN_PASSWORD = "correct horse battery staple"

FIXED_SALT = bytes(range(16))

# Generous, so the oracle is never the component that hits a memory limit.
ORACLE_MAXMEM_BYTES = 512 * 1024 * 1024

CHEAP_COST_FACTOR = 2**10

# Built with chr() so the source file stays pure ASCII.
LONE_SURROGATE = chr(0xD800)
LONE_LOW_SURROGATE = chr(0xDC00)

# U+1F600 as Windows getpass delivers it: two UTF-16 code units.
EMOJI = chr(0x1F600)
EMOJI_AS_SURROGATE_PAIR = chr(0xD83D) + chr(0xDE00)


def scrypt_oracle(
    password: str,
    *,
    salt: bytes,
    cost_factor: int,
    block_size: int,
    parallelism: int,
    key_length: int,
) -> bytes:
    return hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=cost_factor,
        r=block_size,
        p=parallelism,
        maxmem=ORACLE_MAXMEM_BYTES,
        dklen=key_length,
    )


def encode_base64(raw_bytes: bytes) -> str:
    return base64.b64encode(raw_bytes).decode("ascii")


def build_encoded_hash(
    password: str,
    *,
    cost_factor: int = CHEAP_COST_FACTOR,
    block_size: int = 8,
    parallelism: int = 1,
    salt: bytes = FIXED_SALT,
    key_length: int = 32,
) -> str:
    derived_key = scrypt_oracle(
        password,
        salt=salt,
        cost_factor=cost_factor,
        block_size=block_size,
        parallelism=parallelism,
        key_length=key_length,
    )

    fields = [
        "scrypt",
        str(cost_factor),
        str(block_size),
        str(parallelism),
        encode_base64(salt),
        encode_base64(derived_key),
    ]
    return "$".join(fields)


def replace_field(encoded: str, field_index: int, new_value: str) -> str:
    fields = encoded.split("$")
    fields[field_index] = new_value
    return "$".join(fields)


def with_parameters(encoded: str, cost_factor: int, block_size: int, parallelism: int) -> str:
    """Swap n, r and p in a well-formed hash, keeping its salt and key fields."""

    fields = encoded.split("$")
    fields[1:4] = [str(cost_factor), str(block_size), str(parallelism)]
    return "$".join(fields)


SCHEME_INDEX, COST_INDEX, BLOCK_SIZE_INDEX, PARALLELISM_INDEX, SALT_INDEX, KEY_INDEX = range(6)

CHEAP_VALID_HASH = build_encoded_hash(KNOWN_PASSWORD)


# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture(scope="module")
def default_hash() -> str:
    """One hash with the real default parameters, shared to keep tests fast."""

    return hash_password(KNOWN_PASSWORD)


@pytest.fixture
def forbid_scrypt(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make any scrypt call fail the test: rejected hashes must cost nothing."""

    def refuse_scrypt(*arguments: object, **keyword_arguments: object) -> bytes:
        raise AssertionError("scrypt ran for a hash that should have been rejected first")

    monkeypatch.setattr(hashlib, "scrypt", refuse_scrypt)


def install_compare_digest_spy(monkeypatch: pytest.MonkeyPatch) -> list[tuple[object, object]]:
    """Record every ``hmac.compare_digest`` call while keeping its behaviour."""

    recorded_calls: list[tuple[object, object]] = []
    real_compare_digest = hmac.compare_digest

    def spy_compare_digest(first: bytes, second: bytes) -> bool:
        recorded_calls.append((first, second))
        return real_compare_digest(first, second)

    monkeypatch.setattr(hmac, "compare_digest", spy_compare_digest)
    return recorded_calls


# =============================================================================
# hash_password
# =============================================================================


def test_hash_password_uses_the_documented_format_and_defaults(default_hash: str) -> None:
    fields = default_hash.split("$")
    scheme, cost_text, block_size_text, parallelism_text, salt_text, key_text = fields

    assert scheme == "scrypt"
    assert (cost_text, block_size_text, parallelism_text) == ("65536", "8", "2")
    assert len(base64.b64decode(salt_text, validate=True)) == 16
    assert len(base64.b64decode(key_text, validate=True)) == 32

    assert DEFAULT_SCRYPT_PARAMETERS.cost_factor == 2**16
    assert DEFAULT_SCRYPT_PARAMETERS.block_size == 8
    assert DEFAULT_SCRYPT_PARAMETERS.parallelism == 2


def test_hash_password_key_matches_an_independent_scrypt_computation(default_hash: str) -> None:
    fields = default_hash.split("$")
    salt = base64.b64decode(fields[SALT_INDEX])
    stored_key = base64.b64decode(fields[KEY_INDEX])

    expected_key = scrypt_oracle(
        KNOWN_PASSWORD,
        salt=salt,
        cost_factor=2**16,
        block_size=8,
        parallelism=2,
        key_length=32,
    )

    assert stored_key == expected_key


def test_hash_password_uses_a_fresh_salt_every_time(default_hash: str) -> None:
    second_hash = hash_password(KNOWN_PASSWORD)

    assert second_hash != default_hash
    assert second_hash.split("$")[SALT_INDEX] != default_hash.split("$")[SALT_INDEX]


def test_hash_password_normalises_the_password_to_nfkc() -> None:
    decomposed_password = "cafe\u0301"
    composed_password = "caf\u00e9"

    fields = hash_password(decomposed_password).split("$")

    expected_key = scrypt_oracle(
        composed_password,
        salt=base64.b64decode(fields[SALT_INDEX]),
        cost_factor=2**16,
        block_size=8,
        parallelism=2,
        key_length=32,
    )
    assert base64.b64decode(fields[KEY_INDEX]) == expected_key


def test_hash_password_accepts_a_password_of_exactly_the_maximum_length() -> None:
    longest_password = "x" * MAXIMUM_PASSWORD_LENGTH

    encoded = hash_password(longest_password)

    assert encoded.startswith("scrypt$65536$8$2$")


@pytest.mark.parametrize(
    ("password", "message_pattern"),
    [
        pytest.param("", "must not be empty", id="empty"),
        pytest.param("x" * (MAXIMUM_PASSWORD_LENGTH + 1), "too long", id="one-over-maximum"),
        pytest.param("ab" + LONE_SURROGATE, "lone surrogate", id="lone-high-surrogate"),
        pytest.param("ab" + LONE_LOW_SURROGATE, "lone surrogate", id="lone-low-surrogate"),
        pytest.param(chr(0xDFFF) + "ab", "lone surrogate", id="last-surrogate"),
    ],
)
def test_hash_password_rejects_unacceptable_passwords(password: str, message_pattern: str) -> None:
    with pytest.raises(ValueError, match=message_pattern):
        hash_password(password)


class UnscannablePassword(str):
    """A password whose characters must not be read: iterating it fails the test."""

    __slots__ = ()

    def __iter__(self) -> Iterator[str]:
        raise AssertionError("an over-long password was scanned character by character")


def test_over_long_passwords_are_rejected_without_scanning_them() -> None:
    # The length rule runs first, so rejecting a huge input costs O(1).
    over_long_password = UnscannablePassword("x" * (MAXIMUM_PASSWORD_LENGTH + 1))

    with pytest.raises(ValueError, match="too long"):
        hash_password(over_long_password)

    assert verify_password(over_long_password, CHEAP_VALID_HASH) is False


def test_maximum_password_length_is_documented_value() -> None:
    assert MAXIMUM_PASSWORD_LENGTH == 1024


# =============================================================================
# verify_password: round trips and wrong passwords
# =============================================================================


def test_verify_password_accepts_the_right_password(default_hash: str) -> None:
    assert verify_password(KNOWN_PASSWORD, default_hash) is True


def test_verify_password_rejects_a_wrong_password(default_hash: str) -> None:
    assert verify_password("correct horse battery stapl", default_hash) is False


@pytest.mark.parametrize(
    "wrong_password",
    [
        pytest.param("Correct horse battery staple", id="case-changed"),
        pytest.param("correct horse battery staple ", id="trailing-space"),
        pytest.param(" correct horse battery staple", id="leading-space"),
        pytest.param("correct horse battery staplex", id="extra-character"),
        pytest.param("correct  horse battery staple", id="doubled-space"),
        pytest.param("x", id="unrelated"),
    ],
)
def test_verify_password_rejects_near_miss_passwords(wrong_password: str) -> None:
    assert verify_password(wrong_password, CHEAP_VALID_HASH) is False


@pytest.mark.parametrize(
    ("nfkc_password", "typed_password"),
    [
        pytest.param("caf\u00e9", "cafe\u0301", id="decomposed-accent"),
        pytest.param("pass", "\uff50\uff41\uff53\uff53", id="fullwidth-letters"),
        pytest.param("file", "\ufb01le", id="ligature"),
    ],
)
def test_verify_password_normalises_the_typed_password_to_nfkc(
    nfkc_password: str, typed_password: str
) -> None:
    # The oracle hashes the NFKC form directly, as hash_password stores it.
    encoded = build_encoded_hash(nfkc_password)

    assert verify_password(typed_password, encoded) is True


@pytest.mark.usefixtures("forbid_scrypt")
@pytest.mark.parametrize(
    "password",
    [
        pytest.param("", id="empty"),
        pytest.param("x" * (MAXIMUM_PASSWORD_LENGTH + 1), id="one-over-maximum"),
        pytest.param("x" * 10_000_000, id="ten-million-characters"),
        pytest.param("ab" + LONE_SURROGATE, id="lone-high-surrogate"),
        pytest.param("ab" + LONE_LOW_SURROGATE, id="lone-low-surrogate"),
        pytest.param(chr(0xDFFF) + "ab", id="last-surrogate"),
    ],
)
def test_verify_password_returns_false_for_unacceptable_passwords_without_scrypt(
    password: str,
) -> None:
    # hash_password refuses these passwords, so no stored hash can match them;
    # rejecting them must cost nothing (forbid_scrypt fails the test otherwise).
    assert verify_password(password, CHEAP_VALID_HASH) is False


def test_verify_password_accepts_a_password_of_exactly_the_maximum_length() -> None:
    longest_password = "x" * MAXIMUM_PASSWORD_LENGTH
    encoded = build_encoded_hash(longest_password)

    assert verify_password(longest_password, encoded) is True


@pytest.mark.parametrize(
    "password",
    [
        pytest.param("", id="empty"),
        pytest.param("x" * (MAXIMUM_PASSWORD_LENGTH + 1), id="over-long"),
        pytest.param(KNOWN_PASSWORD, id="acceptable"),
    ],
)
def test_verify_password_reports_a_malformed_hash_whatever_the_password(password: str) -> None:
    # A corrupt stored hash is a configuration error: it must surface even
    # when the typed password would be cheaply rejected.
    with pytest.raises(InvalidPasswordHashError):
        verify_password(password, "not-a-hash")


def test_invalid_password_hash_error_is_not_a_value_error() -> None:
    # A broken stored hash must never be swallowed by ``except ValueError``
    # meant for user input.
    assert not issubclass(InvalidPasswordHashError, ValueError)


# =============================================================================
# verify_password: parameters come from the stored hash
# =============================================================================


@pytest.mark.parametrize(
    ("cost_factor", "block_size", "parallelism"),
    [
        pytest.param(2**17, 8, 1, id="owasp-primary-128MiB-memory-ceiling"),
        pytest.param(2**15, 8, 3, id="owasp-alternative-p3"),
        pytest.param(2**14, 8, 1, id="older-weaker-parameters"),
        pytest.param(2**15, 1, 1, id="largest-n-allowed-for-r1"),
        pytest.param(4, 16, 16, id="largest-r-and-p"),
        pytest.param(2**14, 8, 16, id="work-exactly-at-ceiling"),
    ],
)
def test_verify_password_uses_the_parameters_stored_in_the_hash(
    cost_factor: int, block_size: int, parallelism: int
) -> None:
    encoded = build_encoded_hash(
        KNOWN_PASSWORD,
        cost_factor=cost_factor,
        block_size=block_size,
        parallelism=parallelism,
    )

    assert verify_password(KNOWN_PASSWORD, encoded) is True


@pytest.mark.parametrize(
    ("salt_length", "key_length"),
    [
        pytest.param(16, 16, id="shortest-salt-and-key"),
        pytest.param(64, 64, id="longest-salt-and-key"),
        pytest.param(32, 20, id="mixed-lengths"),
    ],
)
def test_verify_password_accepts_salt_and_key_lengths_within_bounds(
    salt_length: int, key_length: int
) -> None:
    encoded = build_encoded_hash(
        KNOWN_PASSWORD,
        salt=bytes(range(salt_length)),
        key_length=key_length,
    )

    assert verify_password(KNOWN_PASSWORD, encoded) is True
    assert verify_password("wrong password", encoded) is False


# =============================================================================
# verify_password: tampering
# =============================================================================

OTHER_SALT = bytes(range(100, 116))

FLIPPED_KEY = bytearray(base64.b64decode(CHEAP_VALID_HASH.split("$")[KEY_INDEX]))
FLIPPED_KEY[-1] ^= 0x01


@pytest.mark.parametrize(
    ("field_index", "tampered_value"),
    [
        pytest.param(COST_INDEX, str(CHEAP_COST_FACTOR * 2), id="n"),
        pytest.param(BLOCK_SIZE_INDEX, "4", id="r"),
        pytest.param(PARALLELISM_INDEX, "2", id="p"),
        pytest.param(SALT_INDEX, encode_base64(OTHER_SALT), id="salt"),
        pytest.param(KEY_INDEX, encode_base64(bytes(FLIPPED_KEY)), id="key"),
    ],
)
def test_a_well_formed_tampered_field_makes_verification_fail(
    field_index: int, tampered_value: str
) -> None:
    assert verify_password(KNOWN_PASSWORD, CHEAP_VALID_HASH) is True

    tampered_hash = replace_field(CHEAP_VALID_HASH, field_index, tampered_value)

    assert verify_password(KNOWN_PASSWORD, tampered_hash) is False


def non_canonical_base64(raw_bytes: bytes) -> str:
    """Spell ``raw_bytes`` with a nonzero unused bit, which still decodes the same."""

    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
    canonical = encode_base64(raw_bytes)
    unpadded = canonical.rstrip("=")
    last_character = unpadded[-1]
    altered_character = alphabet[alphabet.index(last_character) | 0x01]
    altered = unpadded[:-1] + altered_character + canonical[len(unpadded) :]

    assert altered != canonical
    assert base64.b64decode(altered, validate=True) == raw_bytes
    return altered


CHEAP_SALT_TEXT = CHEAP_VALID_HASH.split("$")[SALT_INDEX]
CHEAP_KEY_TEXT = CHEAP_VALID_HASH.split("$")[KEY_INDEX]

# 16 bytes whose standard base64 is all "+" and "/", spelt in the URL-safe
# alphabet ("-" and "_") instead.
URL_SAFE_SALT_TEXT = base64.urlsafe_b64encode(b"\xfb\xff" * 8).decode("ascii")

MALFORMED_HASHES = [
    pytest.param("", id="empty-string"),
    pytest.param("scrypt", id="one-field"),
    pytest.param(CHEAP_VALID_HASH.rsplit("$", 1)[0], id="five-fields"),
    pytest.param(CHEAP_VALID_HASH + "$extra", id="seven-fields"),
    pytest.param(replace_field(CHEAP_VALID_HASH, SCHEME_INDEX, "bcrypt"), id="scheme-bcrypt"),
    pytest.param(replace_field(CHEAP_VALID_HASH, SCHEME_INDEX, "SCRYPT"), id="scheme-uppercase"),
    pytest.param(replace_field(CHEAP_VALID_HASH, SCHEME_INDEX, ""), id="scheme-empty"),
    pytest.param(replace_field(CHEAP_VALID_HASH, COST_INDEX, "01024"), id="n-leading-zero"),
    pytest.param(replace_field(CHEAP_VALID_HASH, COST_INDEX, "+1024"), id="n-plus-sign"),
    pytest.param(replace_field(CHEAP_VALID_HASH, COST_INDEX, " 1024"), id="n-leading-space"),
    pytest.param(replace_field(CHEAP_VALID_HASH, COST_INDEX, "1024 "), id="n-trailing-space"),
    pytest.param(replace_field(CHEAP_VALID_HASH, COST_INDEX, "0x400"), id="n-hexadecimal"),
    pytest.param(replace_field(CHEAP_VALID_HASH, COST_INDEX, "1e3"), id="n-exponent"),
    pytest.param(replace_field(CHEAP_VALID_HASH, COST_INDEX, "1_024"), id="n-underscore"),
    pytest.param(
        replace_field(CHEAP_VALID_HASH, COST_INDEX, "\uff11\uff10\uff12\uff14"),
        id="n-fullwidth-digits",
    ),
    pytest.param(replace_field(CHEAP_VALID_HASH, COST_INDEX, ""), id="n-empty"),
    pytest.param(replace_field(CHEAP_VALID_HASH, COST_INDEX, "1" * 11), id="n-eleven-digits"),
    pytest.param(replace_field(CHEAP_VALID_HASH, COST_INDEX, "9" * 5000), id="n-huge-number"),
    pytest.param(replace_field(CHEAP_VALID_HASH, BLOCK_SIZE_INDEX, "-8"), id="r-negative"),
    pytest.param(replace_field(CHEAP_VALID_HASH, BLOCK_SIZE_INDEX, "0"), id="r-zero"),
    pytest.param(replace_field(CHEAP_VALID_HASH, PARALLELISM_INDEX, "0"), id="p-zero"),
    pytest.param(replace_field(CHEAP_VALID_HASH, SALT_INDEX, "!!!!"), id="salt-bad-alphabet"),
    pytest.param(
        replace_field(CHEAP_VALID_HASH, SALT_INDEX, CHEAP_SALT_TEXT.rstrip("=")),
        id="salt-missing-padding",
    ),
    pytest.param(
        replace_field(CHEAP_VALID_HASH, SALT_INDEX, non_canonical_base64(FIXED_SALT)),
        id="salt-non-canonical",
    ),
    pytest.param(
        replace_field(CHEAP_VALID_HASH, SALT_INDEX, URL_SAFE_SALT_TEXT),
        id="salt-url-safe-alphabet",
    ),
    pytest.param(
        replace_field(CHEAP_VALID_HASH, SALT_INDEX, CHEAP_SALT_TEXT + "\n"),
        id="salt-trailing-newline",
    ),
    pytest.param(
        replace_field(CHEAP_VALID_HASH, SALT_INDEX, "\u00e9" + CHEAP_SALT_TEXT[1:]),
        id="salt-non-ascii",
    ),
    pytest.param(replace_field(CHEAP_VALID_HASH, SALT_INDEX, ""), id="salt-empty"),
    pytest.param(
        replace_field(CHEAP_VALID_HASH, SALT_INDEX, encode_base64(bytes(15))),
        id="salt-15-bytes",
    ),
    pytest.param(
        replace_field(CHEAP_VALID_HASH, SALT_INDEX, encode_base64(bytes(65))),
        id="salt-65-bytes",
    ),
    pytest.param(
        replace_field(CHEAP_VALID_HASH, KEY_INDEX, encode_base64(bytes(15))),
        id="key-15-bytes",
    ),
    pytest.param(
        replace_field(CHEAP_VALID_HASH, KEY_INDEX, encode_base64(bytes(65))),
        id="key-65-bytes",
    ),
    pytest.param(
        replace_field(CHEAP_VALID_HASH, KEY_INDEX, CHEAP_KEY_TEXT + "\n"),
        id="key-trailing-newline",
    ),
    pytest.param(
        replace_field(
            CHEAP_VALID_HASH,
            KEY_INDEX,
            non_canonical_base64(base64.b64decode(CHEAP_KEY_TEXT)),
        ),
        id="key-non-canonical",
    ),
]


@pytest.mark.usefixtures("forbid_scrypt")
@pytest.mark.parametrize("encoded", MALFORMED_HASHES)
def test_malformed_hashes_raise_before_any_scrypt_work(encoded: str) -> None:
    with pytest.raises(InvalidPasswordHashError):
        verify_password(KNOWN_PASSWORD, encoded)


@pytest.mark.usefixtures("forbid_scrypt")
@pytest.mark.parametrize(
    ("field_index", "field_text"),
    [
        # int() accepts any Unicode decimal digit, so these would otherwise be
        # second spellings of 1024 and 10.
        pytest.param(COST_INDEX, "1" + chr(0x0660) + "24", id="n-arabic-indic-digit-after-first"),
        pytest.param(COST_INDEX, "1" + chr(0xFF10) + "24", id="n-fullwidth-digit-after-first"),
        pytest.param(BLOCK_SIZE_INDEX, "1" + chr(0x0966), id="r-devanagari-digit-after-first"),
        # Eleven digits are refused by the digit rule itself, not by a later bound.
        pytest.param(COST_INDEX, str(2**34), id="n-eleven-digit-power-of-two"),
        pytest.param(PARALLELISM_INDEX, "1" + "0" * 10, id="p-eleven-digits"),
    ],
)
def test_decimal_fields_accept_only_ascii_digits_and_at_most_ten(
    field_index: int, field_text: str
) -> None:
    encoded = replace_field(CHEAP_VALID_HASH, field_index, field_text)

    with pytest.raises(InvalidPasswordHashError, match="decimal integer of at most 10 digits"):
        verify_password(KNOWN_PASSWORD, encoded)


def test_error_messages_never_echo_the_salt_or_key() -> None:
    encoded = replace_field(CHEAP_VALID_HASH, KEY_INDEX, encode_base64(bytes(15)))

    with pytest.raises(InvalidPasswordHashError) as error_info:
        verify_password(KNOWN_PASSWORD, encoded)

    message = str(error_info.value)
    assert CHEAP_SALT_TEXT not in message
    assert encode_base64(bytes(15)) not in message
    assert KNOWN_PASSWORD not in message


# =============================================================================
# verify_password: parameter bounds (denial-of-service protection)
# =============================================================================


@pytest.mark.usefixtures("forbid_scrypt")
@pytest.mark.parametrize(
    ("cost_factor", "block_size", "parallelism", "message_pattern"),
    [
        pytest.param(1, 8, 1, "power of two", id="n-one"),
        pytest.param(3, 8, 1, "power of two", id="n-three"),
        pytest.param(1000, 8, 1, "power of two", id="n-not-power-of-two"),
        pytest.param(16, 17, 1, "r must be between", id="r-above-maximum"),
        pytest.param(16, 8, 17, "p must be between", id="p-above-maximum"),
        pytest.param(2**16, 1, 1, re.escape("n < 2**(16*r)"), id="n-too-large-for-r1"),
        pytest.param(2**18, 8, 1, "memory", id="memory-256MiB-with-r8"),
        pytest.param(2**17, 16, 1, "memory", id="memory-256MiB-with-r16"),
        pytest.param(2**30, 8, 1, "memory", id="memory-absurd"),
        pytest.param(2**33, 8, 1, "memory", id="ten-digit-n-passes-the-digit-rule"),
        # The smallest memory above the 128 MiB ceiling that valid parameters can
        # express is 128 * 2**17 * 9 = 144 MiB; its work (9 * 2**17) is in bounds.
        pytest.param(2**17, 9, 1, "memory", id="memory-smallest-above-ceiling"),
        pytest.param(2**14, 16, 16, "work", id="work-four-times-owasp"),
        pytest.param(2**17, 8, 3, "work", id="work-one-and-a-half-times-ceiling"),
        # The smallest work above the 2**21 ceiling that valid parameters can
        # express is 2**21 + 2**15 (r * p = 65 or 130); memory stays in bounds.
        pytest.param(2**15, 13, 5, "work", id="work-smallest-above-ceiling-n15"),
        pytest.param(2**14, 10, 13, "work", id="work-smallest-above-ceiling-n14"),
    ],
)
def test_out_of_bounds_parameters_raise_before_any_scrypt_work(
    cost_factor: int, block_size: int, parallelism: int, message_pattern: str
) -> None:
    encoded = with_parameters(CHEAP_VALID_HASH, cost_factor, block_size, parallelism)

    with pytest.raises(InvalidPasswordHashError, match=message_pattern):
        verify_password(KNOWN_PASSWORD, encoded)


# =============================================================================
# verify_password: constant-time comparison
# =============================================================================


def test_verify_password_compares_keys_with_compare_digest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded_calls = install_compare_digest_spy(monkeypatch)
    stored_key = base64.b64decode(CHEAP_KEY_TEXT)

    assert verify_password(KNOWN_PASSWORD, CHEAP_VALID_HASH) is True
    assert verify_password("wrong password", CHEAP_VALID_HASH) is False

    assert len(recorded_calls) == 2
    assert all(second == stored_key for _first, second in recorded_calls)
    assert all(isinstance(first, bytes) for first, _second in recorded_calls)


# =============================================================================
# generate_api_key
# =============================================================================

URL_SAFE_KEY_PATTERN = re.compile(r"[A-Za-z0-9_-]{43}")


def test_generate_api_key_carries_256_bits_in_url_safe_characters() -> None:
    api_key = generate_api_key()

    assert URL_SAFE_KEY_PATTERN.fullmatch(api_key) is not None
    assert len(base64.urlsafe_b64decode(api_key + "=")) == 32


def test_generate_api_key_never_repeats() -> None:
    api_keys = {generate_api_key() for _ in range(1000)}

    assert len(api_keys) == 1000


# =============================================================================
# constant_time_equals
# =============================================================================


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        pytest.param("secret-key", "secret-key", True, id="equal"),
        pytest.param("secret-key", "secret-kez", False, id="last-character-differs"),
        pytest.param("secret-key", "Secret-key", False, id="first-character-differs"),
        pytest.param("secret-key", "secret-key-longer", False, id="prefix"),
        pytest.param("", "", True, id="both-empty"),
        pytest.param("", "x", False, id="one-empty"),
        pytest.param("caf\u00e9", "caf\u00e9", True, id="non-ascii-equal"),
        pytest.param("caf\u00e9", "cafe", False, id="non-ascii-differs"),
        pytest.param("caf\u00e9", "cafe\u0301", False, id="no-unicode-normalisation"),
        # Lone surrogates never raise; comparison stays exact.
        pytest.param("k" + LONE_SURROGATE, "k" + LONE_SURROGATE, True, id="same-lone-surrogate"),
        pytest.param("k" + LONE_SURROGATE, "k" + LONE_LOW_SURROGATE, False, id="other-surrogate"),
        pytest.param("k" + LONE_SURROGATE, "k", False, id="surrogate-versus-none"),
        pytest.param(EMOJI_AS_SURROGATE_PAIR, EMOJI, False, id="unjoined-pair-versus-emoji"),
    ],
)
def test_constant_time_equals(first: str, second: str, expected: bool) -> None:
    assert constant_time_equals(first, second) is expected


def test_constant_time_equals_uses_compare_digest_on_utf8_bytes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded_calls = install_compare_digest_spy(monkeypatch)

    assert constant_time_equals("caf\u00e9", "caf\u00e9") is True

    assert recorded_calls == [("caf\u00e9".encode(), "caf\u00e9".encode())]


# =============================================================================
# Command-line entry point
# =============================================================================


def install_fake_getpass(monkeypatch: pytest.MonkeyPatch, answers: list[str]) -> list[str]:
    """Replace ``getpass.getpass`` with scripted answers; return the prompts shown."""

    shown_prompts: list[str] = []
    remaining_answers = iter(answers)

    def fake_getpass(prompt: str = "Password: ", stream: object = None) -> str:
        shown_prompts.append(prompt)
        return next(remaining_answers)

    monkeypatch.setattr(getpass, "getpass", fake_getpass)
    return shown_prompts


def test_main_prints_only_a_verifiable_hash(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    shown_prompts = install_fake_getpass(monkeypatch, [KNOWN_PASSWORD, KNOWN_PASSWORD])

    exit_status = main()

    captured = capsys.readouterr()
    output_lines = captured.out.splitlines()

    assert exit_status == 0
    assert len(shown_prompts) == 2
    assert len(output_lines) == 1
    assert verify_password(KNOWN_PASSWORD, output_lines[0]) is True
    assert captured.err == ""
    assert KNOWN_PASSWORD not in captured.out


def test_main_joins_windows_surrogate_pairs_before_hashing(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Windows getpass returns an emoji as two UTF-16 code units; the hash must
    # match the same password typed in a browser (one real code point).
    typed_on_windows = "run" + EMOJI_AS_SURROGATE_PAIR + "fast"
    typed_in_browser = "run" + EMOJI + "fast"
    install_fake_getpass(monkeypatch, [typed_on_windows, typed_on_windows])

    exit_status = main()

    captured = capsys.readouterr()
    assert exit_status == 0
    assert captured.err == ""
    assert verify_password(typed_in_browser, captured.out.strip()) is True


@pytest.mark.parametrize(
    ("answers", "message_pattern"),
    [
        pytest.param(["first password", "second password"], "do not match", id="mismatch"),
        pytest.param(["", ""], "must not be empty", id="empty"),
        pytest.param(
            ["x" * (MAXIMUM_PASSWORD_LENGTH + 1)] * 2,
            "too long",
            id="too-long",
        ),
        pytest.param(["pass" + LONE_SURROGATE] * 2, "lone surrogate", id="lone-high-surrogate"),
        pytest.param(["pass" + LONE_LOW_SURROGATE] * 2, "lone surrogate", id="lone-low-surrogate"),
        pytest.param(
            ["pass" + LONE_SURROGATE, "pass" + LONE_LOW_SURROGATE],
            "do not match",
            id="mismatch-with-surrogates",
        ),
    ],
)
def test_main_fails_clearly_without_printing_a_hash(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    answers: list[str],
    message_pattern: str,
) -> None:
    install_fake_getpass(monkeypatch, answers)

    exit_status = main()

    captured = capsys.readouterr()
    assert exit_status == 1
    assert captured.out == ""
    assert re.search(message_pattern, captured.err) is not None
    assert captured.err.startswith("error: ")
    for answer in answers:
        if answer:
            assert answer not in captured.err


@pytest.mark.filterwarnings("ignore:.*found in sys.modules.*:RuntimeWarning")
def test_module_entry_point_exits_with_the_status_from_main(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    install_fake_getpass(monkeypatch, ["first password", "second password"])

    with pytest.raises(SystemExit) as exit_info:
        runpy.run_module("marathon_coach.utils.security", run_name="__main__")

    assert exit_info.value.code == 1
    assert "do not match" in capsys.readouterr().err
