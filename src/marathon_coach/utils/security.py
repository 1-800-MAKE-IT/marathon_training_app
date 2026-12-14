"""Password hashing, API key generation and constant-time comparison (stdlib only).

The Streamlit frontend checks a user's password against a hash stored in its
secrets, and the backend checks an API key sent by the frontend. Both checks
live here so that every comparison of a secret is constant-time and every
stored password uses one well-reviewed scheme.

Contract
--------
``InvalidPasswordHashError``
    Raised by ``verify_password`` when the *stored* hash is malformed: wrong
    scheme, wrong field count, a field that is not canonical base64 or not a
    plain decimal integer, or scrypt parameters outside the accepted bounds
    (see "Verification bounds" below). It is deliberately NOT a ``ValueError``
    subclass: a broken stored hash is an operator's configuration error and
    must never be confused with, or swallowed as, a user typing a bad
    password. Messages never contain the password, the salt or the hash.

``hash_password(password: str) -> str``
    Returns ``scrypt$<n>$<r>$<p>$<salt_b64>$<hash_b64>``, computed with stdlib
    ``hashlib.scrypt`` using ``DEFAULT_SCRYPT_PARAMETERS``, a fresh random
    16-byte salt (``secrets.token_bytes``) and a 32-byte derived key. ``n``,
    ``r`` and ``p`` are plain decimal integers; both binary fields use the
    standard base64 alphabet with ``=`` padding. Hashing the same password
    twice gives two different strings (different salts).

``verify_password(password: str, encoded: str) -> bool``
    Returns ``True`` if and only if ``password`` derives the stored key.

    * The scrypt parameters, salt and key length are read FROM ``encoded``,
      never from the current defaults, so hashes created before a parameter
      change keep verifying.
    * The derived keys are compared with ``hmac.compare_digest``, so the time
      taken does not reveal how many leading bytes matched.
    * Every field is validated, and every bound checked, BEFORE any scrypt
      work starts, so a crafted hash cannot make the process allocate
      unbounded memory or burn unbounded CPU.
    * Raises ``InvalidPasswordHashError`` on a malformed ``encoded``. This is
      checked first, so a corrupt configuration is reported even when the
      typed password is also unacceptable.
    * A password that breaks the "Password rules" (empty, too long, a lone
      surrogate) returns ``False`` without any scrypt work: ``hash_password``
      refuses such passwords, so no stored hash can match one, and a huge
      input costs nothing. It never raises ``ValueError``, so callers need
      not duplicate the rules.

``generate_api_key() -> str``
    Returns a new random key from ``secrets.token_urlsafe``: 32 random bytes
    (256 bits of entropy) rendered as 43 URL-safe base64 characters
    (``A-Z a-z 0-9 - _``, no padding), safe in HTTP headers and env files.

``constant_time_equals(a: str, b: str) -> bool``
    ``hmac.compare_digest`` over the UTF-8 encodings of both strings. Use it
    for every comparison of a secret (API keys, tokens). Encoding first makes
    non-ASCII input work (``compare_digest`` refuses non-ASCII ``str``). The
    encoding uses ``errors="surrogatepass"``, which is still one-to-one, so
    the function is total over ``str``: a string holding a lone surrogate
    compares normally (equal only to an identical string) and never raises.
    The run time depends on the lengths, never on where the strings differ.

``main() -> int`` / ``python -m marathon_coach.utils.security``
    Asks for a password twice with ``getpass`` (no echo). On Windows,
    ``getpass`` returns UTF-16 code units, so a typed emoji arrives as two
    surrogate code points; each entry therefore has its surrogate pairs
    joined into real code points first, so the hash matches the same
    password typed in a browser. It then prints ONLY the encoded hash on
    stdout and returns 0. If the two entries differ, or the password breaks
    a password rule (empty, too long, a lone surrogate left after joining),
    it prints a one-line ``error: ...`` message on stderr, prints nothing on
    stdout and returns 1 (no traceback). The password is never printed.

Password rules
--------------
One private function, ``_password_rule_violation``, defines the rules, so
``hash_password`` (raises ``ValueError``) and ``verify_password`` (returns
``False``) can never disagree about them:

* the password must not be empty;
* it may hold at most ``MAXIMUM_PASSWORD_LENGTH`` (1024) characters, counted
  as Python ``str`` code points before normalisation. The cap stops a
  multi-megabyte "password" from being a cheap way to make the server work,
  and is far above any real password (NIST SP 800-63B asks verifiers to
  allow at least 64);
* it must not contain a lone surrogate (U+D800-U+DFFF), which cannot be
  encoded as UTF-8.

Whitespace is significant and never stripped. The password is normalised to
Unicode NFKC before UTF-8 encoding, as NIST SP 800-63B recommends, so the
same visible password verifies whether a system typed it composed (``é``) or
decomposed (``e`` + combining accent).

Parameter choice (``DEFAULT_SCRYPT_PARAMETERS``: n = 2**16, r = 8, p = 2)
--------------------------------------------------------------------------
* OWASP's Password Storage Cheat Sheet recommends scrypt with n = 2**17,
  r = 8, p = 1, and lists rows of equal strength that trade memory for
  parallelism: (2**16, 8, 2), (2**15, 8, 3), (2**14, 8, 5), (2**13, 8, 10).
* scrypt needs about ``128 * n * r`` bytes of RAM per hash. The primary row
  needs 128 MiB; (2**16, 8, 2) does the same total work (n * r * p = 2**20)
  with 64 MiB, because OpenSSL runs the p lanes one after another.
* What the trade costs: OWASP rates the rows as equivalent, and the
  attacker's compute per guess is unchanged. Memory-hardness, however,
  charges an attacker memory multiplied by time. The two lanes are
  independent 64 MiB computations, so that product per guess halves
  compared with (2**17, 8, 1). We accept this for a smaller footprint.
* Streamlit Community Cloud gives the whole app roughly 1 GB, shared by
  Streamlit, LangGraph and the in-memory vector store. Halving the
  transient allocation per login keeps several concurrent logins well clear
  of that limit. Measured cost: about 0.35 s per hash on a 2026 desktop;
  expect somewhat slower on shared cloud CPUs, which is acceptable for a
  login.
* Salt: 16 random bytes (OWASP's and NIST SP 800-132's 128-bit minimum).
  Derived key: 32 bytes (256 bits).

Memory cap (``maxmem``)
-----------------------
OpenSSL refuses scrypt calls needing more than ``maxmem`` bytes, and its
default cap (32 MiB) is too small for these parameters, so it is always set
explicitly. OpenSSL actually needs ``128 * r * (n + 2) + 128 * r * p``
bytes, a little more than ``128 * n * r``: a cap of exactly 128 MiB rejects
(2**17, 8, 1). The cap is therefore the largest accepted scrypt memory
(128 MiB, below) plus 1 MiB of headroom, which covers that overhead for
every ``r`` and ``p`` within bounds (at most 128 * 16 * 18 bytes = 36 KiB).

Verification bounds (denial-of-service protection)
--------------------------------------------------
A stored hash is accepted only if all of these hold, otherwise
``InvalidPasswordHashError`` is raised before any hashing starts:

* ``n``, ``r`` and ``p`` are ASCII decimal integers of at most 10 digits
  with no sign, spaces or leading zeros (so ``int`` never sees "+8",
  "0x10", fullwidth digits or a 10,000-digit number);
* ``n`` is a power of two, ``n >= 2``, and ``n < 2 ** (16 * r)`` (RFC 7914;
  this only restricts ``r = 1`` to ``n <= 2**15``);
* ``1 <= r <= 16`` and ``1 <= p <= 16``;
* memory: ``128 * n * r <= 128 MiB`` (OWASP's primary row is the ceiling);
* work: ``n * r * p <= 2**21``, twice OWASP's recommended work, so the
  slowest acceptable hash costs about two of today's logins and the
  defaults can be doubled once before this bound must move;
* the salt decodes to 16..64 bytes and the derived key to 16..64 bytes, and
  both are canonical base64 (re-encoding gives back the exact text), so one
  hash has exactly one valid spelling.

Raising the defaults beyond these bounds requires raising the bounds in the
same change; a test asserts that the defaults lie within them.

What this module deliberately does not do
-----------------------------------------
* It does not store, load or rotate hashes or keys; callers own storage
  (Streamlit secrets, environment variables).
* It does not rehash old-parameter hashes on login. Old hashes verify with
  their own parameters; upgrading them is a caller decision.
* It does not rate-limit login attempts; that belongs to the caller.
"""

import base64
import getpass
import hashlib
import hmac
import re
import secrets
import sys
import unicodedata
from dataclasses import dataclass

# =============================================================================
# Errors
# =============================================================================


class InvalidPasswordHashError(Exception):
    """A stored password hash is malformed or uses out-of-bounds parameters.

    This signals a configuration problem with the stored hash, not a wrong
    password; a wrong password makes ``verify_password`` return ``False``.
    """


# =============================================================================
# Parameters and bounds
# =============================================================================


@dataclass(frozen=True)
class ScryptParameters:
    """The three scrypt cost parameters, named after RFC 7914's n, r and p."""

    cost_factor: int
    """``n``: CPU/memory cost; a power of two."""

    block_size: int
    """``r``: block size multiplier (8 means 1 KiB blocks)."""

    parallelism: int
    """``p``: number of independent lanes (run sequentially by OpenSSL)."""


DEFAULT_SCRYPT_PARAMETERS = ScryptParameters(cost_factor=2**16, block_size=8, parallelism=2)

MAXIMUM_PASSWORD_LENGTH = 1024

_SCHEME_NAME = "scrypt"
_FIELD_SEPARATOR = "$"
_FIELD_COUNT = 6

_SALT_LENGTH_BYTES = 16
_DERIVED_KEY_LENGTH_BYTES = 32

_MINIMUM_SALT_LENGTH_BYTES = 16
_MAXIMUM_SALT_LENGTH_BYTES = 64
_MINIMUM_DERIVED_KEY_LENGTH_BYTES = 16
_MAXIMUM_DERIVED_KEY_LENGTH_BYTES = 64

_MAXIMUM_BLOCK_SIZE = 16
_MAXIMUM_PARALLELISM = 16
_MAXIMUM_SCRYPT_MEMORY_BYTES = 128 * 1024 * 1024
_MAXIMUM_SCRYPT_WORK = 2**21

_OPENSSL_MEMORY_HEADROOM_BYTES = 1024 * 1024
_MAXMEM_BYTES = _MAXIMUM_SCRYPT_MEMORY_BYTES + _OPENSSL_MEMORY_HEADROOM_BYTES

# ASCII digits only (an explicit class, not \d, which matches any Unicode
# digit), no leading zero, and at most 10 digits so parsing stays trivial.
_DECIMAL_FIELD_PATTERN = re.compile(r"[1-9][0-9]{0,9}")

_API_KEY_ENTROPY_BYTES = 32


@dataclass(frozen=True)
class _DecodedPasswordHash:
    """A stored hash after parsing and validation."""

    parameters: ScryptParameters
    salt: bytes
    derived_key: bytes


# =============================================================================
# Password hashing
# =============================================================================


def hash_password(password: str) -> str:
    """Hash ``password`` with scrypt and a fresh random salt.

    Raises:
        ValueError: the password breaks a password rule (empty, longer than
            ``MAXIMUM_PASSWORD_LENGTH``, or holding a lone surrogate).
    """

    violation = _password_rule_violation(password)

    if violation is not None:
        raise ValueError(violation)

    password_bytes = _password_to_bytes(password)
    salt = secrets.token_bytes(_SALT_LENGTH_BYTES)

    derived_key = _derive_key(
        password_bytes,
        salt=salt,
        parameters=DEFAULT_SCRYPT_PARAMETERS,
        key_length=_DERIVED_KEY_LENGTH_BYTES,
    )

    fields = [
        _SCHEME_NAME,
        str(DEFAULT_SCRYPT_PARAMETERS.cost_factor),
        str(DEFAULT_SCRYPT_PARAMETERS.block_size),
        str(DEFAULT_SCRYPT_PARAMETERS.parallelism),
        _encode_base64(salt),
        _encode_base64(derived_key),
    ]

    return _FIELD_SEPARATOR.join(fields)


def verify_password(password: str, encoded: str) -> bool:
    """Return whether ``password`` matches the stored ``encoded`` hash.

    A password that breaks a password rule returns ``False`` without any
    scrypt work: ``hash_password`` never stores such a password, so it
    cannot match.

    Raises:
        InvalidPasswordHashError: ``encoded`` is malformed or out of bounds.
    """

    # Decode first: a broken stored hash is reported whatever the password is,
    # and every bound is enforced before scrypt allocates or computes anything.
    decoded_hash = _decode_password_hash(encoded)

    # Cheap rejection: no scrypt work for input that can never match.
    if _password_rule_violation(password) is not None:
        return False

    password_bytes = _password_to_bytes(password)

    candidate_key = _derive_key(
        password_bytes,
        salt=decoded_hash.salt,
        parameters=decoded_hash.parameters,
        key_length=len(decoded_hash.derived_key),
    )

    return hmac.compare_digest(candidate_key, decoded_hash.derived_key)


def _password_rule_violation(password: str) -> str | None:
    """Describe the first password rule ``password`` breaks, or return ``None``.

    The single definition of the password rules, shared by ``hash_password``
    (which raises) and ``verify_password`` (which returns ``False``).
    """

    if not password:
        return "Password must not be empty."

    # Checked before anything scans the text, so a huge input costs O(1).
    if len(password) > MAXIMUM_PASSWORD_LENGTH:
        return (
            f"Password is too long: {len(password)} characters "
            f"(the maximum is {MAXIMUM_PASSWORD_LENGTH})."
        )

    if any(_is_surrogate(character) for character in password):
        return "Password contains a lone surrogate code point and cannot be encoded as UTF-8."

    return None


def _is_surrogate(character: str) -> bool:
    """Whether ``character`` is a UTF-16 surrogate code point (U+D800-U+DFFF)."""

    return 0xD800 <= ord(character) <= 0xDFFF


def _password_to_bytes(password: str) -> bytes:
    """Return the NFKC-normalised UTF-8 bytes of a password that obeys the rules."""

    normalised_password = unicodedata.normalize("NFKC", password)

    return normalised_password.encode("utf-8")


def _derive_key(
    password_bytes: bytes,
    *,
    salt: bytes,
    parameters: ScryptParameters,
    key_length: int,
) -> bytes:
    """Run scrypt with an explicit memory cap (see "Memory cap" above)."""

    return hashlib.scrypt(
        password_bytes,
        salt=salt,
        n=parameters.cost_factor,
        r=parameters.block_size,
        p=parameters.parallelism,
        maxmem=_MAXMEM_BYTES,
        dklen=key_length,
    )


# =============================================================================
# Stored hash decoding and validation
# =============================================================================


def _decode_password_hash(encoded: str) -> _DecodedPasswordHash:
    """Parse ``encoded`` and enforce every format rule and bound."""

    fields = encoded.split(_FIELD_SEPARATOR)

    if len(fields) != _FIELD_COUNT:
        raise InvalidPasswordHashError(
            f"Password hash must have {_FIELD_COUNT} '{_FIELD_SEPARATOR}'-separated fields, "
            f"got {len(fields)}."
        )

    scheme, cost_text, block_size_text, parallelism_text, salt_text, key_text = fields

    if scheme != _SCHEME_NAME:
        raise InvalidPasswordHashError(
            f"Unsupported password hash scheme {scheme!r} (expected {_SCHEME_NAME!r})."
        )

    parameters = ScryptParameters(
        cost_factor=_parse_decimal_field(cost_text, field_name="n"),
        block_size=_parse_decimal_field(block_size_text, field_name="r"),
        parallelism=_parse_decimal_field(parallelism_text, field_name="p"),
    )
    _check_parameter_bounds(parameters)

    salt = _decode_base64_field(
        salt_text,
        field_name="salt",
        minimum_length=_MINIMUM_SALT_LENGTH_BYTES,
        maximum_length=_MAXIMUM_SALT_LENGTH_BYTES,
    )
    derived_key = _decode_base64_field(
        key_text,
        field_name="derived key",
        minimum_length=_MINIMUM_DERIVED_KEY_LENGTH_BYTES,
        maximum_length=_MAXIMUM_DERIVED_KEY_LENGTH_BYTES,
    )

    return _DecodedPasswordHash(parameters=parameters, salt=salt, derived_key=derived_key)


def _parse_decimal_field(field_text: str, *, field_name: str) -> int:
    """Parse a plain ASCII decimal integer (no sign, spaces or leading zeros)."""

    if _DECIMAL_FIELD_PATTERN.fullmatch(field_text) is None:
        raise InvalidPasswordHashError(
            f"Password hash parameter {field_name} must be a positive decimal integer "
            f"of at most 10 digits without leading zeros, got {field_text!r}."
        )

    return int(field_text)


def _check_parameter_bounds(parameters: ScryptParameters) -> None:
    """Reject parameters that are invalid for scrypt or too costly to run."""

    cost_factor = parameters.cost_factor
    block_size = parameters.block_size
    parallelism = parameters.parallelism

    # -- Validity (RFC 7914) ---------------------------------------------------

    is_power_of_two = (cost_factor & (cost_factor - 1)) == 0

    if cost_factor < 2 or not is_power_of_two:
        raise InvalidPasswordHashError(
            f"Password hash parameter n must be a power of two of at least 2, got {cost_factor}."
        )

    if not 1 <= block_size <= _MAXIMUM_BLOCK_SIZE:
        raise InvalidPasswordHashError(
            f"Password hash parameter r must be between 1 and {_MAXIMUM_BLOCK_SIZE}, "
            f"got {block_size}."
        )

    if not 1 <= parallelism <= _MAXIMUM_PARALLELISM:
        raise InvalidPasswordHashError(
            f"Password hash parameter p must be between 1 and {_MAXIMUM_PARALLELISM}, "
            f"got {parallelism}."
        )

    if cost_factor >= 2 ** (16 * block_size):
        raise InvalidPasswordHashError(
            f"Password hash parameter n={cost_factor} is too large for r={block_size} "
            "(RFC 7914 requires n < 2**(16*r))."
        )

    # -- Cost ceilings (denial-of-service protection) ----------------------------

    memory_bytes = 128 * cost_factor * block_size

    if memory_bytes > _MAXIMUM_SCRYPT_MEMORY_BYTES:
        raise InvalidPasswordHashError(
            f"Password hash parameters need {memory_bytes} bytes of memory "
            f"(the maximum is {_MAXIMUM_SCRYPT_MEMORY_BYTES})."
        )

    work = cost_factor * block_size * parallelism

    if work > _MAXIMUM_SCRYPT_WORK:
        raise InvalidPasswordHashError(
            f"Password hash parameters need n*r*p = {work} work "
            f"(the maximum is {_MAXIMUM_SCRYPT_WORK})."
        )


def _decode_base64_field(
    field_text: str,
    *,
    field_name: str,
    minimum_length: int,
    maximum_length: int,
) -> bytes:
    """Decode a canonical, padded, standard-alphabet base64 field of bounded length."""

    # ``validate=True`` rejects characters outside the alphabet instead of
    # silently skipping them. Both binascii.Error (bad padding or alphabet)
    # and the ValueError for non-ASCII text are ValueError subclasses.
    try:
        decoded = base64.b64decode(field_text, validate=True)

    except ValueError as decode_error:
        raise InvalidPasswordHashError(
            f"Password hash {field_name} is not valid base64."
        ) from decode_error

    # The decoder ignores the unused low bits of the last character, so
    # several spellings decode to the same bytes; accept only the canonical one.
    if _encode_base64(decoded) != field_text:
        raise InvalidPasswordHashError(f"Password hash {field_name} is not canonical base64.")

    if not minimum_length <= len(decoded) <= maximum_length:
        raise InvalidPasswordHashError(
            f"Password hash {field_name} must be {minimum_length} to {maximum_length} bytes, "
            f"got {len(decoded)}."
        )

    return decoded


def _encode_base64(raw_bytes: bytes) -> str:
    """Standard-alphabet base64 with padding, as text."""

    return base64.b64encode(raw_bytes).decode("ascii")


# =============================================================================
# API keys and constant-time comparison
# =============================================================================


def generate_api_key() -> str:
    """Return a new URL-safe API key carrying 256 bits of entropy."""

    return secrets.token_urlsafe(_API_KEY_ENTROPY_BYTES)


def constant_time_equals(a: str, b: str) -> bool:
    """Compare two secrets in time independent of where they first differ.

    Never raises: ``surrogatepass`` encodes lone surrogates one-to-one.
    """

    first_bytes = a.encode("utf-8", errors="surrogatepass")
    second_bytes = b.encode("utf-8", errors="surrogatepass")

    return hmac.compare_digest(first_bytes, second_bytes)


# =============================================================================
# Command-line entry point
# =============================================================================


def main() -> int:
    """Prompt for a password twice and print its hash; return the exit status."""

    password = _join_surrogate_pairs(getpass.getpass("Password: "))
    confirmation = _join_surrogate_pairs(getpass.getpass("Confirm password: "))

    if not constant_time_equals(password, confirmation):
        print("error: the two passwords do not match.", file=sys.stderr)
        return 1

    try:
        encoded = hash_password(password)

    except ValueError as password_error:
        print(f"error: {password_error}", file=sys.stderr)
        return 1

    print(encoded)
    return 0


def _join_surrogate_pairs(text: str) -> str:
    """Turn UTF-16 surrogate pairs into the code points they encode.

    Windows ``getpass`` reads the console with ``msvcrt.getwch``, which yields
    UTF-16 code units, so a typed emoji arrives as a high and a low surrogate.
    Round-tripping through UTF-16 joins every valid pair; ``surrogatepass``
    lets a lone surrogate through unchanged, so the password rules can
    reject it with a clear message. Text without surrogates is unchanged.
    """

    utf16_bytes = text.encode("utf-16-le", errors="surrogatepass")

    return utf16_bytes.decode("utf-16-le", errors="surrogatepass")


if __name__ == "__main__":
    raise SystemExit(main())
