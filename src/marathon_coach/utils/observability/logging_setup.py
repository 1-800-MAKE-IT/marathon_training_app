"""Structured stdlib logging with request-id correlation.

The backend API, the frontend and the evals CLI all log through the standard
``logging`` module. This module configures the *root* logger, so every logger
that propagates to the root (``marathon_coach.*``, ``httpx``, LangChain ...)
shares the same handlers and format, and it stamps the id of the request being
served on every record so all lines of one request can be found together.
Loggers that do not propagate are not covered; see the uvicorn note below.

Contract
--------
``LogLevel``
    ``Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]``.

``LoggingConfig`` (``StrictModel``: frozen, unknown keys rejected)
    ``level``          root logger level (default ``"INFO"``).
    ``json_format``    ``True``: one JSON object per line (production);
                       ``False``: human-readable text (development).
    ``log_directory``  when set, also log to ``<log_directory>/<file_name>``
                       through a size-based rotating file handler; the
                       directory is created if needed. ``None``: console only.
    ``file_name``      a bare file name: not empty, not ``.`` or ``..``, no
                       ``/`` or ``\\`` separators (on any platform) and no
                       drive such as ``C:``. This guarantees the log file stays
                       inside ``log_directory``.
    ``max_bytes``      rotate the log file before it would exceed this size
                       (> 0).
    ``backup_count``   rotated files to keep (>= 1). Zero is rejected:
                       CPython's ``RotatingFileHandler`` never rotates when
                       ``backupCount`` is 0, so the file would grow without
                       bound. Disk use is at most about
                       ``max_bytes * (backup_count + 1)``.
    ``logger_levels``  per-logger level overrides, applied after the root
                       level. Defaults quiet ``httpx``, ``httpcore`` and
                       ``openai`` to ``WARNING`` because they log every HTTP
                       request at ``INFO``.

``request_id_context: ContextVar[str | None]``
    The id of the request being handled in the current context, or ``None``.
    Because it is a ``ContextVar``, each asyncio task and each thread started
    with a copied context sees its own value, so concurrent requests never
    mix up their ids.

``bind_request_id(request_id) -> Token`` / ``reset_request_id(token)``
    Set the current request id and restore the previous value. Callers (for
    example API middleware) bind at the start of a request and reset with the
    returned token in a ``finally`` block.

``RequestIdFilter``
    A ``logging.Filter`` that never drops records; it sets
    ``record.request_id`` to the current request id, or ``"-"`` when none is
    bound. ``configure_logging`` attaches it to every handler it installs.
    (Handler-level, not logger-level: filters on the root logger are skipped
    for records propagated from child loggers.)

``JsonFormatter``
    A ``logging.Formatter`` that renders each record as one line of strict
    JSON (RFC 8259: no ``NaN``/``Infinity`` literals) with these core fields:

    * ``timestamp``   ISO-8601, UTC, millisecond precision;
    * ``level``, ``logger``, ``message`` (arguments interpolated),
      ``request_id``;
    * ``exception``   formatted traceback, only when the record carries
      exception info;
    * ``stack``       formatted stack, only when ``stack_info=True`` was passed.

    Every other field passed via ``logger.info(..., extra={...})`` is added
    as a top-level key, with these rules:

    * an extra whose name is reserved (a core field above, or a standard
      ``LogRecord`` attribute) is *dropped*, so nothing can spoof a core field
      (for example a fake ``exception`` on a record without one);
    * non-finite floats (``nan``, ``inf``, ``-inf``), also inside nested
      lists, tuples and dicts, are written as the strings ``"nan"``,
      ``"inf"``, ``"-inf"``;
    * any other value JSON cannot encode (objects, circular structures) is
      written as its ``repr``.

    No extra value can make the formatter raise. (A message whose ``%``
    arguments do not match its format string still fails exactly as with the
    stdlib formatter: logging reports it through ``Handler.handleError``.)

``PLAIN_TEXT_FORMAT``
    The ``%``-style format used when ``json_format`` is ``False``:
    ``<time> <LEVEL> [<request_id>] <logger>: <message>``.

``LoggingSetupError``
    Raised by ``configure_logging`` when a handler cannot be built (for
    example the log directory cannot be created or the file cannot be
    opened). The message names the path; the ``OSError`` is chained. When it
    is raised the logging setup is exactly as it was before the call.

``configure_logging(config) -> None``
    Configures the root logger.

    *Unchanged config*: if ``config`` equals the config of the last
    successful call and the handlers that call installed are all still
    attached to the root, the handlers are left untouched (no churn, no file
    reopen, nothing to lose); only the levels are re-applied. So a frontend
    may call it on every Streamlit rerun at no cost. (The console handler
    keeps the ``sys.stderr`` it was created with.)

    Otherwise, in two phases:

    1. *Build*: create the console handler (writing to ``sys.stderr`` as it
       is at call time) and, when ``log_directory`` is set, the
       ``RotatingFileHandler`` (UTF-8, opened now rather than on first use,
       so an unwritable location fails here), each with the selected
       formatter and the ``RequestIdFilter``. Nothing global changes in this
       phase, so a failure raises ``LoggingSetupError`` with the previous
       handlers intact.
    2. *Swap*: attach the new handlers first, then detach the handlers a
       previous call installed (and only those: handlers installed by anyone
       else, such as pytest's ``caplog``, are left untouched) and close them,
       then give the new handlers their names, set the root level to
       ``config.level`` and apply ``logger_levels``.

    Swap trade-off: because the new handlers are attached before the old
    ones are detached, a record logged by another thread during the swap
    always reaches a handler of ours; in that brief overlap it may reach
    both and be written twice. Duplicating a line is acceptable; dropping
    one is not.

    Known Windows limitation (by design, unreachable in this application):
    while old and new file handlers overlap on the same path, Windows refuses
    to rename a file another handle holds open. So reconfiguring to a
    *different* config while other threads are logging, at the moment a
    rotation falls due, can emit a "--- Logging error ---" and lose that
    record. The application therefore configures logging exactly once per
    process from its composition root (``docs/architecture.md`` section 6),
    and repeated calls with the same config take the no-op path above.

    Closing an old handler is best-effort: it is already detached and its
    replacement attached, so a failure (for example the final flush hitting a
    full disk) is logged as a warning through the new handlers instead of
    aborting the call. The root therefore always ends with working handlers.

    Idempotent: calling it any number of times with the same config leaves
    exactly one console handler (and at most one file handler) installed.
    Thread-safe: concurrent calls (for example from parallel Streamlit
    reruns) are serialised by a module-level lock; the last call wins.
    The installed handlers are named ``marathon_coach.console`` and
    ``marathon_coach.file`` (``logging.getHandlerByName`` returns the current
    ones). Old handlers are recognised by these names, so a reloaded copy of
    this module still replaces them.

Integration note: uvicorn
-------------------------
uvicorn's default ``log_config`` attaches its own handlers to the ``uvicorn``
and ``uvicorn.access`` loggers and sets ``propagate: false`` on them, so their
records never reach the root handlers installed here: no JSON lines and no
request id. The backend and the launcher must therefore start uvicorn with
``log_config=None``, which leaves uvicorn's loggers propagating to the root.

What this module deliberately does not do
-----------------------------------------
* It does not reset the level of a logger that a previous call configured
  through ``logger_levels`` but the new config omits; such loggers keep the
  level they were given.
* It does not generate request ids or know about HTTP; binding an id is the
  caller's job (the API middleware does it per request).
* It does not configure uvicorn (see above) or capture ``warnings``.
"""

import json
import logging
import math
import sys
import threading
from contextvars import ContextVar, Token
from dataclasses import dataclass
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path, PureWindowsPath
from typing import Annotated, Literal

from pydantic import AfterValidator, Field, PositiveInt

from marathon_coach.utils.schemas.base import StrictModel

# =============================================================================
# Configuration
# =============================================================================

type LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]


def _default_logger_levels() -> dict[str, LogLevel]:
    """Quiet libraries that log every HTTP request at INFO."""

    return {
        "httpx": "WARNING",
        "httpcore": "WARNING",
        "openai": "WARNING",
    }


def _require_bare_file_name(file_name: str) -> str:
    """Accept only a plain file name, so the log file stays inside ``log_directory``."""

    if file_name in {"", ".", ".."}:
        raise ValueError("must be a file name, not empty, '.' or '..'")

    # Reject both separators on every platform, so a config behaves the same
    # on a Windows laptop and a Linux server.
    if "/" in file_name or "\\" in file_name:
        raise ValueError("must be a bare file name without path separators")

    # "C:app.log" has no separator but is drive-relative on Windows, and
    # joining it onto log_directory would discard the directory.
    if PureWindowsPath(file_name).drive:
        raise ValueError("must not start with a drive such as 'C:'")

    return file_name


class LoggingConfig(StrictModel):
    """Desired logging setup for one process; see the module docstring."""

    level: LogLevel = "INFO"
    json_format: bool = False
    log_directory: Path | None = None
    file_name: Annotated[str, AfterValidator(_require_bare_file_name)] = "app.log"
    max_bytes: PositiveInt = 5_000_000
    # At least 1: RotatingFileHandler never rotates with backupCount=0.
    backup_count: PositiveInt = 3
    logger_levels: dict[str, LogLevel] = Field(default_factory=_default_logger_levels)


# =============================================================================
# Request-id correlation
# =============================================================================

MISSING_REQUEST_ID = "-"

request_id_context: ContextVar[str | None] = ContextVar("request_id", default=None)


def bind_request_id(request_id: str) -> Token[str | None]:
    """Make ``request_id`` the current request id; return a token to undo it."""

    return request_id_context.set(request_id)


def reset_request_id(token: Token[str | None]) -> None:
    """Restore the request id that was current before the matching bind."""

    request_id_context.reset(token)


class RequestIdFilter(logging.Filter):
    """Stamp the current request id (or ``"-"``) on every record; drop nothing."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_context.get() or MISSING_REQUEST_ID
        return True


# =============================================================================
# Formatters
# =============================================================================

PLAIN_TEXT_FORMAT = "%(asctime)s %(levelname)-8s [%(request_id)s] %(name)s: %(message)s"

# Attributes every LogRecord has, derived from a blank record so the set stays
# correct across Python versions (3.12 added ``taskName``, for example).
# ``message`` and ``asctime`` are added later by ``Formatter.format``.
_STANDARD_RECORD_ATTRIBUTES = frozenset(
    vars(
        logging.LogRecord(
            name="",
            level=logging.NOTSET,
            pathname="",
            lineno=0,
            msg="",
            args=None,
            exc_info=None,
        )
    )
) | {"message", "asctime"}

_CORE_JSON_FIELDS = frozenset(
    {"timestamp", "level", "logger", "message", "request_id", "exception", "stack"}
)

# The single source of truth for "is this record attribute an extra?": any
# attribute outside this set was passed by the caller through ``extra={...}``;
# any extra whose name is inside it is dropped rather than emitted.
_RESERVED_KEYS = _STANDARD_RECORD_ATTRIBUTES | _CORE_JSON_FIELDS


class JsonFormatter(logging.Formatter):
    """Render each record as a single line of strict JSON; see the module docstring."""

    def format(self, record: logging.LogRecord) -> str:
        timestamp = datetime.fromtimestamp(record.created, tz=UTC)

        payload: dict[str, object] = {
            "timestamp": timestamp.isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            # str(): the formatter may be used on a handler without our filter,
            # where request_id could be any caller-supplied value.
            "request_id": str(getattr(record, "request_id", MISSING_REQUEST_ID)),
        }

        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)

        if record.stack_info:
            payload["stack"] = self.formatStack(record.stack_info)

        for attribute_name, attribute_value in vars(record).items():
            if attribute_name in _RESERVED_KEYS:
                continue

            payload[attribute_name] = _json_compatible(attribute_value)

        # Every value is now a str, a number, or JSON-safe after sanitising, so
        # this cannot fail; allow_nan=False guarantees strict JSON regardless.
        return json.dumps(payload, allow_nan=False)


def _json_compatible(value: object) -> object:
    """Return ``value`` made strict-JSON-safe, or its ``repr`` if that is impossible."""

    # A log line must never be lost because one extra field cannot be encoded:
    # TypeError covers unsupported objects, ValueError circular structures and
    # non-finite float keys, RecursionError absurdly deep nesting.
    try:
        sanitised_value = _replace_non_finite_floats(value, ancestor_ids=frozenset())
        json.dumps(sanitised_value, allow_nan=False)

    except (TypeError, ValueError, RecursionError):
        return _safe_repr(value)

    return sanitised_value


def _replace_non_finite_floats(value: object, ancestor_ids: frozenset[int]) -> object:
    """Copy ``value`` with every nan/inf float (at any depth) replaced by its string form.

    Raises ``ValueError`` on a circular structure (tracked through the ids of
    the containers on the current path).
    """

    # ``float`` subclasses such as numpy.float64 are covered by isinstance.
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)

    if not isinstance(value, dict | list | tuple):
        return value

    if id(value) in ancestor_ids:
        raise ValueError("circular reference")

    child_ancestor_ids = ancestor_ids | {id(value)}

    if isinstance(value, dict):
        return {
            key: _replace_non_finite_floats(item, child_ancestor_ids) for key, item in value.items()
        }

    return [_replace_non_finite_floats(item, child_ancestor_ids) for item in value]


def _safe_repr(value: object) -> str:
    """``repr(value)``, falling back to the default object repr if ``__repr__`` fails."""

    try:
        return repr(value)

    except Exception:
        # A buggy __repr__ on some caller object must not cost the log line.
        return object.__repr__(value)


def _build_formatter(json_format: bool) -> logging.Formatter:
    """Select the JSON or plain-text formatter."""

    if json_format:
        return JsonFormatter()

    return logging.Formatter(fmt=PLAIN_TEXT_FORMAT)


# =============================================================================
# Handlers
# =============================================================================


class LoggingSetupError(Exception):
    """A handler could not be built; the previous logging setup is unchanged."""


# Handlers installed by ``configure_logging`` carry one of these names. That is
# how a later call recognises (and replaces) its own handlers while leaving
# every handler installed by someone else alone.
_CONSOLE_HANDLER_NAME = "marathon_coach.console"
_FILE_HANDLER_NAME = "marathon_coach.file"
_INSTALLED_HANDLER_NAMES = frozenset({_CONSOLE_HANDLER_NAME, _FILE_HANDLER_NAME})

# Serialises configure_logging so concurrent callers cannot interleave their
# attach/detach steps and leave duplicate handlers behind.
_CONFIGURE_LOCK = threading.Lock()

_module_logger = logging.getLogger(__name__)


@dataclass
class _InstalledLogging:
    """What the last successful ``configure_logging`` call installed.

    Read and written only while holding ``_CONFIGURE_LOCK``. Used solely to
    recognise an unchanged config; old handlers are still found by name.
    """

    config: LoggingConfig | None = None
    handlers: tuple[logging.Handler, ...] = ()


_installed_logging = _InstalledLogging()


def _build_handlers(config: LoggingConfig) -> dict[str, logging.Handler]:
    """Create the (not yet named or attached) handlers, keyed by their future name.

    Raises:
        LoggingSetupError: the log directory or log file cannot be created.
    """

    handlers: dict[str, logging.Handler] = {
        _CONSOLE_HANDLER_NAME: logging.StreamHandler(sys.stderr),
    }

    if config.log_directory is not None:
        log_path = config.log_directory / config.file_name

        # The file is opened here (not lazily on first emit) so an unwritable
        # location fails now, while the previous handlers are still attached.
        try:
            config.log_directory.mkdir(parents=True, exist_ok=True)

            handlers[_FILE_HANDLER_NAME] = RotatingFileHandler(
                log_path,
                maxBytes=config.max_bytes,
                backupCount=config.backup_count,
                encoding="utf-8",
            )

        except OSError as file_error:
            raise LoggingSetupError(
                f"Cannot open log file {log_path}: {file_error}. "
                "The previous logging configuration was kept."
            ) from file_error

    return handlers


def _find_installed_handlers(root_logger: logging.Logger) -> list[logging.Handler]:
    """Return the root handlers that a previous ``configure_logging`` installed."""

    return [
        handler
        for handler in root_logger.handlers
        if handler.get_name() in _INSTALLED_HANDLER_NAMES
    ]


def _close_best_effort(handler: logging.Handler) -> None:
    """Close a replaced handler; report a failure instead of raising it."""

    # Closing releases the log file (on Windows an open handle would also
    # block rotation and deletion). By now the handler is detached and its
    # replacement attached, so a failure here (the final flush hitting a full
    # disk, say) must not abort the reconfigure and leave it half done: it is
    # reported through the new handlers instead.
    try:
        handler.close()

    except Exception:
        _module_logger.warning("Could not close replaced log handler %r", handler, exc_info=True)


def _is_already_installed(config: LoggingConfig, root_logger: logging.Logger) -> bool:
    """Whether ``config`` is the applied config and its handlers are still attached."""

    if _installed_logging.config != config:
        return False

    # Someone (a test harness, logging.config.dictConfig ...) may have
    # detached our handlers since; then the config must be installed afresh.
    return all(handler in root_logger.handlers for handler in _installed_logging.handlers)


def _apply_levels(config: LoggingConfig, root_logger: logging.Logger) -> None:
    """Set the root level and every per-logger override."""

    root_logger.setLevel(config.level)

    for logger_name, logger_level in config.logger_levels.items():
        logging.getLogger(logger_name).setLevel(logger_level)


# =============================================================================
# Public entry point
# =============================================================================


def configure_logging(config: LoggingConfig) -> None:
    """Install this module's handlers on the root logger, replacing earlier ones.

    Raises:
        LoggingSetupError: a handler could not be built; nothing was changed.
    """

    with _CONFIGURE_LOCK:
        root_logger = logging.getLogger()

        # ----- Unchanged config: keep the live handlers, re-apply levels. -----
        if _is_already_installed(config, root_logger):
            _apply_levels(config, root_logger)
            return

        # ----- Phase 1: build. May raise; no global state touched yet. -----
        new_handlers = _build_handlers(config)

        formatter = _build_formatter(config.json_format)
        request_id_filter = RequestIdFilter()

        for handler in new_handlers.values():
            handler.setFormatter(formatter)
            handler.addFilter(request_id_filter)

        # ----- Phase 2: swap. Attaching cannot fail; closing is best-effort. -----
        old_handlers = _find_installed_handlers(root_logger)

        # Attach before detaching, so a record logged by another thread
        # mid-swap always finds a handler of ours (at worst it is written
        # twice during the overlap; it is never dropped).
        for handler in new_handlers.values():
            root_logger.addHandler(handler)

        for handler in old_handlers:
            root_logger.removeHandler(handler)
            _close_best_effort(handler)

        # Name only after the old handlers are closed: closing a handler
        # unregisters its name from logging's registry, which would otherwise
        # unregister the replacement too.
        for handler_name, handler in new_handlers.items():
            handler.set_name(handler_name)

        _apply_levels(config, root_logger)

        _installed_logging.config = config
        _installed_logging.handlers = tuple(new_handlers.values())
