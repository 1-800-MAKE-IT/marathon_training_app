"""Unit tests for ``marathon_coach.utils.observability.logging_setup``.

What is verified
----------------
``LoggingConfig``
    Defaults (including the quieted HTTP/SDK loggers); rejection of invalid
    values (unknown level, non-positive ``max_bytes``, ``backup_count`` below
    1, unknown keys); ``file_name`` accepted only as a bare file name (no
    separators, no drive, not empty, ``.`` or ``..``).

``configure_logging``
    * installs exactly one console handler on the root logger, carrying the
      request-id filter, and sets the root level;
    * an equal config keeps the installed handler objects (and re-applies the
      levels), unless those handlers were detached meanwhile, in which case
      it installs afresh; a changed config replaces (and closes) the old
      handlers while keeping the handler count stable;
    * never drops a record logged by another thread while it swaps handlers
      (a thread logging in a tight loop across 50 real swaps loses nothing);
    * keeps the new handlers when closing an old one fails, and reports the
      failure as a warning;
    * leaves the new handlers registered under their names after the old
      ones are closed (``logging.getHandlerByName``);
    * is thread-safe: 16 threads released together by a barrier leave exactly
      one console handler (run with a 1 microsecond GIL switch interval, which
      makes the unlocked race show up reliably; see the test's comment);
    * is atomic: when the file handler cannot be built (the directory path is
      a file, or the log file path is a directory) it raises
      ``LoggingSetupError`` and leaves the previous handlers attached and
      working;
    * never removes handlers it did not install (a foreign handler and
      pytest's ``caplog`` handler both survive and keep receiving records);
    * creates the log file at configure time (not lazily), writing UTF-8
      into ``log_directory`` (created on demand), with the configured
      rotation settings; rotation keeps the file within ``max_bytes``;
    * applies ``logger_levels``.

Output format
    * every JSON line is *strict* JSON (parsed with ``NaN``/``Infinity``
      literals rejected);
    * a plain record has exactly the core keys ``timestamp`` (ISO-8601 UTC,
      millisecond precision), ``level``, ``logger``, ``message`` and
      ``request_id``;
    * ``exception`` and ``stack`` appear only for records carrying them;
    * extras are included; non-serialisable values become ``repr``;
      non-finite floats, also nested, become ``"nan"``/``"inf"``/``"-inf"``;
      circular values and values whose ``__repr__`` raises still produce a
      line;
    * extras with reserved names (``exception``, ``stack``, ``level`` ...)
      never appear in the output;
    * the plain-text format shows the request id.

Request-id correlation
    Binding and resetting restore previous values, copied contexts are
    isolated, and concurrent asyncio tasks each log their own id.

Test isolation
--------------
Every test that configures logging goes through the ``logging_harness``
fixture. The harness records each handler that ``configure_logging``
installed (by diffing the root handlers around the call, using only public
behaviour) and, on teardown, detaches and closes them and restores the root
level and every logger level, so no state leaks between tests. Snapshotting
and restoring the whole handler list is deliberately avoided: pytest swaps
its own capture handlers between test phases, so a blanket restore would
corrupt pytest's state.
"""

import asyncio
import contextvars
import json
import logging
import re
import sys
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from marathon_coach.utils.observability.logging_setup import (
    LoggingConfig,
    LoggingSetupError,
    RequestIdFilter,
    bind_request_id,
    configure_logging,
    request_id_context,
    reset_request_id,
)

TEST_LOGGER_NAME = "tests.logging_setup"

CORE_FIELDS = frozenset({"timestamp", "level", "logger", "message", "request_id"})

# ISO-8601, UTC offset written as +00:00, exactly three fractional digits.
MILLISECOND_UTC_TIMESTAMP = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}\+00:00$")

# The number in a plain-text line logged as "record <number>".
RECORD_NUMBER = re.compile(r"record (\d+)$", re.MULTILINE)

# Names configure_logging gives its handlers (documented in the module contract).
CONSOLE_HANDLER_NAME = "marathon_coach.console"
FILE_HANDLER_NAME = "marathon_coach.file"

# =============================================================================
# Fixtures and helpers
# =============================================================================


@dataclass
class LoggingHarness:
    """Runs logging setup and remembers every handler it installed on the root."""

    installed_handlers: list[logging.Handler] = field(default_factory=list)

    def track(self, action: Callable[[], None]) -> list[logging.Handler]:
        """Run ``action`` and return (and remember) the handlers it added to the root."""

        root_logger = logging.getLogger()
        handlers_before = list(root_logger.handlers)

        action()

        new_handlers = [
            handler for handler in root_logger.handlers if handler not in handlers_before
        ]
        self.installed_handlers.extend(new_handlers)

        return new_handlers

    def configure(self, config: LoggingConfig) -> list[logging.Handler]:
        """Call ``configure_logging`` and return the handlers this call added."""

        return self.track(lambda: configure_logging(config))


def snapshot_logger_levels() -> dict[str, int]:
    """Return the level of every logger that currently exists."""

    return {
        logger_name: logger.level
        for logger_name, logger in logging.Logger.manager.loggerDict.items()
        if isinstance(logger, logging.Logger)
    }


def restore_logger_levels(original_levels: dict[str, int]) -> None:
    """Restore saved levels; loggers created since the snapshot go back to NOTSET."""

    for logger_name, logger in logging.Logger.manager.loggerDict.items():
        if isinstance(logger, logging.Logger):
            logger.setLevel(original_levels.get(logger_name, logging.NOTSET))


@pytest.fixture
def logging_harness() -> Iterator[LoggingHarness]:
    root_logger = logging.getLogger()
    original_root_level = root_logger.level
    original_logger_levels = snapshot_logger_levels()

    harness = LoggingHarness()

    yield harness

    for handler in harness.installed_handlers:
        root_logger.removeHandler(handler)
        handler.close()

    root_logger.setLevel(original_root_level)
    restore_logger_levels(original_logger_levels)


def reject_non_standard_constant(constant: str) -> object:
    """``json.loads`` hook: fail on ``NaN``/``Infinity``, which strict JSON forbids."""

    raise AssertionError(f"log line is not strict JSON: contains {constant}")


def parse_json_lines(text: str) -> list[dict[str, Any]]:
    """Parse every non-empty line of ``text`` as a strict JSON object."""

    return [
        json.loads(line, parse_constant=reject_non_standard_constant)
        for line in text.splitlines()
        if line.strip()
    ]


def lines_from_test_logger(text: str) -> list[dict[str, Any]]:
    """JSON records emitted by this module's test logger only."""

    return [record for record in parse_json_lines(text) if record["logger"] == TEST_LOGGER_NAME]


class UnrepresentableValue:
    """An extra whose ``__repr__`` raises, as a buggy caller object might."""

    def __repr__(self) -> str:
        raise RuntimeError("broken __repr__")


# =============================================================================
# LoggingConfig
# =============================================================================


def test_logging_config_defaults() -> None:
    config = LoggingConfig()

    assert config.level == "INFO"
    assert config.json_format is False
    assert config.log_directory is None
    assert config.file_name == "app.log"
    assert config.max_bytes == 5_000_000
    assert config.backup_count == 3
    assert config.logger_levels == {
        "httpx": "WARNING",
        "httpcore": "WARNING",
        "openai": "WARNING",
    }


@pytest.mark.parametrize(
    "invalid_values",
    [
        {"level": "VERBOSE"},
        {"max_bytes": 0},
        {"backup_count": 0},
        {"backup_count": -1},
        {"logger_levels": {"httpx": "LOUD"}},
        {"unknown_option": True},
    ],
)
def test_logging_config_rejects_invalid_values(invalid_values: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        LoggingConfig.model_validate(invalid_values)


@pytest.mark.parametrize(
    "invalid_file_name",
    [
        "",
        "   ",
        ".",
        "..",
        "logs/app.log",
        "logs\\app.log",
        "/var/log/app.log",
        "C:/elsewhere.log",
        "C:app.log",
        "C:",
    ],
)
def test_logging_config_rejects_file_name_that_is_not_bare(invalid_file_name: str) -> None:
    with pytest.raises(ValidationError, match="file_name"):
        LoggingConfig.model_validate({"file_name": invalid_file_name})


@pytest.mark.parametrize("valid_file_name", ["coach.log", "app.2026-12-13.log", "no_extension"])
def test_logging_config_accepts_bare_file_names(valid_file_name: str) -> None:
    assert LoggingConfig(file_name=valid_file_name).file_name == valid_file_name


# =============================================================================
# configure_logging: handlers, levels, idempotency
# =============================================================================


def test_configure_installs_console_handler_with_request_id_filter(
    logging_harness: LoggingHarness,
) -> None:
    new_handlers = logging_harness.configure(LoggingConfig(level="DEBUG"))

    assert len(new_handlers) == 1

    console_handler = new_handlers[0]
    assert isinstance(console_handler, logging.StreamHandler)
    assert console_handler.stream is sys.stderr
    assert any(
        isinstance(handler_filter, RequestIdFilter) for handler_filter in console_handler.filters
    )
    assert logging.getLogger().level == logging.DEBUG


def test_repeating_an_equal_config_keeps_the_installed_handlers(
    logging_harness: LoggingHarness, tmp_path: Path
) -> None:
    root_logger = logging.getLogger()

    first_handlers = logging_harness.configure(LoggingConfig(log_directory=tmp_path))
    handlers_after_first_call = list(root_logger.handlers)

    # A distinct but equal config instance, as a Streamlit rerun would build.
    added_by_repeat = logging_harness.configure(LoggingConfig(log_directory=tmp_path))

    assert added_by_repeat == []
    assert root_logger.handlers == handlers_after_first_call
    assert all(handler in root_logger.handlers for handler in first_handlers)


def test_repeating_an_equal_config_reapplies_levels(logging_harness: LoggingHarness) -> None:
    config = LoggingConfig(level="WARNING")
    logging_harness.configure(config)

    logging.getLogger().setLevel(logging.DEBUG)
    logging.getLogger("httpx").setLevel(logging.DEBUG)

    logging_harness.configure(config)

    assert logging.getLogger().level == logging.WARNING
    assert logging.getLogger("httpx").level == logging.WARNING


def test_equal_config_is_installed_afresh_after_its_handlers_were_detached(
    logging_harness: LoggingHarness,
) -> None:
    config = LoggingConfig()
    [first_console_handler] = logging_harness.configure(config)

    # Simulate someone else (a harness, logging.config.dictConfig) detaching it.
    logging.getLogger().removeHandler(first_console_handler)

    reinstalled_handlers = logging_harness.configure(config)

    assert len(reinstalled_handlers) == 1
    assert reinstalled_handlers[0] is not first_console_handler


def test_changed_config_replaces_handlers_and_keeps_count_stable(
    logging_harness: LoggingHarness, tmp_path: Path
) -> None:
    root_logger = logging.getLogger()

    first_handlers = logging_harness.configure(LoggingConfig(log_directory=tmp_path))
    handler_count_after_first_call = len(root_logger.handlers)

    logging_harness.configure(LoggingConfig(log_directory=tmp_path, json_format=True))
    logging_harness.configure(LoggingConfig(log_directory=tmp_path))

    assert len(root_logger.handlers) == handler_count_after_first_call
    assert not any(handler in root_logger.handlers for handler in first_handlers)


def test_reconfiguring_never_drops_records_logged_by_another_thread(
    logging_harness: LoggingHarness, tmp_path: Path
) -> None:
    # Two configs differing only in an inert setting: every call is a real
    # swap, yet both write identical plain-text lines to the same file.
    alternating_configs = (
        LoggingConfig(log_directory=tmp_path, max_bytes=50_000_000),
        LoggingConfig(log_directory=tmp_path, max_bytes=50_000_001),
    )
    swap_count = 50
    logger = logging.getLogger(TEST_LOGGER_NAME)

    logging_started = threading.Event()
    stop_logging = threading.Event()
    sent_count = 0

    def log_until_stopped() -> None:
        nonlocal sent_count

        while not stop_logging.is_set():
            logger.info("record %d", sent_count)
            sent_count += 1

            if sent_count == 1:
                logging_started.set()

    logging_harness.configure(alternating_configs[0])

    logging_thread = threading.Thread(target=log_until_stopped, daemon=True)
    logging_thread.start()

    try:
        assert logging_started.wait(timeout=10)

        for swap_index in range(1, swap_count + 1):
            logging_harness.configure(alternating_configs[swap_index % 2])

    finally:
        stop_logging.set()
        logging_thread.join(timeout=10)

    # Duplicates are allowed (a record may reach the old and the new handler
    # during the overlap); a missing number is a dropped record.
    log_text = "".join(path.read_text(encoding="utf-8") for path in tmp_path.glob("app.log*"))
    written_numbers = {int(number) for number in RECORD_NUMBER.findall(log_text)}
    dropped_numbers = set(range(sent_count)) - written_numbers

    assert not dropped_numbers, f"{len(dropped_numbers)} of {sent_count} records were dropped"


def test_failure_closing_an_old_handler_keeps_the_new_handlers(
    logging_harness: LoggingHarness,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Fixture order matters: monkeypatch is torn down (restoring close) before
    # logging_harness closes the handlers it tracked.
    root_logger = logging.getLogger()
    [old_console_handler] = logging_harness.configure(LoggingConfig())
    original_close = old_console_handler.close

    def close_with_full_disk() -> None:
        original_close()
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(old_console_handler, "close", close_with_full_disk)

    new_handlers = logging_harness.configure(LoggingConfig(json_format=True))

    assert len(new_handlers) == 1
    assert new_handlers[0] in root_logger.handlers
    assert old_console_handler not in root_logger.handlers
    assert logging.getHandlerByName(CONSOLE_HANDLER_NAME) is new_handlers[0]

    [close_warning] = [
        record
        for record in caplog.records
        if record.getMessage().startswith("Could not close replaced log handler")
    ]
    assert close_warning.levelno == logging.WARNING
    assert close_warning.exc_info is not None
    assert isinstance(close_warning.exc_info[1], OSError)


def test_new_handlers_stay_registered_by_name_after_old_ones_close(
    logging_harness: LoggingHarness, tmp_path: Path
) -> None:
    logging_harness.configure(LoggingConfig(log_directory=tmp_path))
    new_handlers = logging_harness.configure(LoggingConfig(log_directory=tmp_path, level="DEBUG"))

    new_file_handler = next(
        handler for handler in new_handlers if isinstance(handler, RotatingFileHandler)
    )
    new_console_handler = next(
        handler for handler in new_handlers if not isinstance(handler, RotatingFileHandler)
    )

    assert logging.getHandlerByName(CONSOLE_HANDLER_NAME) is new_console_handler
    assert logging.getHandlerByName(FILE_HANDLER_NAME) is new_file_handler


def test_reconfiguring_without_directory_removes_and_closes_file_handler(
    logging_harness: LoggingHarness, tmp_path: Path
) -> None:
    root_logger = logging.getLogger()

    first_handlers = logging_harness.configure(LoggingConfig(log_directory=tmp_path))
    file_handler = next(
        handler for handler in first_handlers if isinstance(handler, RotatingFileHandler)
    )
    handler_count_with_file = len(root_logger.handlers)

    logging_harness.configure(LoggingConfig())

    assert len(root_logger.handlers) == handler_count_with_file - 1
    assert file_handler not in root_logger.handlers

    # A closed FileHandler drops its stream, releasing the file.
    assert file_handler.stream is None


def test_concurrent_configuration_installs_exactly_one_console_handler(
    logging_harness: LoggingHarness,
) -> None:
    thread_count = 16
    round_count = 3

    # Neighbouring threads alternate between two configs, so (with the lock)
    # most calls perform a real swap instead of the unchanged-config shortcut.
    alternating_configs = (LoggingConfig(), LoggingConfig(json_format=True))

    def configure_from_many_threads_at_once() -> None:
        start_barrier = threading.Barrier(thread_count)

        def configure_when_all_threads_are_ready(thread_index: int) -> None:
            start_barrier.wait(timeout=10)
            configure_logging(alternating_configs[thread_index % 2])

        with ThreadPoolExecutor(max_workers=thread_count) as executor:
            futures = [
                executor.submit(configure_when_all_threads_are_ready, thread_index)
                for thread_index in range(thread_count)
            ]

            # result() re-raises any exception from a worker thread.
            for future in futures:
                future.result()

    # With the default 5 ms GIL switch interval the unlocked race almost never
    # shows (measured: 0 of 50 trials). At 1 microsecond it shows in about 49
    # of 50 trials without the lock, so three rounds make the test reliable.
    original_switch_interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)

    try:
        for _round in range(round_count):
            logging_harness.track(configure_from_many_threads_at_once)

            # The config has no log directory, so the only handler of ours that
            # may remain attached is a single console handler.
            our_handlers_on_root = [
                handler
                for handler in logging.getLogger().handlers
                if handler in logging_harness.installed_handlers
            ]
            assert len(our_handlers_on_root) == 1
            assert isinstance(our_handlers_on_root[0], logging.StreamHandler)

    finally:
        sys.setswitchinterval(original_switch_interval)


@pytest.mark.parametrize("obstacle", ["directory_path_is_a_file", "log_file_path_is_a_directory"])
def test_failed_reconfiguration_keeps_previous_handlers(
    logging_harness: LoggingHarness, tmp_path: Path, obstacle: str
) -> None:
    root_logger = logging.getLogger()
    working_directory = tmp_path / "logs"
    logging_harness.configure(LoggingConfig(log_directory=working_directory, json_format=True))
    handlers_before_failure = list(root_logger.handlers)

    blocked_directory = tmp_path / "blocked"

    if obstacle == "directory_path_is_a_file":
        # A regular file where the log directory should be: mkdir fails.
        blocked_directory.write_text("occupied", encoding="utf-8")
    else:
        # A directory where the log file should be: opening it fails. This only
        # fails at configure time because the file is opened eagerly.
        (blocked_directory / "app.log").mkdir(parents=True)

    with pytest.raises(LoggingSetupError, match="blocked") as error_info:
        logging_harness.configure(LoggingConfig(log_directory=blocked_directory))

    assert isinstance(error_info.value.__cause__, OSError)
    assert root_logger.handlers == handlers_before_failure

    # The previous file handler is still open and still receives records.
    logging.getLogger(TEST_LOGGER_NAME).info("after the failed reconfiguration")
    records = lines_from_test_logger((working_directory / "app.log").read_text(encoding="utf-8"))
    assert [record["message"] for record in records] == ["after the failed reconfiguration"]


def test_foreign_handlers_survive_reconfiguration(
    logging_harness: LoggingHarness, caplog: pytest.LogCaptureFixture
) -> None:
    root_logger = logging.getLogger()
    foreign_handler = logging.NullHandler()
    root_logger.addHandler(foreign_handler)

    try:
        logging_harness.configure(LoggingConfig())
        logging_harness.configure(LoggingConfig(json_format=True))

        assert foreign_handler in root_logger.handlers
        assert caplog.handler in root_logger.handlers

        logging.getLogger(TEST_LOGGER_NAME).warning("still captured")
        assert "still captured" in caplog.messages

    finally:
        root_logger.removeHandler(foreign_handler)


def test_logger_levels_are_applied(logging_harness: LoggingHarness) -> None:
    logging_harness.configure(LoggingConfig(logger_levels={"noisy.library": "ERROR"}))

    assert logging.getLogger("noisy.library").level == logging.ERROR


def test_default_config_quiets_http_loggers(logging_harness: LoggingHarness) -> None:
    logging_harness.configure(LoggingConfig())

    for logger_name in ("httpx", "httpcore", "openai"):
        assert logging.getLogger(logger_name).level == logging.WARNING


def test_file_handler_writes_into_created_log_directory(
    logging_harness: LoggingHarness, tmp_path: Path
) -> None:
    log_directory = tmp_path / "runtime" / "logs"
    config = LoggingConfig(
        log_directory=log_directory,
        file_name="coach.log",
        json_format=True,
        max_bytes=1_000,
        backup_count=2,
    )

    new_handlers = logging_harness.configure(config)
    logging.getLogger(TEST_LOGGER_NAME).info("written to disk")

    file_handler = next(
        handler for handler in new_handlers if isinstance(handler, RotatingFileHandler)
    )
    assert file_handler.maxBytes == 1_000
    assert file_handler.backupCount == 2

    log_file = log_directory / "coach.log"
    records = lines_from_test_logger(log_file.read_text(encoding="utf-8"))
    assert [record["message"] for record in records] == ["written to disk"]


def test_log_file_is_created_at_configure_time(
    logging_harness: LoggingHarness, tmp_path: Path
) -> None:
    logging_harness.configure(LoggingConfig(log_directory=tmp_path))

    # Nothing has been logged yet: the file exists because it is opened eagerly.
    assert (tmp_path / "app.log").is_file()


def test_rotation_keeps_the_log_file_within_max_bytes(
    logging_harness: LoggingHarness, tmp_path: Path
) -> None:
    logging_harness.configure(LoggingConfig(log_directory=tmp_path, max_bytes=500, backup_count=1))

    for line_number in range(50):
        logging.getLogger(TEST_LOGGER_NAME).info("line %d", line_number)

    assert (tmp_path / "app.log").stat().st_size <= 500
    assert (tmp_path / "app.log.1").is_file()
    assert not (tmp_path / "app.log.2").exists()


def test_file_handler_round_trips_non_ascii_text_as_utf8(
    logging_harness: LoggingHarness, tmp_path: Path
) -> None:
    message = "5:30/km \u2014 caf\u00e9 \u2713 \u6771\u4eac"
    logging_harness.configure(LoggingConfig(log_directory=tmp_path, json_format=False))

    logging.getLogger(TEST_LOGGER_NAME).info(message)

    log_text = (tmp_path / "app.log").read_text(encoding="utf-8")
    assert log_text.rstrip("\n").endswith(f"{TEST_LOGGER_NAME}: {message}")


# =============================================================================
# Output format
# =============================================================================


def test_json_output_contains_exactly_the_core_fields(
    logging_harness: LoggingHarness, capsys: pytest.CaptureFixture[str]
) -> None:
    logging_harness.configure(LoggingConfig(json_format=True))

    token = bind_request_id("req-123")
    try:
        logging.getLogger(TEST_LOGGER_NAME).info("plan for %s", "sunday")
    finally:
        reset_request_id(token)

    [record] = lines_from_test_logger(capsys.readouterr().err)

    assert set(record) == CORE_FIELDS
    assert record["level"] == "INFO"
    assert record["logger"] == TEST_LOGGER_NAME
    assert record["message"] == "plan for sunday"
    assert record["request_id"] == "req-123"

    assert MILLISECOND_UTC_TIMESTAMP.match(record["timestamp"])
    timestamp = datetime.fromisoformat(record["timestamp"])
    assert abs(datetime.now(UTC) - timestamp) < timedelta(minutes=1)


def test_json_output_uses_dash_when_no_request_id_is_bound(
    logging_harness: LoggingHarness, capsys: pytest.CaptureFixture[str]
) -> None:
    logging_harness.configure(LoggingConfig(json_format=True))

    logging.getLogger(TEST_LOGGER_NAME).info("outside any request")

    [record] = lines_from_test_logger(capsys.readouterr().err)
    assert record["request_id"] == "-"


def test_json_output_includes_extras(
    logging_harness: LoggingHarness, capsys: pytest.CaptureFixture[str]
) -> None:
    logging_harness.configure(LoggingConfig(json_format=True))
    not_serialisable = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)

    logging.getLogger(TEST_LOGGER_NAME).info(
        "with extras",
        extra={
            "user_count": 3,
            "tags": ["long_run", "taper"],
            "recorded_at": not_serialisable,
        },
    )

    [record] = lines_from_test_logger(capsys.readouterr().err)

    assert set(record) == CORE_FIELDS | {"user_count", "tags", "recorded_at"}
    assert record["user_count"] == 3
    assert record["tags"] == ["long_run", "taper"]
    assert record["recorded_at"] == repr(not_serialisable)


def test_json_output_drops_extras_with_reserved_names(
    logging_harness: LoggingHarness, capsys: pytest.CaptureFixture[str]
) -> None:
    logging_harness.configure(LoggingConfig(json_format=True))

    logging.getLogger(TEST_LOGGER_NAME).info(
        "spoof attempt",
        extra={
            "exception": "Traceback (most recent call last): fake",
            "stack": "fake stack",
            "timestamp": "1970-01-01T00:00:00",
            "level": "CRITICAL",
            "logger": "someone.else",
            "request_id": "spoofed",
            "kept": True,
        },
    )

    [record] = lines_from_test_logger(capsys.readouterr().err)

    assert set(record) == CORE_FIELDS | {"kept"}
    assert record["level"] == "INFO"
    assert record["logger"] == TEST_LOGGER_NAME
    assert record["request_id"] == "-"
    assert MILLISECOND_UTC_TIMESTAMP.match(record["timestamp"])


def test_json_output_writes_non_finite_floats_as_strings(
    logging_harness: LoggingHarness, capsys: pytest.CaptureFixture[str]
) -> None:
    logging_harness.configure(LoggingConfig(json_format=True))

    logging.getLogger(TEST_LOGGER_NAME).info(
        "pace after a zero-distance run",
        extra={
            "pace": float("nan"),
            "best": float("inf"),
            "worst": float("-inf"),
            "splits": [300.5, float("nan")],
            "summary": {"fastest": float("-inf"), "laps": (float("inf"), 2)},
        },
    )

    # parse_json_lines rejects NaN/Infinity literals, so parsing proves the
    # line is strict JSON.
    [record] = lines_from_test_logger(capsys.readouterr().err)

    assert record["pace"] == "nan"
    assert record["best"] == "inf"
    assert record["worst"] == "-inf"
    assert record["splits"] == [300.5, "nan"]
    assert record["summary"] == {"fastest": "-inf", "laps": ["inf", 2]}


def test_json_output_survives_circular_and_unrepresentable_extras(
    logging_harness: LoggingHarness, capsys: pytest.CaptureFixture[str]
) -> None:
    logging_harness.configure(LoggingConfig(json_format=True))
    circular: list[object] = [1]
    circular.append(circular)
    unrepresentable = UnrepresentableValue()

    logging.getLogger(TEST_LOGGER_NAME).info(
        "awkward extras", extra={"circular": circular, "broken": unrepresentable}
    )

    [record] = lines_from_test_logger(capsys.readouterr().err)

    assert record["message"] == "awkward extras"
    assert record["circular"] == repr(circular)
    assert record["broken"] == object.__repr__(unrepresentable)


def test_json_output_serialises_exception(
    logging_harness: LoggingHarness, capsys: pytest.CaptureFixture[str]
) -> None:
    logging_harness.configure(LoggingConfig(json_format=True))

    try:
        raise ValueError("pace must be positive")
    except ValueError:
        logging.getLogger(TEST_LOGGER_NAME).exception("calculation failed")

    [record] = lines_from_test_logger(capsys.readouterr().err)

    assert set(record) == CORE_FIELDS | {"exception"}
    assert record["level"] == "ERROR"
    assert record["message"] == "calculation failed"
    assert "Traceback" in record["exception"]
    assert "ValueError: pace must be positive" in record["exception"]


def test_json_output_includes_stack_when_requested(
    logging_harness: LoggingHarness, capsys: pytest.CaptureFixture[str]
) -> None:
    logging_harness.configure(LoggingConfig(json_format=True))

    logging.getLogger(TEST_LOGGER_NAME).info("where am I", stack_info=True)

    [record] = lines_from_test_logger(capsys.readouterr().err)

    assert set(record) == CORE_FIELDS | {"stack"}
    assert record["stack"].startswith("Stack (most recent call last):")
    assert "test_json_output_includes_stack_when_requested" in record["stack"]


def test_plain_text_output_shows_request_id(
    logging_harness: LoggingHarness, capsys: pytest.CaptureFixture[str]
) -> None:
    logging_harness.configure(LoggingConfig(json_format=False))

    token = bind_request_id("req-42")
    try:
        logging.getLogger(TEST_LOGGER_NAME).warning("human readable")
    finally:
        reset_request_id(token)

    output_lines = [
        line for line in capsys.readouterr().err.splitlines() if TEST_LOGGER_NAME in line
    ]

    assert len(output_lines) == 1
    assert "WARNING" in output_lines[0]
    assert "[req-42]" in output_lines[0]
    assert output_lines[0].endswith(f"{TEST_LOGGER_NAME}: human readable")


# =============================================================================
# Request-id correlation
# =============================================================================


def test_reset_restores_the_previous_request_id() -> None:
    assert request_id_context.get() is None

    outer_token = bind_request_id("outer")
    inner_token = bind_request_id("inner")
    assert request_id_context.get() == "inner"

    reset_request_id(inner_token)
    assert request_id_context.get() == "outer"

    reset_request_id(outer_token)
    assert request_id_context.get() is None


def test_request_id_bound_in_a_copied_context_does_not_leak() -> None:
    def bind_inside_context() -> str | None:
        bind_request_id("inside")
        return request_id_context.get()

    value_inside = contextvars.copy_context().run(bind_inside_context)

    assert value_inside == "inside"
    assert request_id_context.get() is None


def test_concurrent_tasks_log_their_own_request_ids(
    logging_harness: LoggingHarness, capsys: pytest.CaptureFixture[str]
) -> None:
    logging_harness.configure(LoggingConfig(json_format=True))
    logger = logging.getLogger(TEST_LOGGER_NAME)

    async def handle_request(request_id: str) -> None:
        token = bind_request_id(request_id)
        try:
            # Yield to the event loop so the two tasks interleave.
            await asyncio.sleep(0)
            logger.info("handled %s", request_id)
        finally:
            reset_request_id(token)

    async def serve_two_requests() -> None:
        await asyncio.gather(handle_request("req-a"), handle_request("req-b"))

    asyncio.run(serve_two_requests())

    records = lines_from_test_logger(capsys.readouterr().err)
    request_id_by_message = {record["message"]: record["request_id"] for record in records}

    assert request_id_by_message == {"handled req-a": "req-a", "handled req-b": "req-b"}
    assert request_id_context.get() is None
