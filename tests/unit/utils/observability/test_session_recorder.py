"""Unit tests for ``marathon_coach.utils.observability.session_recorder``.

Every test writes real files under ``tmp_path`` and reads them back as bytes,
so the on-disk format (UTF-8, ``\\n`` line endings, one JSON object per line)
is checked exactly as a consumer would see it.

What is verified
----------------
``MetricsSessionRecord``
    Rejects an unknown event, a naive ``recorded_at``, an empty session id
    and unknown fields.

Session file
    * ``output_path`` is ``<directory>/metrics-<UTC start>-<session_id>.jsonl``
      (a ``+02:00`` start is converted to UTC), fixed at construction;
    * a relative ``output_directory`` is made absolute at construction, and
      a ``chdir`` after ``start()`` still sends ``session_end`` to the same
      file;
    * two registries in one directory get two files, each with exactly a
      start and an end line, and their names sort chronologically;
    * two recorders for the same registry: the second ``start()`` raises
      ``MetricsRecorderError`` (exclusive creation; ``FileExistsError``
      chained), registers nothing, and the first recorder's file is intact;
    * multi-process: 6 child processes started together on one directory
      leave 6 intact files.

``start()``
    * creates missing directories and writes exactly one ``session_start``
      line that parses back into ``MetricsSessionRecord``, carrying the
      registry's session id, the injected wall-clock time and the snapshot
      at that moment;
    * registers ``recorder.end`` with ``atexit``;
    * is a no-op the second time, and after ``end()``;
    * fails loudly: an unwritable location (a file where the directory
      should be, or one of its parents) raises ``MetricsRecorderError``
      chaining the ``OSError``, registers nothing and leaves the recorder
      not started, so a later ``start()`` can still succeed.

``end()``
    * appends one ``session_end`` line whose snapshot reflects the metrics
      recorded after ``start()``;
    * unregisters the ``atexit`` hook;
    * is idempotent, writes nothing before ``start()``, and writes exactly
      one line when 16 threads call it at once;
    * makes a concurrent caller wait until the write in progress is done (a
      blocking wall clock holds one ``end()`` open while another is called);
    * is best-effort: a write failure is logged as a warning and not
      raised, and the failed write is not retried.

Lines
    UTF-8 (a non-ASCII tool name survives the round trip) and ``\\n``
    terminated, never ``\\r\\n``.

``atexit`` fallback
    * calling the registered hook writes ``session_end``;
    * for real: a child Python process that starts a recorder and exits
      without calling ``end()`` (normally, through ``sys.exit`` and through
      an unhandled exception) leaves a ``session_end`` line; one that calls
      ``end()`` itself leaves exactly one.

Test isolation
--------------
An autouse fixture replaces ``atexit.register`` / ``atexit.unregister`` with
a recording fake, so no test leaves a real exit hook behind in the pytest
process. The subprocess tests use the real ``atexit`` of the child process.
"""

import atexit
import logging
import subprocess
import sys
import textwrap
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

from marathon_coach.utils.observability.metrics import MetricsRegistry
from marathon_coach.utils.observability.session_recorder import (
    MetricsRecorderError,
    MetricsSessionRecord,
    MetricsSessionRecorder,
)
from marathon_coach.utils.schemas.usage import TokenUsage

RECORDER_LOGGER_NAME = "marathon_coach.utils.observability.session_recorder"

SESSION_START_TIME = datetime(2026, 12, 14, 9, 0, tzinfo=UTC)
SESSION_END_TIME = datetime(2026, 12, 14, 10, 0, tzinfo=UTC)

# =============================================================================
# Fixtures and helpers
# =============================================================================


@dataclass
class FakeAtexit:
    """Records ``atexit`` registrations instead of installing real exit hooks."""

    registered: list[Callable[[], object]] = field(default_factory=list)
    unregister_calls: int = 0

    def register(self, function: Callable[[], object]) -> Callable[[], object]:
        self.registered.append(function)
        return function

    def unregister(self, function: Callable[[], object]) -> None:
        self.unregister_calls += 1
        self.registered = [
            registered_function
            for registered_function in self.registered
            if registered_function != function
        ]


@pytest.fixture(autouse=True)
def fake_atexit(monkeypatch: pytest.MonkeyPatch) -> FakeAtexit:
    fake = FakeAtexit()

    monkeypatch.setattr(atexit, "register", fake.register)
    monkeypatch.setattr(atexit, "unregister", fake.unregister)

    return fake


class SteppingWallClock:
    """A wall clock returning the given times in order, then repeating the last."""

    def __init__(self, times: list[datetime]) -> None:
        self._times = list(times)

    def __call__(self) -> datetime:
        if len(self._times) > 1:
            return self._times.pop(0)

        return self._times[0]


def build_recorder(
    output_directory: Path,
    wall_clock: Callable[[], datetime] | None = None,
    registry: MetricsRegistry | None = None,
) -> tuple[MetricsRegistry, MetricsSessionRecorder]:
    session_registry = registry or MetricsRegistry()
    recorder = MetricsSessionRecorder(
        registry=session_registry,
        output_directory=output_directory,
        wall_clock=wall_clock or SteppingWallClock([SESSION_START_TIME, SESSION_END_TIME]),
    )

    return session_registry, recorder


def read_lines(output_path: Path) -> list[str]:
    """Read the file as bytes and check the line format before splitting."""

    raw_bytes = output_path.read_bytes()

    assert b"\r\n" not in raw_bytes
    assert raw_bytes.endswith(b"\n")

    return raw_bytes.decode("utf-8").splitlines()


def read_records(output_path: Path) -> list[MetricsSessionRecord]:
    return [MetricsSessionRecord.model_validate_json(line) for line in read_lines(output_path)]


def events_of(output_path: Path) -> list[str]:
    return [record.event for record in read_records(output_path)]


def warning_messages(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == RECORDER_LOGGER_NAME and record.levelno == logging.WARNING
    ]


@pytest.fixture
def tiny_switch_interval() -> Iterator[None]:
    """Switch threads every microsecond so unlocked races actually happen."""

    previous_interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)

    yield

    sys.setswitchinterval(previous_interval)


# =============================================================================
# Record schema
# =============================================================================


def valid_record_fields() -> dict[str, object]:
    return {
        "event": "session_start",
        "session_id": "abc123",
        "recorded_at": SESSION_START_TIME,
        "snapshot": MetricsRegistry().snapshot(),
    }


def test_a_valid_record_round_trips_through_json() -> None:
    record = MetricsSessionRecord.model_validate(valid_record_fields())

    assert MetricsSessionRecord.model_validate_json(record.model_dump_json()) == record


@pytest.mark.parametrize(
    ("field_name", "invalid_value"),
    [
        ("event", "session_paused"),
        ("recorded_at", datetime(2026, 12, 14, 9, 0)),
        ("session_id", ""),
    ],
    ids=["unknown-event", "naive-recorded-at", "empty-session-id"],
)
def test_record_rejects_invalid_fields(field_name: str, invalid_value: object) -> None:
    record_fields = valid_record_fields() | {field_name: invalid_value}

    with pytest.raises(ValidationError):
        MetricsSessionRecord.model_validate(record_fields)


def test_record_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        MetricsSessionRecord.model_validate(valid_record_fields() | {"host": "laptop"})


# =============================================================================
# Session file: naming, absolute paths, one file per session
# =============================================================================


def test_the_file_name_holds_the_utc_start_and_the_session_id(tmp_path: Path) -> None:
    plus_two_hours = timezone(timedelta(hours=2))
    registry = MetricsRegistry(
        wall_clock=lambda: datetime(2026, 12, 14, 9, 30, 5, tzinfo=plus_two_hours)
    )

    _, recorder = build_recorder(tmp_path / "metrics", registry=registry)

    expected_name = f"metrics-20261214T073005Z-{registry.session_id}.jsonl"

    assert recorder.output_path == tmp_path / "metrics" / expected_name


def test_a_relative_output_directory_is_made_absolute_at_construction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)

    _, recorder = build_recorder(Path("metrics"))

    assert recorder.output_path.is_absolute()
    assert recorder.output_path.parent == tmp_path / "metrics"


def test_a_chdir_after_start_still_writes_session_end_to_the_same_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_directory = tmp_path / "first"
    second_directory = tmp_path / "second"
    first_directory.mkdir()
    second_directory.mkdir()

    monkeypatch.chdir(first_directory)
    _, recorder = build_recorder(Path("metrics"))
    recorder.start()

    monkeypatch.chdir(second_directory)
    recorder.end()

    (session_file,) = (first_directory / "metrics").iterdir()

    assert events_of(session_file) == ["session_start", "session_end"]
    assert not (second_directory / "metrics").exists()


def test_two_registries_in_one_directory_write_two_files_in_chronological_order(
    tmp_path: Path,
) -> None:
    output_directory = tmp_path / "metrics"
    earlier_registry = MetricsRegistry(wall_clock=lambda: SESSION_START_TIME)
    later_registry = MetricsRegistry(wall_clock=lambda: SESSION_END_TIME)

    _, earlier_recorder = build_recorder(output_directory, registry=earlier_registry)
    _, later_recorder = build_recorder(output_directory, registry=later_registry)

    later_recorder.start()
    earlier_recorder.start()
    earlier_recorder.end()
    later_recorder.end()

    session_files = sorted(output_directory.iterdir())

    assert session_files == [earlier_recorder.output_path, later_recorder.output_path]

    for session_file, registry in zip(
        session_files, [earlier_registry, later_registry], strict=True
    ):
        records = read_records(session_file)

        assert [record.event for record in records] == ["session_start", "session_end"]
        assert {record.session_id for record in records} == {registry.session_id}


def test_a_second_recorder_for_the_same_session_fails_loudly(
    tmp_path: Path,
    fake_atexit: FakeAtexit,
) -> None:
    registry, first_recorder = build_recorder(tmp_path / "metrics")
    _, second_recorder = build_recorder(tmp_path / "metrics", registry=registry)

    first_recorder.start()

    with pytest.raises(MetricsRecorderError, match=registry.session_id) as raised:
        second_recorder.start()

    assert isinstance(raised.value.__cause__, FileExistsError)
    assert fake_atexit.registered == [first_recorder.end]

    # The second recorder never started, and the first one's file is intact.
    second_recorder.end()
    first_recorder.end()

    assert events_of(first_recorder.output_path) == ["session_start", "session_end"]


CHILD_PROCESS_COUNT = 6


def test_concurrent_processes_on_one_directory_leave_intact_files(tmp_path: Path) -> None:
    output_directory = tmp_path / "shared"

    children = [
        subprocess.Popen(
            [sys.executable, "-c", CHILD_SCRIPT, str(output_directory), "normal_exit"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for _ in range(CHILD_PROCESS_COUNT)
    ]

    for child in children:
        _, child_stderr = child.communicate(timeout=120)
        assert child.returncode == 0, child_stderr

    session_files = sorted(output_directory.iterdir())

    assert len(session_files) == CHILD_PROCESS_COUNT

    for session_file in session_files:
        start_record, end_record = read_records(session_file)

        assert (start_record.event, end_record.event) == ("session_start", "session_end")
        assert start_record.session_id == end_record.session_id
        assert session_file.name.endswith(f"-{start_record.session_id}.jsonl")
        assert end_record.snapshot.requests_total == 1


# =============================================================================
# start()
# =============================================================================


def test_start_creates_directories_and_writes_one_session_start_line(tmp_path: Path) -> None:
    output_directory = tmp_path / "runtime" / "metrics"
    registry, recorder = build_recorder(output_directory)

    recorder.start()

    records = read_records(recorder.output_path)

    assert recorder.output_path.parent == output_directory
    assert len(records) == 1
    assert records[0].event == "session_start"
    assert records[0].session_id == registry.session_id
    assert records[0].snapshot.session_id == registry.session_id
    assert records[0].recorded_at == SESSION_START_TIME
    assert records[0].snapshot.requests_total == 0


def test_start_registers_end_as_an_atexit_hook(tmp_path: Path, fake_atexit: FakeAtexit) -> None:
    _, recorder = build_recorder(tmp_path)

    recorder.start()

    assert fake_atexit.registered == [recorder.end]


def test_a_second_start_is_a_no_op(tmp_path: Path, fake_atexit: FakeAtexit) -> None:
    _, recorder = build_recorder(tmp_path)

    recorder.start()
    recorder.start()

    assert events_of(recorder.output_path) == ["session_start"]
    assert fake_atexit.registered == [recorder.end]


def test_start_after_end_is_a_no_op(tmp_path: Path, fake_atexit: FakeAtexit) -> None:
    _, recorder = build_recorder(tmp_path)

    recorder.start()
    recorder.end()
    recorder.start()

    assert events_of(recorder.output_path) == ["session_start", "session_end"]
    assert fake_atexit.registered == []


def test_an_unwritable_parent_raises_and_leaves_the_recorder_not_started(
    tmp_path: Path,
    fake_atexit: FakeAtexit,
) -> None:
    blocking_file = tmp_path / "not_a_directory"
    blocking_file.write_text("occupied", encoding="utf-8")
    _, recorder = build_recorder(blocking_file / "metrics")

    with pytest.raises(MetricsRecorderError, match="not_a_directory") as raised:
        recorder.start()

    assert isinstance(raised.value.__cause__, OSError)
    assert fake_atexit.registered == []

    # Not started: end() writes nothing, and start() can be retried once the
    # location is fixed.
    recorder.end()
    blocking_file.unlink()
    recorder.start()

    assert events_of(recorder.output_path) == ["session_start"]
    assert fake_atexit.registered == [recorder.end]


def test_an_output_directory_that_is_a_file_raises(tmp_path: Path) -> None:
    occupied_path = tmp_path / "metrics"
    occupied_path.write_text("not a directory", encoding="utf-8")
    _, recorder = build_recorder(occupied_path)

    with pytest.raises(MetricsRecorderError) as raised:
        recorder.start()

    assert isinstance(raised.value.__cause__, OSError)


# =============================================================================
# end()
# =============================================================================


def test_end_writes_session_end_with_the_final_snapshot(tmp_path: Path) -> None:
    registry, recorder = build_recorder(tmp_path)

    recorder.start()

    registry.record_request(succeeded=True, latency_ms=120.0)
    registry.record_request(succeeded=False, latency_ms=300.0)
    registry.record_llm_call(TokenUsage(input_tokens=50, output_tokens=10, total_tokens=60))
    registry.record_tool_call("consult_research", succeeded=False)
    registry.record_guardrail("pii_redacted")

    recorder.end()

    start_record, end_record = read_records(recorder.output_path)

    assert start_record.event == "session_start"
    assert start_record.snapshot.requests_total == 0

    assert end_record.event == "session_end"
    assert end_record.session_id == registry.session_id
    assert end_record.recorded_at == SESSION_END_TIME
    assert end_record.snapshot.requests_total == 2
    assert end_record.snapshot.requests_failed == 1
    assert end_record.snapshot.token_usage.total_tokens == 60
    assert end_record.snapshot.tool_failure_rate == 1.0
    assert end_record.snapshot.guardrail_triggers == {"pii_redacted": 1}
    assert end_record.snapshot.latency_ms_p95 == 300.0


def test_end_unregisters_the_atexit_hook(tmp_path: Path, fake_atexit: FakeAtexit) -> None:
    _, recorder = build_recorder(tmp_path)

    recorder.start()
    recorder.end()

    assert fake_atexit.registered == []
    assert fake_atexit.unregister_calls == 1


def test_end_is_idempotent(tmp_path: Path) -> None:
    _, recorder = build_recorder(tmp_path)

    recorder.start()
    recorder.end()
    recorder.end()
    recorder.end()

    assert events_of(recorder.output_path) == ["session_start", "session_end"]


def test_end_before_start_writes_nothing(tmp_path: Path, fake_atexit: FakeAtexit) -> None:
    _, recorder = build_recorder(tmp_path / "metrics")

    recorder.end()

    assert not (tmp_path / "metrics").exists()
    assert fake_atexit.unregister_calls == 0


@pytest.mark.usefixtures("tiny_switch_interval")
def test_concurrent_end_calls_write_exactly_one_line(tmp_path: Path) -> None:
    _, recorder = build_recorder(tmp_path)
    recorder.start()

    thread_count = 16
    barrier = threading.Barrier(thread_count)

    def end_together() -> None:
        barrier.wait()
        recorder.end()

    threads = [threading.Thread(target=end_together) for _ in range(thread_count)]

    for thread in threads:
        thread.start()

    for thread in threads:
        thread.join()

    assert events_of(recorder.output_path) == ["session_start", "session_end"]


class BlockingWallClock:
    """A wall clock that, once armed, blocks (inside ``end()``) until released."""

    def __init__(self) -> None:
        self.armed = False
        self.entered = threading.Event()
        self.release = threading.Event()

    def __call__(self) -> datetime:
        if self.armed:
            self.entered.set()
            self.release.wait(timeout=10)

        return SESSION_END_TIME


def test_a_concurrent_end_waits_until_the_write_in_progress_is_done(tmp_path: Path) -> None:
    clock = BlockingWallClock()
    _, recorder = build_recorder(tmp_path, wall_clock=clock)
    recorder.start()

    clock.armed = True
    first_end = threading.Thread(target=recorder.end)
    first_end.start()
    assert clock.entered.wait(timeout=10)

    second_end_returned = threading.Event()

    def second_end_then_signal() -> None:
        recorder.end()
        second_end_returned.set()

    second_end = threading.Thread(target=second_end_then_signal)
    second_end.start()

    try:
        # The first end() is mid-write; the second must not return before it.
        assert not second_end_returned.wait(timeout=0.2)

    finally:
        clock.release.set()
        first_end.join()
        second_end.join()

    assert events_of(recorder.output_path) == ["session_start", "session_end"]


def test_an_end_write_failure_is_logged_and_not_raised(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    fake_atexit: FakeAtexit,
) -> None:
    caplog.set_level(logging.WARNING)
    _, recorder = build_recorder(tmp_path)
    recorder.start()

    # Replace the file with a directory of the same name: appending now fails.
    recorder.output_path.unlink()
    recorder.output_path.mkdir()

    recorder.end()
    recorder.end()

    messages = warning_messages(caplog)

    assert len(messages) == 1
    assert "session_end" in messages[0]
    assert str(recorder.output_path) in messages[0]
    assert fake_atexit.registered == []


# =============================================================================
# Line format
# =============================================================================


def test_lines_are_utf8_and_lf_terminated(tmp_path: Path) -> None:
    registry, recorder = build_recorder(tmp_path)

    recorder.start()
    registry.record_tool_call("café_lookup", succeeded=True)
    recorder.end()

    raw_bytes = recorder.output_path.read_bytes()

    assert raw_bytes.count(b"\n") == 2
    assert b"\r" not in raw_bytes
    assert "café_lookup".encode() in raw_bytes

    end_record = read_records(recorder.output_path)[1]

    assert end_record.snapshot.per_tool["café_lookup"].calls == 1


# =============================================================================
# atexit fallback
# =============================================================================


def test_the_registered_atexit_hook_writes_session_end(
    tmp_path: Path,
    fake_atexit: FakeAtexit,
) -> None:
    _, recorder = build_recorder(tmp_path)
    recorder.start()

    (exit_hook,) = fake_atexit.registered
    exit_hook()

    assert events_of(recorder.output_path) == ["session_start", "session_end"]
    assert fake_atexit.registered == []


CHILD_SCRIPT = textwrap.dedent(
    """
    import sys
    from pathlib import Path

    from marathon_coach.utils.observability.metrics import MetricsRegistry
    from marathon_coach.utils.observability.session_recorder import MetricsSessionRecorder

    output_directory = Path(sys.argv[1])
    exit_mode = sys.argv[2]

    registry = MetricsRegistry()
    recorder = MetricsSessionRecorder(registry=registry, output_directory=output_directory)
    recorder.start()
    registry.record_request(succeeded=True, latency_ms=42.0)

    if exit_mode == "explicit_end":
        recorder.end()
    elif exit_mode == "sys_exit":
        sys.exit(3)
    elif exit_mode == "unhandled_exception":
        raise RuntimeError("crash in the main thread")
    """
)


def run_child(output_directory: Path, exit_mode: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", CHILD_SCRIPT, str(output_directory), exit_mode],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


@pytest.mark.parametrize(
    ("exit_mode", "expected_return_code"),
    [("normal_exit", 0), ("sys_exit", 3), ("unhandled_exception", 1)],
)
def test_a_real_process_that_never_calls_end_still_writes_session_end(
    tmp_path: Path,
    exit_mode: str,
    expected_return_code: int,
) -> None:
    output_directory = tmp_path / "child"

    completed = run_child(output_directory, exit_mode)

    assert completed.returncode == expected_return_code, completed.stderr

    (session_file,) = output_directory.iterdir()
    start_record, end_record = read_records(session_file)

    assert start_record.event == "session_start"
    assert end_record.event == "session_end"
    assert end_record.session_id == start_record.session_id
    assert end_record.snapshot.requests_total == 1
    assert end_record.recorded_at - start_record.recorded_at < timedelta(minutes=5)


def test_a_real_process_that_calls_end_writes_exactly_one_session_end(tmp_path: Path) -> None:
    output_directory = tmp_path / "child"

    completed = run_child(output_directory, "explicit_end")

    assert completed.returncode == 0, completed.stderr

    (session_file,) = output_directory.iterdir()

    assert events_of(session_file) == ["session_start", "session_end"]
    # The exit hook was unregistered, so nothing was logged at exit either.
    assert completed.stderr == ""
