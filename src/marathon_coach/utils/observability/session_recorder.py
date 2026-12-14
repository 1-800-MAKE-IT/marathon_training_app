"""Write a metrics snapshot to a per-session JSONL file at session start and end.

The user asked for token usage, tool-failure rate and request metrics to be
written to a configurable location at the start and the end of every session
(one process run of the backend). The backend's composition root builds one
``MetricsSessionRecorder`` next to the process-wide ``MetricsRegistry``, calls
``start()`` when the FastAPI app starts and ``end()`` when it shuts down. In
embedded mode uvicorn runs in a daemon thread that may never see a clean
shutdown, so ``start()`` also registers an ``atexit`` fallback that calls
``end()`` when the interpreter exits.

Writer model: one file per session, one writer per file
--------------------------------------------------------
Every session writes its own file, so concurrent sessions (uvicorn workers,
the evals CLI next to the app, an embedded and a standalone backend sharing
one configured directory) never write to the same file. One shared file
would need cross-process locking: on Windows, appends from several handles
are a seek-to-end followed by a write, which is not atomic, and concurrent
writers were measured corrupting and losing lines. The file is created with
*exclusive* creation (``open(path, "x")``), so the operating system itself
enforces one writer per file: a second recorder for the same session fails
loudly instead of interleaving lines.

Contract
--------
``SessionEvent``
    ``Literal["session_start", "session_end"]``.

``MetricsSessionRecord`` (``StrictModel``: frozen, unknown keys rejected)
    One line of a session file.

    ``event``         a ``SessionEvent``.
    ``session_id``    non-empty; the registry's ``session_id``.
    ``recorded_at``   timezone-aware ``datetime`` when the line was written
                      (from the injected wall clock).
    ``snapshot``      the registry's ``MetricsSnapshot`` at that moment.

    Every line parses back with
    ``MetricsSessionRecord.model_validate_json(line)``.

``MetricsRecorderError``
    Raised by ``start()`` when the session file cannot be created and
    written: the directory cannot be created, the file already exists
    (another recorder for this session, or a leftover file), or the write
    fails. The message names the path and the ``OSError`` is chained as
    ``__cause__``. An unwritable metrics location is a misconfiguration, so
    the backend should fail at startup rather than run without the metrics
    the user asked for.

``MetricsSessionRecorder(registry, output_directory, wall_clock=utc_now)``
    ``registry``          the ``MetricsRegistry`` whose snapshots are written.
    ``output_directory``  the directory holding one file per session. It is
                          made absolute once, at construction, so a later
                          change of the working directory cannot send
                          ``session_end`` to a different place.
    ``wall_clock``        a ``utils.clock.Clock`` stamping ``recorded_at``.

    ``output_path`` (read-only property)
        The absolute path of this session's file, fixed at construction:
        ``<output_directory>/metrics-<started_at>-<session_id>.jsonl``, where
        ``<started_at>`` is the registry's ``started_at`` converted to UTC
        and written as ``YYYYMMDDTHHMMSSZ``. Sorting the file names therefore
        sorts sessions chronologically (sessions started within the same
        second are ordered by their random session id).

    The recorder moves through three states: not started, started, ended.

    ``start() -> None``
        Not started: creates ``output_directory`` (with its parents), creates
        ``output_path`` exclusively, writes one ``session_start`` record,
        registers ``self.end`` with ``atexit`` and becomes started. Raises
        ``MetricsRecorderError`` (and stays not started, with nothing
        registered) on any ``OSError``. If the file was created before the
        write failed, it stays on disk, so a retried ``start()`` for this
        session fails too: the session's file is never shared or truncated.
        In any other state ``start()`` does nothing: a second ``start()`` is
        a no-op, and so is a ``start()`` after ``end()`` (a session is never
        reopened).

    ``end() -> None``
        Started: becomes ended, unregisters the ``atexit`` hook, and appends
        one ``session_end`` record with the final snapshot to
        ``output_path``. In any other state it does nothing, so ``end()``
        before ``start()`` writes nothing and repeated calls write exactly
        one ``session_end``. It is best-effort: it runs at shutdown, where
        nobody can act on an exception, so an ``OSError`` while writing is
        logged as a warning and never raised. The write is attempted once; a
        failed ``end()`` is not retried at exit. When ``end()`` returns, the
        record has been written (or the attempt has failed), even when
        another thread called it first: a concurrent caller waits for that
        write.

Line format
-----------
Each record is ``record.model_dump_json()`` followed by ``"\\n"`` (never
``"\\r\\n"``, on every platform), UTF-8 encoded, written with one ``write``
and one ``flush``. The file is opened for each record and closed again; it is
not held open between records (an open handle would block deletion on
Windows).

Thread safety
-------------
FastAPI's shutdown and ``atexit`` (and any thread) may call ``end()`` at the
same time. One lock serialises ``start()`` and ``end()``; the state check,
the state change and the write all happen under it, so exactly one
``session_end`` line is ever written. Across recorders and processes, the
exclusive file creation above keeps every file single-writer.

Limits of the ``atexit`` fallback
---------------------------------
``atexit`` runs on a normal interpreter exit (including ``sys.exit`` and an
unhandled exception in the main thread). It does not run when the process is
killed by a signal it does not handle (``SIGKILL``, a hard crash) or exits
through ``os._exit``. Such a session's file has a ``session_start`` line
without a matching ``session_end``.

What this module deliberately does not do
-----------------------------------------
* It does not prune old session files.
* It does not write periodic snapshots; ``GET /v1/metrics`` serves live data.
* It does not ``fsync``: a crash of the whole machine may lose the last line.
"""

import atexit
import enum
import logging
import threading
from datetime import UTC
from pathlib import Path
from typing import Literal

from pydantic import AwareDatetime, Field

from marathon_coach.utils.clock import Clock, utc_now
from marathon_coach.utils.observability.metrics import MetricsRegistry
from marathon_coach.utils.schemas.base import StrictModel
from marathon_coach.utils.schemas.system import MetricsSnapshot

_logger = logging.getLogger(__name__)

# =============================================================================
# Record schema
# =============================================================================

type SessionEvent = Literal["session_start", "session_end"]


class MetricsSessionRecord(StrictModel):
    """One JSONL line: a metrics snapshot taken at session start or end."""

    event: SessionEvent
    session_id: str = Field(min_length=1)
    recorded_at: AwareDatetime
    snapshot: MetricsSnapshot


# =============================================================================
# Errors
# =============================================================================


class MetricsRecorderError(Exception):
    """The session file could not be created and written; the OSError is chained."""


# =============================================================================
# Session file naming
# =============================================================================

# Fixed-width, so lexicographic order of file names is chronological order.
_FILE_NAME_TIMESTAMP_FORMAT = "%Y%m%dT%H%M%SZ"


def _session_file_name(registry: MetricsRegistry) -> str:
    """``metrics-<UTC start>-<session_id>.jsonl`` for the registry's session."""

    started_at_utc = registry.started_at.astimezone(UTC)
    timestamp = started_at_utc.strftime(_FILE_NAME_TIMESTAMP_FORMAT)

    return f"metrics-{timestamp}-{registry.session_id}.jsonl"


# =============================================================================
# Recorder
# =============================================================================


class _RecorderState(enum.Enum):
    """Lifecycle of a recorder; it only ever moves forward."""

    NOT_STARTED = enum.auto()
    STARTED = enum.auto()
    ENDED = enum.auto()


type _FileMode = Literal["x", "a"]


class MetricsSessionRecorder:
    """Writes ``session_start`` / ``session_end`` snapshots to this session's own file."""

    def __init__(
        self,
        registry: MetricsRegistry,
        output_directory: Path,
        wall_clock: Clock = utc_now,
    ) -> None:
        self._registry = registry
        self._wall_clock = wall_clock

        # Made absolute now: a later chdir must not move where session_end goes.
        self._output_path = output_directory.absolute() / _session_file_name(registry)

        # ----- Guarded by _lock -----
        self._lock = threading.Lock()
        self._state = _RecorderState.NOT_STARTED

    @property
    def output_path(self) -> Path:
        """The absolute path of this session's JSONL file."""

        return self._output_path

    # -------------------------------------------------------------------------
    # Lifecycle
    # -------------------------------------------------------------------------

    def start(self) -> None:
        """Create this session's file with ``session_start`` and register the ``atexit`` hook.

        Raises:
            MetricsRecorderError: the directory or the file cannot be created
                (including: the file already exists) or written.
        """

        with self._lock:
            if self._state is not _RecorderState.NOT_STARTED:
                return

            try:
                self._output_path.parent.mkdir(parents=True, exist_ok=True)

                # "x": exclusive creation. The OS refuses an existing file, so
                # no two writers ever share one session file.
                self._write_record("session_start", file_mode="x")

            except OSError as write_error:
                raise MetricsRecorderError(
                    f"Cannot create the session metrics file {self._output_path}: {write_error}"
                ) from write_error

            # Registered only after the first record is on disk, so a failed
            # start leaves no hook behind.
            atexit.register(self.end)
            self._state = _RecorderState.STARTED

    def end(self) -> None:
        """Append ``session_end`` with the final snapshot (once, best-effort)."""

        with self._lock:
            if self._state is not _RecorderState.STARTED:
                return

            # Change state before writing: a failed write is not retried, and
            # every later call (including the atexit hook) is a no-op.
            self._state = _RecorderState.ENDED
            atexit.unregister(self.end)

            try:
                self._write_record("session_end", file_mode="a")

            except OSError as write_error:
                _logger.warning(
                    "Could not write the session_end metrics record to %s: %s",
                    self._output_path,
                    write_error,
                )

    # -------------------------------------------------------------------------
    # Writing
    # -------------------------------------------------------------------------

    def _write_record(self, event: SessionEvent, file_mode: _FileMode) -> None:
        """Write one record as a single UTF-8 JSON line; must hold ``_lock``.

        ``file_mode`` is ``"x"`` (create exclusively) for the first record and
        ``"a"`` (append) for the last.

        Raises:
            OSError: the file cannot be opened (for ``"x"``: it already
                exists) or written.
        """

        record = MetricsSessionRecord(
            event=event,
            session_id=self._registry.session_id,
            recorded_at=self._wall_clock(),
            snapshot=self._registry.snapshot(),
        )

        line = record.model_dump_json() + "\n"

        # newline="\n": never translate to "\r\n" on Windows.
        with self._output_path.open(file_mode, encoding="utf-8", newline="\n") as output_file:
            output_file.write(line)
            output_file.flush()
