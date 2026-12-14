"""Observability helpers shared by the backend API, the frontend and the evals CLI.

Package contract
----------------
Everything here is generic (no application imports) and process-local. Each
module is imported explicitly by its consumers; this package re-exports
nothing, so importing one helper never pulls in the dependencies of another
(for example, logging setup must not import LangChain).

Modules
-------
* ``logging_setup``     Structured stdlib logging. ``LoggingConfig`` (pydantic)
                        describes the desired setup; ``configure_logging``
                        installs a console handler and an optional rotating
                        file handler on the root logger, idempotently, with a
                        JSON or plain-text formatter. A ``ContextVar`` carries
                        the current request id (``bind_request_id`` /
                        ``reset_request_id``) and a logging filter stamps it on
                        every record, so all log lines of one request can be
                        correlated.
* ``metrics``           ``MetricsRegistry``: thread-safe, in-memory counters for
                        requests, latency (nearest-rank p50/p95 over a bounded
                        window), LLM calls, token usage, tool calls and
                        failures, and guardrail triggers, exposed as a
                        consistent ``MetricsSnapshot``; ``session_id`` and
                        ``started_at`` identify the session. Injected clocks: a
                        monotonic one for uptime, a wall clock for
                        ``started_at``. No LangChain import.
* ``callbacks``         ``MetricsCallbackHandler``: a LangChain callback handler
                        that feeds LLM calls with their token usage, tool
                        calls and tool failures (raised errors *and* handled
                        errors returned as ``ToolMessage(status="error")``)
                        into a registry, and keeps its own per-request
                        ``usage``. The only module here that imports LangChain.
* ``session_recorder``  ``MetricsSessionRecorder``: writes a ``session_start``
                        and a ``session_end`` ``MetricsSessionRecord`` (one JSON
                        line each) to its own session file,
                        ``<output_directory>/metrics-<UTC start>-<session_id>.jsonl``,
                        created exclusively so every file has exactly one
                        writer. ``start()`` fails loudly with
                        ``MetricsRecorderError``; ``end()`` is idempotent,
                        thread-safe and best-effort, and also runs from an
                        ``atexit`` fallback.
"""
