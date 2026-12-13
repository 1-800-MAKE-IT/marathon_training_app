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

Planned (built on a later day of the refactor, see ``docs/architecture.md``):

* ``metrics``           ``MetricsRegistry``: thread-safe, in-memory counters for
                        requests, latency, LLM calls, token usage, tool calls
                        and guardrail triggers, exposed as a ``MetricsSnapshot``.
* ``callbacks``         ``MetricsCallbackHandler``: a LangChain callback handler
                        that feeds token usage and tool calls into a registry.
* ``session_recorder``  ``MetricsSessionRecorder``: appends ``session_start`` /
                        ``session_end`` metric snapshots to a JSONL file.
"""
