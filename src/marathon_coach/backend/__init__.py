"""Backend service: FastAPI API, LangGraph agents, retrieval, guardrails, storage.

Layer contract
--------------
* May import: ``marathon_coach.utils``, the standard library, third-party packages.
* Must never import: ``marathon_coach.frontend``, ``marathon_coach.evals`` or
  ``marathon_coach.launcher``.

Responsibilities
----------------
* ``settings`` / ``config.yaml``  typed configuration and secrets loading.
* ``prompts/``                    Jinja prompt templates owned by the backend.
* ``corpus``                      curated research corpus: models, builder, chunking.
* ``retrieval``                   knowledge base over an in-memory vector store.
* ``guardrails``                  input and output screening.
* ``training``                    pace maths and the training-log repository.
* ``agents``                      research subagent, coach tools, coach graph.
* ``services``                    request orchestration (``ChatService``).
* ``container``                   composition root; the only place that builds
                                  concrete dependencies.
* ``api``                         FastAPI app factory and routes.

See ``docs/architecture.md`` section 5.2 for the normative contracts.
"""
