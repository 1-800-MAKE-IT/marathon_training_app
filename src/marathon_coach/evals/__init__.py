"""Offline evaluation CLI: an LLM-as-judge pipeline built with LangGraph.

Layer contract
--------------
* May import: ``marathon_coach.utils``, ``marathon_coach.backend``, the standard
  library and third-party packages.
* Must never be imported by any other layer. Deleting this package, its tests
  and its ``[project.scripts]`` entry must leave the rest of the project
  working; ``tests/architecture/test_import_boundaries.py`` enforces this.

The CLI (``marathon-evals``) runs golden datasets through the real backend
``ChatService`` in-process, scores each case deterministically and with an LLM
judge, and reports aggregate quality and operational metrics.

See ``docs/architecture.md`` section 5.5 for the normative contracts.
"""
