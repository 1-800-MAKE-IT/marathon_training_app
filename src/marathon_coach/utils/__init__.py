"""Generic, app-agnostic utilities shared by every other layer.

Layer contract
--------------
* May import: the standard library and third-party packages.
* Must never import: ``marathon_coach.backend``, ``marathon_coach.frontend``,
  ``marathon_coach.evals`` or ``marathon_coach.launcher``.

What belongs here
-----------------
Code that would be equally useful in a different application, plus the shared
boundary data types that let the frontend, backend and evals agree on contracts
without importing each other:

* ``schemas``        pydantic models exchanged across layer boundaries.
* ``config_loading`` YAML -> validated pydantic config with deep-merged overrides.
* ``prompts``        Jinja prompt library (frontmatter templates) and prompt
                     versioning.
* ``observability``  logging setup, metrics registry, LangChain callback handler
                     and metrics session recorder.
* ``security``, ``text``, ``clock``  small, dependency-free helpers.

Sub-modules are imported explicitly by consumers; this package re-exports
nothing so that import costs stay proportional to use.
"""
