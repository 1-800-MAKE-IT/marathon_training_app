"""Streamlit frontend.

Layer contract
--------------
* May import: ``marathon_coach.utils``, the standard library, third-party packages.
* Must never import: ``marathon_coach.backend``, ``marathon_coach.evals`` or
  ``marathon_coach.launcher``.

The frontend talks to the backend exclusively over HTTP through
``frontend.api_client.BackendClient``, exchanging the shared models defined in
``marathon_coach.utils.schemas``. It owns authentication of people, page
layout and presentation; it owns no business logic.

See ``docs/architecture.md`` section 5.3 for the normative contracts.
"""
