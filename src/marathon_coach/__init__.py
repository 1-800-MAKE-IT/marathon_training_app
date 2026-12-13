"""Evidence-based marathon coach.

Package contract
----------------
``marathon_coach`` is the single import package of the ``marathon-coach``
distribution. It is split into strictly layered sub-packages; the full contracts
live in ``docs/architecture.md``:

* ``marathon_coach.utils``    generic, app-agnostic helpers and shared boundary
                              data types. Imports nothing from the other layers.
* ``marathon_coach.backend``  FastAPI service, LangGraph agents, retrieval,
                              guardrails and storage. Imports ``utils`` only.
* ``marathon_coach.frontend`` Streamlit UI. Talks to the backend over HTTP only;
                              imports ``utils`` only.
* ``marathon_coach.evals``    deletable ``click`` CLI running an LLM-as-judge
                              pipeline. Imports ``utils`` and ``backend``; nothing
                              imports it.
* ``marathon_coach.launcher`` deployment composition root that starts the backend
                              inside the Streamlit process. Only the root
                              ``streamlit_app.py`` imports it.

These rules are enforced by ``tests/architecture/test_import_boundaries.py``.
This module itself deliberately exports nothing but the package version.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("marathon-coach")
except PackageNotFoundError:  # pragma: no cover - only when running from a raw checkout
    __version__ = "0.0.0+unknown"

__all__ = ["__version__"]
