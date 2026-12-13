"""Shared boundary contracts: pydantic models exchanged between layers.

Package contract
----------------
These models are the *only* types that cross the frontend <-> backend HTTP
boundary and the backend <-> evals boundary. Because both sides import them
from here, neither side needs to import the other.

Modules
-------
* ``base``      ``StrictModel`` base configuration and shared constrained types
                (``UserId``, ``ThreadId``, ``OptionalText``).
* ``usage``     ``TokenUsage``.
* ``chat``      chat request/response, citations, guardrail flags, transcripts.
* ``training``  logged training performances.
* ``system``    health, metrics snapshots and error bodies.

Rules for every model in this package
-------------------------------------
* Inherit ``StrictModel``: unknown fields are rejected, fields cannot be
  reassigned, and surrounding whitespace is stripped from strings.
* Declare sequences as ``tuple[X, ...]`` so instances cannot be mutated into an
  invalid state; mapping fields stay shallow and are read-only by convention.
* Use ``OptionalText`` for optional free text so "absent" is always ``None``.
* Validate every invariant at construction time so that an instance that exists
  is an instance that is valid.
* Contain data only: no I/O, no behaviour beyond small derived values.

Nothing is re-exported here; import from the specific module.
"""
