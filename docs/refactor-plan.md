# Refactor plan: from PoC to production-ready agentic RAG coach

| | |
|---|---|
| Started | 2026-12-13 |
| Target finish | 2026-12-19 (7 working days, 3–5 commits per day) |
| Branch | `dev` (the default branch), pushed daily |
| Contracts | [`architecture.md`](architecture.md) is normative |

---

## 1. Goal

Turn the scrappy Streamlit PoC into a **lean but production-ready** evidence-based marathon
coach:

- A FastAPI backend behind a Streamlit frontend. The two talk over HTTP and are both
  deployable on Streamlit Community Cloud's free tier.
- **Multi-agent agentic RAG.** A ReAct coach agent with a few tools, one of which delegates
  to a ReAct research subagent (recursion limit 10). The subagent searches until it can
  answer or can justify that nothing relevant exists.
- A full LangGraph stack:
  - an explicit `StateGraph` with guardrail nodes;
  - `create_agent` ReAct agents;
  - an `InMemorySaver` checkpointer for short-term memory;
  - runtime context for dependency injection;
  - `langgraph.json` for LangGraph Studio.
- Modular Jinja prompts with frontmatter (CLAUDE.md / SKILL.md style), versioned
  automatically on every commit.
- Packaged YAML configs, typed with pydantic.
- Layered guardrails, including prompt-injection defences.
- Structured logging, plus metrics recorded at session start and end.
- A separate, deletable `evals` CLI (`click`) running an LLM-as-judge LangGraph pipeline.
- Unit, integration and e2e tests, CI, and thorough docs.

"Lean" means: few dependencies, few features, but every feature implemented cleanly with
validation at every boundary.

---

## 2. Baseline audit (what exists on 2026-12-13)

| Area | Finding | Consequence |
|---|---|---|
| Structure | Streamlit pages call LangChain/Chroma directly; no backend layer | UI and logic are inseparable and untestable |
| RAG | `generate_data_store()` re-embeds the whole corpus on **every** Personal Coach page load | Slow, and costs money on every visit |
| RAG | `similarity_search_by_vector` returns `Document`s, but the code indexes `results[0][1]` as a score | The query path is broken |
| Corpus | 6 arXiv PDFs; 2 are off-topic (an ML dropout paper, a video-game benchmark); licences unchecked | Noisy retrieval and a redistribution risk |
| Paths | Hard-coded `/workspaces/marathon_training_app/...` | Only works inside a Codespace |
| Auth | `streamlit-authenticator` 0.2.3 with a hard-coded user list | Brittle; the library has been unmaintained since March 2025 |
| Features | Performance Entry page saves nothing (`TODO`) | A dead feature |
| Dependencies | 2023-era pins (`langchain==0.1.0`, `streamlit==1.24.0`), plus a `pysqlite3` hack for Chroma | Can't install on modern Python or on Windows |
| Quality | No tests, no typed config, committed log files, empty README | Nothing to build on safely |

Decision: a **rewrite on a new layout**. Reusable assets are the CSS theme, the background
image, the arXiv idea, and the page concepts (coach chat, performance log).

---

## 3. Key decisions

| # | Decision | Why |
|---|---|---|
| D1 | Python 3.13, `uv`, `uv_build` backend, `src/` layout, one distribution `marathon-coach` | Modern tooling; 3.13 has full wheel coverage and Streamlit Cloud support; numpy 2.5 requires ≥3.12 |
| D2 | Layers `utils` / `backend` / `frontend` / `evals` / `launcher` inside one package, boundaries enforced by an AST test | Clean separation without the overhead of several distributions; no import-linter dependency |
| D3 | Keep OpenAI (`langchain-openai`); models set in YAML (`openai:gpt-5-mini` chat, `text-embedding-3-small` embeddings) | Existing secrets use OpenAI; switching needs one config line via `init_chat_model` |
| D4 | `InMemoryVectorStore` with a fingerprinted JSON cache; drop Chroma, FAISS and sentence-transformers | Fits Streamlit Cloud's ~1 GB limits (no torch/onnx); a corpus this small needs no ANN index |
| D5 | Curated corpus of **permissively licensed** arXiv papers (CC0 / CC BY / CC BY-SA), committed as extracted-text JSONL; the builder refuses other licences | Deterministic offline startup, small repo, and redistribution is legally clean |
| D6 | FastAPI backend; `embedded` mode (uvicorn thread on localhost) for Streamlit Cloud, `remote` mode via `BACKEND_URL` | A real HTTP boundary even on a single-container free host |
| D7 | Replace `streamlit-authenticator` with stdlib `scrypt` hashes in secrets | One less unmaintained dependency; secure and testable |
| D8 | SQLite (stdlib) for the training log behind a `TrainingLogRepository` protocol | Transactions with zero dependencies; swappable later. Streamlit Cloud disk is ephemeral, which is documented |
| D9 | LangGraph `InMemorySaver` short-term memory keyed `"{user_id}:{thread_id}"` | Requested; user-scoped keys prevent cross-user leakage |
| D10 | Jinja prompts with YAML frontmatter, per-layer `prompts/` folders, a version manifest maintained by a pre-commit hook and checked by a test | Requested; prompt changes become traceable in responses and eval reports |
| D11 | Per-layer packaged `config.yaml` validated by pydantic; secrets only from env / `secrets.toml` | Requested; typed, documented configurables |
| D12 | Observability via an in-process `MetricsRegistry`, a LangChain callback handler, and a JSONL session recorder (start/end + `atexit`) | Requested; no external service needed on the free tier |
| D13 | Mock as little as possible. Integration and e2e tests run the real stack, with only the remote OpenAI service replaced by a local OpenAI-compatible fake server (rule-based simulated LLM, hashing embeddings, request journal, adversarial policies) reached through `models.openai_base_url` | Realism: the real SDK, parsing, graphs, storage, HTTP and UI are all exercised. Deterministic and offline in CI. Requested by the user |
| D14 | Dependencies: runtime `langchain`, `langchain-openai`, `langgraph`, `langchain-text-splitters`, `fastapi`, `uvicorn`, `httpx`, `pydantic`, `pydantic-settings`, `pyyaml`, `jinja2`, `streamlit`, `click`, `pypdf`, `numpy`; dev `pytest`, `pytest-cov`, `ruff`, `mypy`, `types-pyyaml` | The minimum that covers the requirements |

---

## 4. Work schedule

Each bullet is **one commit**, including its own tests. Commit messages follow
Conventional Commits. A commit is made only when `ruff`, `mypy` and `pytest` are green.

### Day 1 — Sun 13 Dec: plan and foundations
1. `docs: add refactor plan and architecture contracts`
2. `build: migrate to uv, Python 3.13 and src layout with tooling and import-boundary test`
3. `feat(utils): add shared boundary schemas`
4. `feat(utils): add YAML config loading and structured logging`
5. `feat(utils): add Jinja prompt library with automatic prompt versioning` (includes `utils/clock.py`, which versioning needs)

### Day 2 — Mon 14 Dec: observability, security, CI
1. `feat(utils): add metrics registry and LangChain metrics callback handler`
2. `feat(utils): add metrics session recorder`
3. `feat(utils): add security and text helpers`
4. `ci: add GitHub Actions workflow and refresh devcontainer`
5. `test: add OpenAI-compatible fake server, hashing embeddings and integration fixtures` (architecture §7; proven against the real `ChatOpenAI` and `OpenAIEmbeddings` clients: tool calls, structured output, usage metadata, embeddings, retries on 429/500, timeouts)

### Day 3 — Tue 15 Dec: backend settings, corpus, retrieval
1. `feat(backend): add packaged YAML config and settings loader`
2. `feat(backend): add corpus models, licensing checks and JSONL store`
3. `feat(backend): add arXiv client, PDF extraction and corpus builder`
4. `data: add curated permissively licensed research corpus`
5. `feat(backend): add chunking and knowledge base with validated cache`

### Day 4 — Wed 16 Dec: agents (LangGraph)
1. `feat(backend): add input and output guardrails`
2. `feat(backend): add research tools and RAG subagent`
3. `feat(backend): add pace maths and SQLite training log`
4. `feat(backend): add coach graph with tools, guardrail nodes and checkpointer memory`

### Day 5 — Thu 17 Dec: service and API
1. `feat(backend): add chat service and composition root`
2. `feat(backend): add FastAPI app with auth, error handling and metrics session`
3. `test(backend): add API integration tests`
4. `feat: add embedded backend launcher and LangGraph Studio config`

### Day 6 — Fri 18 Dec: frontend
1. `feat(frontend): add settings and typed backend client`
2. `feat(frontend): add auth gate, theme, navigation and pages`
3. `refactor!: remove legacy PoC and add Streamlit entrypoint`
4. `test(frontend): add AppTest page tests`

### Day 7 — Sat 19 Dec: evals, e2e, docs
1. `feat(evals): add dataset, judge prompts and LangGraph eval pipeline`
2. `feat(evals): add click CLI, scoring and reports`
3. `test: add end-to-end tests over real HTTP`
4. `docs: write README and finalise documentation`

---

### Integration test catalogue (minimum per day; add more wherever realistic)

The user asked for as many realistic integration tests as possible, mocking as little as
possible. The only substitute is the OpenAI-compatible fake server (architecture §7);
everything else is the real component. Each item below is at least one test in
`tests/integration/` or `tests/e2e/`.

- **Day 2 (harness):**
  - real `ChatOpenAI` → fake server: plain reply, a tool-call round trip, structured
    output, `usage_metadata` populated;
  - `OpenAIEmbeddings` batching;
  - retry on 429/500 and a timeout;
  - the journal captures the exact payloads;
  - `MetricsCallbackHandler` driven by the real client records tokens.
- **Day 3 (corpus, retrieval):**
  - build the knowledge base from the **committed corpus** through the real embeddings
    client;
  - the cache files appear on disk, and a second build makes zero embedding requests
    (journal);
  - a corpus or model change invalidates the cache;
  - topic queries retrieve the right paper;
  - `min_relevance` filters noise;
  - the corpus builder runs against a recorded arXiv OAI/PDF fixture served by a local
    HTTP server, so the real `httpx` client and the real pypdf are exercised.
- **Day 4 (agents, LangGraph):**
  - research subagent outcomes: found (cites real retrieved ids), not_found (justified),
    incomplete (an endless-search policy hits the recursion limit of exactly 10; the
    journal shows the step count), hallucinated ids dropped, malformed structured output
    handled;
  - the coach graph remembers across turns with `InMemorySaver`, and users' threads are
    isolated;
  - an injection attempt is blocked and removed from memory;
  - PII is redacted before the wire (the journal never contains the email);
  - a canary leak is blocked;
  - `get_training_history` reads only the caller's rows from a real SQLite file;
  - `calculate_pace` matches hand-computed values;
  - the tool-failure path increments the metrics.
- **Day 5 (API):**
  - real uvicorn + the real `BackendClient`: every endpoint (status codes, schemas);
  - auth missing or wrong → 401 `ErrorResponse`; 422 → `ErrorResponse`;
  - OpenAI 429/500 → 502 `ErrorResponse` with metrics counted;
  - request ids appear in the JSON log file;
  - the metrics JSONL has `session_start` on boot and `session_end` on graceful shutdown;
  - concurrent chats on different threads don't interfere;
  - the thread transcript matches the conversation, with tool-call-only messages
    excluded;
  - the embedded launcher boots and is idempotent.
- **Day 6 (frontend):**
  - `AppTest` against a real embedded backend plus the fake server: login (good and bad,
    including the attempt cap), chat with citations rendered, thread memory across turns,
    new conversation, training log add/list/delete with validation errors shown, System
    Status tiles;
  - the backend down → a friendly error, not a traceback.
- **Day 7 (evals, e2e):**
  - `marathon-evals run` via `CliRunner` over the golden dataset against the full stack
    (the fake server plays system and judge) writes a JSON report;
  - `--fail-under` exit codes;
  - `validate-dataset` errors;
  - full e2e: three real servers (fake OpenAI, backend, Streamlit) driven only through
    public interfaces.

### Validation gates (mandatory; a day is not `done` until its gates pass)

This is a one-shot delivery: it must work the first time it is deployed. Each gate is
run by an agent that **did not write the code under test**, and the evidence (command
output, screenshots, logs) is summarised in the tracker notes.

| Gate | From | What is verified | How |
|---|---|---|---|
| G1 Static + unit | Day 1, every commit | Lint, format, `mypy --strict`, full test suite | `ruff check`, `ruff format --check`, `mypy`, `pytest` |
| G2 Independent review | Day 1, every package | Contract conformance with `architecture.md`; tests are not vacuous (each validator has a failing-input test; deleting a check makes some test fail); edge cases; no band-aids | A reviewer subagent reads the diff and the contract and runs targeted probes. Findings are fixed before commit |
| G3 Live backend | Day 5 | The real FastAPI app boots with uvicorn; every endpoint answers with the right status, schema and auth behaviour; metrics JSONL written at start and shutdown; logs carry request ids | A validation subagent starts `uvicorn --factory` (scripted fake LLM, plus the real LLM when a key is present) and exercises every route over HTTP |
| G4 Live Streamlit | Day 6 | The real app runs with `streamlit run streamlit_app.py` in embedded mode: health endpoint up, login works and rejects bad passwords, coach chat answers with citations and keeps thread memory, training log saves/lists/deletes, System Status shows metrics, no tracebacks in the server log | A validation subagent runs the app headless, drives it in a real browser (Claude in Chrome) through every page, captures screenshots, and checks the server log. `AppTest` covers the same flows in CI |
| G5 Clean-room install | Day 7 | A fresh clone works for a new user, and the Streamlit Cloud install path works | Clone into an empty temp dir, `uv sync --locked`, full suite and app boot; separately `pip install -r requirements.txt` into a clean Python 3.13 venv and boot the app (simulates Community Cloud). Linux is covered by CI (`ubuntu-latest`) |
| G6 Live quality | Day 7 | Real-model behaviour: grounded answers cite real chunks; unanswerable and off-topic questions are declined; injection attempts are refused | `marathon-evals run --fail-under` against the real model, plus the `live`-marked tests. Needs `OPENAI_API_KEY` in `.streamlit/secrets.toml` (user-provided, git-ignored) |

## 5. Progress tracker

Update this table in the **last commit of each day**. Status: `todo` / `in progress` /
`done` / `blocked: <reason>`.

| Day | Date | Status | Commits (short SHA) | Notes |
|---|---|---|---|---|
| 1 | 2026-12-13 | done | `9d5b72f`, `be16224`, `d8a4c03`, `d20d45a`, + the prompts commit (this row's commit) | G1 green; G2 independent review → fix → re-review → verify for every package (mutants run on copies; prompts hook tested e2e with real uv, two prompts dirs and autocrlf). Found and fixed: a Windows CRLF hook blocker; version-number reuse; a logging record-loss window. Machine fix: signed python.org 3.13 (App Control). Evidence: `.scratch/day-01/` |
| 2 | 2026-12-14 | todo | | |
| 3 | 2026-12-15 | todo | | |
| 4 | 2026-12-16 | todo | | |
| 5 | 2026-12-17 | todo | | |
| 6 | 2026-12-18 | todo | | |
| 7 | 2026-12-19 | todo | | |

---

## 6. Daily runbook (for the resuming session)

Each day's session is a fresh agent. It is triggered by a scheduled job or by the user
saying "continue the refactor". Follow these steps exactly. Only start a day whose date in
§5 is on or before today, so the commit cadence stays one day per calendar day.

0. **Resume from the scratchpad.** Read `.scratch/STATE.md` first. This applies after
   every autocompact and at the start of every session. The `.scratch/` folder is
   git-ignored durable working state on this machine:
   - `STATE.md` holds the current day, the work in flight, the exact next actions and
     standing facts.
   - `day-NN/worklog.md` is the orchestrator's step log.
   - `day-NN/<package>.md` holds subagent worklogs and review findings.
   - `day-NN/validation.md` holds gate evidence.

   Update `STATE.md` **before and after every step**: spawning or finishing an agent, a
   gate result, a commit, a push. A crash or compaction should then lose at most one
   step. Tell every subagent to append its progress to its own `.scratch/day-NN/<package>.md`
   as it works, not only at the end.
1. **Orient.** Run `git pull --ff-only` on `dev`. Read this file and `architecture.md`.
   Find the first day in §5 that is not `done`. If every day is `done`, stop and report.
2. **Check health.** Run `uv sync --locked`, `uv run ruff check`, `uv run mypy` and
   `uv run pytest`. If the baseline is red, the first commit of the day fixes the root
   cause.
3. **Verify APIs.** Library versions here are newer than the model's training data. Check
   unfamiliar LangChain / LangGraph / Streamlit APIs against the installed source in
   `.venv/Lib/site-packages` before relying on them.
4. **Delegate.** Each commit in §4 is one work package. Give it to a subagent with:
   - why the work matters;
   - the exact files to create or touch;
   - the contract section of `architecture.md`;
   - the coding rules (see the end of `architecture.md`);
   - verification commands;
   - a stop condition, an instruction **not to commit**, and a request for an
     ultra-concise worklog.

   Packages that touch disjoint files may run in parallel.
5. **Review and validate.** Read every diff against the contract. Reject band-aids,
   contract drift, missing docstrings and missing tests. Then run the validation gates
   (§4) that apply to the day, each by a separate subagent that did not write the code.
   G3/G4 must run against the real app (uvicorn / `streamlit run` in a browser), not
   only tests. Fix every finding at its root cause before committing.
6. **Commit.** Stage only that package's files. Commit with the planned message, then push
   to `origin dev`. The pre-commit hook records prompt versions automatically.
7. **Track.** Update §5 (and §7 if you made a decision) in the day's last commit. Push.
8. **Report.** Send a short summary: commits, tests, anything blocked.

Rules:
- Never commit secrets.
- Never rewrite pushed history.
- Never skip hooks.
- If a planned commit is impossible, mark it `blocked` with the reason. Do the next one
  instead, but don't invent scope.

---

## 7. Decision log (append-only)

| Date | Decision | Reason |
|---|---|---|
| 2026-12-13 | Plan adopted (D1–D14) | See §3 |
| 2026-12-13 | Local dev uses signed python.org interpreters (uv `python-preference = "only-system"` in the machine's uv config) | Windows Application Control blocks the unsigned DLLs in uv-managed Pythons (`_sqlite3.pyd`). This is a machine policy, so it is not set in `pyproject.toml`; CI and Streamlit Cloud are unaffected |
| 2026-12-13 | `utils/clock.py` moved from Day 2 to Day 1 | Prompt versioning needs an injectable clock |
| 2026-12-13 | Validation gates G1–G6, with independent reviewers and real-app runs | The user requires one-shot correctness ("maximum rigour") |
| 2026-12-13 | Durable `.scratch/` execution state (git-ignored), with STATE.md read first after any compaction | The user asked for liberal scratchpad use, so a long autonomous run survives compactions and pauses |
| 2026-12-13 | Integration tests replace only the remote OpenAI service (an OpenAI-compatible fake server; architecture §7) | The user asked for maximally realistic tests with minimal mocking |
| 2026-12-13 | The prompt-version hook versions the git **index**, in Python, not the working tree via sh | Review found a Windows CRLF blocker and stale or unstaged manifests in the sh design |
| 2026-12-13 | Boundary schemas use tuples for sequences and `OptionalText` for optional text | Prevents post-validation mutation and gives "absent" a single representation |
| 2026-12-13 | Logging is configured exactly once per process by the composition root | Removes a Windows rotation-during-reconfigure failure at the design level |

---

## 8. Definition of done

- [ ] `uv run pytest` is green (unit, integration, e2e; `live` tests skipped without a key) with ≥85% line coverage on `src/`.
- [ ] `ruff check`, `ruff format --check` and `mypy --strict` are clean; CI is green on `dev`.
- [ ] The import-boundary test passes, and deleting `evals/` leaves the remaining tests green.
- [ ] The prompt-version check passes, and the pre-commit hook is documented.
- [ ] The app runs locally (`uv run streamlit run streamlit_app.py`) in embedded mode; the backend runs standalone with uvicorn.
- [ ] Gates G1–G6 (§4) passed, with evidence recorded in the tracker notes.
- [ ] `marathon-evals run` produces a console summary and a JSON report.
- [ ] The README covers architecture, setup, secrets, running, testing, evals, deployment, observability, guardrails, prompts, config and corpus licensing.

---

## 9. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Library APIs newer than the model's knowledge | Runbook step 3: verify against installed source; pin via `uv.lock` |
| Streamlit Cloud resource limits | No torch/onnx/Chroma; a small corpus; a vector cache built once per container |
| Live deployment from `dev` breaks mid-refactor | Expected between Day 2 and Day 6; Day 6 restores a working entrypoint |
| Few permissively licensed marathon papers on arXiv | Broaden to endurance-running physiology, pacing and injury; record coverage in the corpus build report |
| LLM nondeterminism in tests | Scripted fakes everywhere except opt-in `live` tests and evals |
| Ephemeral storage on Streamlit Cloud (SQLite, memory, metrics) | Documented; the repository protocol allows a hosted DB later |
