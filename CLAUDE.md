# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

`chrono` is an MCP (stdio) server that logs hours to Odoo from Claude Code / Claude Desktop. The LLM calls the tools; chrono talks to Odoo over JSON-RPC and reads the local git repo to infer what was worked on.

## Commands

```bash
# Install (dev)
pip install -e ".[dev]"

# Run the whole suite (186 tests, ~94% coverage)
pytest tests/ -q

# Single file / single test
pytest tests/test_odoo.py -q
pytest tests/test_server.py::test_log_hours_rejects_zero -q

# Coverage
pytest tests/ --cov=chrono

# Lint (ruff, line-length 88)
ruff check src tests

# Run the server (needs the 4 ODOO_* env vars; loads .env from cwd)
chrono
```

Strict TDD is the convention here: write the failing test first, then the implementation. The suite is fast (<1s) — run it after every change.

## Architecture

Layered, with three pure modules that have **no I/O** and one thin client that owns all the I/O. The separation is the whole point — keep it.

```
server.py  (MCP tool layer — FastMCP @mcp.tool() async functions)
   ├── odoo.py     (OdooClient — the ONLY module that does HTTP)
   ├── session.py  (in-memory _session singleton)
   ├── grouper.py  (pure: cluster commits → ConceptualEntry)
   ├── matcher.py  (pure: rank tasks by branch/commit token overlap)
   └── errors.py   (ChronoError hierarchy)
```

- **`server.py`** — every tool is a thin async wrapper that gets the client via `_get_client()` and delegates. Tool-level guards (e.g. `hours <= 0`, the `log_from_branch` "both-or-neither IDs" check) run BEFORE any Odoo call. Tools return structured dicts with a `status` key (`"ok"`, `"not_found"`, `"error"`, etc.) rather than raising, except for genuine programmer/usage errors (`ValueError`, `NoRepoError`).
- **`odoo.py`** — `OdooClient` hits the external `/jsonrpc` endpoint (not `/web/session/...`) because it accepts the API key directly. Odoo `Many2one` fields come back as `[id, name]` tuples (or `False`) and are unwrapped everywhere with the `isinstance(x, (list, tuple)) and len(x) == 2` guard. `_call_kw()` does lazy 401 re-auth: on 401 it re-authenticates once and retries once, then raises `AuthError`.
- **`grouper.py` / `matcher.py`** — deterministic, dependency-free, exhaustively unit-tested. Logic changes go here, not in `server.py`.

### Critical conventions

- **Credentials never leak.** The API key is stored as `self._api_key` (private) and must NEVER appear in an exception message, log line, or exception attribute. The `errors.py` docstring states this as a hard rule — respect it.
- **Test seams in `server.py`** are load-bearing:
  - `chrono.server._client` — module-level `OdooClient | None`, replaced in tests with `AsyncMock(spec=OdooClient)`.
  - `chrono.server._session` — the singleton from `session.py`, mutated/reset per test.
  - `git` is imported at the top of `server.py` specifically so tests can patch `chrono.server.git`.
  Do not refactor these into locals or lazy imports without updating the tests — they exist for testability.
- **`OdooClient` tests** use `httpx.MockTransport` (passed via the `transport=` kwarg) — no real network. See `tests/test_odoo.py` helpers `make_transport` / `counting_transport`.

### Odoo specifics worth knowing

- `list_my_tasks()` filters on `user_ids`, which only exists on `project.task` in **Odoo 16/17 CE** — the client raises a descriptive `OdooError` if the field is missing.
- `list_projects()` filters projects by `favorite_user_ids` (membership), not assignment.
- `update_task_stage()` resolves a stage **name → id globally** (not project-scoped), and the match is language-sensitive (stages may be named in Spanish: "En Proceso", etc.).
- `delete_task()` refuses a task with subtasks unless `cascade=True`; child handling on cascade depends on the live instance's `ondelete` rule for `parent_id`.

## Config

Four env vars are required and the server fails fast in `main()` if any are missing: `ODOO_URL`, `ODOO_DB`, `ODOO_USER`, `ODOO_API_KEY`. `.env` is loaded from cwd. Note `mcp-config.example.json` is missing `ODOO_DB` in its `env` block — the real requirement is all four.

## Gotchas

- There are 14 `@mcp.tool()` functions in `server.py` (`_suggest_from_branch` is a private helper, not a tool).
- Every tool is wrapped with `_surface_odoo_errors`: `OdooError`/`AuthError` are caught and returned as `{"status": "error", "message": ..., "error_type": ...}` so the LLM always sees why an Odoo call failed (FastMCP otherwise forwards an empty reason). `ValueError`/`NoRepoError` are usage/environment errors and still propagate. The decorator goes BELOW `@mcp.tool()` so FastMCP registers the wrapped function.
- `pyproject.toml` sets `pythonpath = ["src"]` and `asyncio_mode = "auto"` — async tests need no `@pytest.mark.asyncio`, and `src/` is importable without install during tests.
