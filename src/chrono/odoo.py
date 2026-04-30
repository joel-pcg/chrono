"""Odoo JSON-RPC client for the chrono MCP server.

Uses httpx.AsyncClient for all HTTP communication.

Design decisions:
- OdooClient.authenticate() stores uid internally as self._uid.
- All call_kw requests use _post_call_kw(); 401 → re-auth once → retry once.
- JSON-RPC error in result body ({"error": {...}}) raises OdooError.
- api_key is stored as self._api_key (private); it NEVER appears in any
  exception message or log string.
- create_task() is idempotent: search before create; return existing if found.
- create_timesheet_entry() validates hours > 0 before making any HTTP call.
"""
from __future__ import annotations

from typing import Any

import httpx

from chrono.errors import AuthError, OdooError

# Fields fetched for project and task lists
_PROJECT_FIELDS = ["id", "name"]
_TASK_FIELDS = ["id", "name"]


class OdooClient:
    """Async client for Odoo JSON-RPC 2.0 API."""

    def __init__(
        self,
        url: str,
        user: str,
        api_key: str,
        *,
        transport: httpx.MockTransport | None = None,
    ) -> None:
        self._url = url.rstrip("/")
        self._user = user
        self._api_key = api_key
        self._uid: int | None = None
        # Allow injection of a mock transport for testing
        if transport is not None:
            self._client = httpx.AsyncClient(transport=transport)
        else:
            self._client = httpx.AsyncClient()

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    async def authenticate(self) -> None:
        """Authenticate with Odoo and store the session uid.

        Raises AuthError if credentials are invalid (uid=False) or if the
        server returns HTTP 401.
        """
        payload = _jsonrpc_payload(
            "/web/session/authenticate",
            params={
                "db": False,
                "login": self._user,
                "password": self._api_key,
            },
        )
        response = await self._post("/web/session/authenticate", payload)
        data = response.json()
        uid = data.get("result")
        if not uid:
            raise AuthError("Authentication failed: invalid credentials")
        self._uid = uid

    async def list_projects(self) -> list[dict]:
        """Return all projects from Odoo as a list of dicts with id and name."""
        result = await self._call_kw(
            model="project.project",
            method="search_read",
            args=[],
            kwargs={"fields": _PROJECT_FIELDS, "domain": []},
        )
        return result

    async def list_tasks(self, project_id: int) -> list[dict]:
        """Return all tasks for the given project_id."""
        result = await self._call_kw(
            model="project.task",
            method="search_read",
            args=[],
            kwargs={
                "fields": _TASK_FIELDS,
                "domain": [["project_id", "=", project_id]],
            },
        )
        return result

    async def create_task(self, project_id: int, name: str) -> dict:
        """Return a task dict for (project_id, name), creating it if absent.

        Idempotent: if a task with the given name already exists in the project,
        the existing task is returned without creating a new one.
        """
        existing = await self._call_kw(
            model="project.task",
            method="search_read",
            args=[],
            kwargs={
                "fields": _TASK_FIELDS,
                "domain": [["project_id", "=", project_id], ["name", "=", name]],
                "limit": 1,
            },
        )
        if existing:
            return existing[0]
        new_id = await self._call_kw(
            model="project.task",
            method="create",
            args=[{"project_id": project_id, "name": name}],
            kwargs={},
        )
        return {"id": new_id, "name": name}

    async def create_timesheet_entry(
        self,
        project_id: int,
        task_id: int,
        hours: float,
        description: str,
        date: str,
    ) -> int:
        """Create a timesheet entry and return the new record id.

        Raises ValueError if hours <= 0 (validated client-side, before any
        HTTP call, so no Odoo request is wasted on clearly-invalid input).
        """
        if hours <= 0:
            raise ValueError(f"hours must be positive, got {hours!r}")
        entry_id = await self._call_kw(
            model="account.analytic.line",
            method="create",
            args=[{
                "project_id": project_id,
                "task_id": task_id,
                "unit_amount": hours,
                "name": description,
                "date": date,
            }],
            kwargs={},
        )
        return entry_id

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    async def _call_kw(
        self,
        model: str,
        method: str,
        args: list,
        kwargs: dict,
    ) -> Any:
        """Execute a JSON-RPC call_kw request with lazy 401 re-auth.

        On HTTP 401:
          1. Call authenticate() once.
          2. Retry the original request once.
          3. If still 401, raise AuthError.
        """
        payload = _jsonrpc_payload(
            "/web/dataset/call_kw",
            params={
                "model": model,
                "method": method,
                "args": args,
                "kwargs": kwargs,
            },
        )
        response = await self._post("/web/dataset/call_kw", payload)
        if response.status_code == 401:
            # Re-authenticate once, then retry
            await self.authenticate()
            response = await self._post("/web/dataset/call_kw", payload)
            if response.status_code == 401:
                raise AuthError("Session expired and re-authentication failed")
        return _extract_result(response.json())

    async def _post(self, path: str, payload: dict) -> httpx.Response:
        """POST JSON to the given path and return the httpx.Response."""
        url = f"{self._url}{path}"
        response = await self._client.post(url, json=payload)
        if path == "/web/session/authenticate" and response.status_code == 401:
            raise AuthError("HTTP 401 during authentication")
        return response


# ------------------------------------------------------------------
# Pure helpers — no side effects, easy to test in isolation
# ------------------------------------------------------------------


def _jsonrpc_payload(method_path: str, params: dict) -> dict:
    """Build a JSON-RPC 2.0 payload dict."""
    return {
        "jsonrpc": "2.0",
        "method": "call",
        "id": None,
        "params": params,
    }


def _extract_result(data: dict) -> Any:
    """Extract the result from a JSON-RPC response dict.

    Raises OdooError if the response contains an 'error' key.
    The error message is taken from the Odoo error data only — api_key
    is never included.
    """
    if "error" in data:
        error = data["error"]
        # Extract human-readable message from nested data if available
        msg = (
            error.get("data", {}).get("message")
            or error.get("message")
            or "Unknown Odoo error"
        )
        raise OdooError(msg)
    return data.get("result")
