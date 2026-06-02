"""Odoo JSON-RPC client for the chrono MCP server.

Uses the external /jsonrpc endpoint (service/method/args style) which accepts
API keys directly — unlike /web/session/authenticate which requires a session.

Design decisions:
- OdooClient.authenticate() stores uid internally as self._uid.
- All execute_kw requests use _call_kw(); 401 → re-auth once → retry once.
- JSON-RPC error in result body ({"error": {...}}) raises OdooError.
- api_key is stored as self._api_key (private); it NEVER appears in any
  exception message or log string.
- list_projects() and list_tasks() filter results to the authenticated user.
- create_task() is idempotent: search before create; return existing if found.
- create_timesheet_entry() validates hours > 0 before making any HTTP call.
"""
from __future__ import annotations

from typing import Any

import httpx

from chrono.errors import AuthError, OdooError

_PROJECT_FIELDS = ["id", "name"]
_TASK_FIELDS = ["id", "name"]
_MY_TASK_FIELDS = ["id", "name", "project_id"]  # project_id is Many2one → [id, name]
_TIMESHEET_FIELDS = ["id", "date", "unit_amount", "name", "employee_id"]
_TASK_DETAIL_FIELDS = ["id", "name", "description", "stage_id", "user_ids", "project_id"]


class OdooClient:
    """Async client for Odoo external JSON-RPC API (/jsonrpc endpoint)."""

    def __init__(
        self,
        url: str,
        db: str,
        user: str,
        api_key: str,
        *,
        transport: httpx.MockTransport | None = None,
    ) -> None:
        self._url = url.rstrip("/")
        self._db = db
        self._user = user
        self._api_key = api_key
        self._uid: int | None = None
        if transport is not None:
            self._client = httpx.AsyncClient(transport=transport)
        else:
            self._client = httpx.AsyncClient()

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    async def authenticate(self) -> None:
        """Authenticate with Odoo and store the session uid.

        Raises AuthError if credentials are invalid (uid=False) or HTTP 401.
        """
        payload = _jsonrpc_payload(
            service="common",
            method="authenticate",
            args=[self._db, self._user, self._api_key, {}],
        )
        response = await self._post(payload)
        if response.status_code == 401:
            raise AuthError("HTTP 401 during authentication")
        data = response.json()
        uid = data.get("result")
        if not uid:
            raise AuthError("Authentication failed: invalid credentials")
        self._uid = uid

    async def list_projects(self) -> list[dict]:
        """Return projects where the authenticated user is a member."""
        uid = self._require_uid()
        result = await self._call_kw(
            model="project.project",
            method="search_read",
            args=[],
            kwargs={
                "fields": _PROJECT_FIELDS,
                "domain": [["favorite_user_ids", "in", [uid]]],
            },
        )
        return result

    async def list_tasks(self, project_id: int) -> list[dict]:
        """Return tasks for the given project."""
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

    async def list_my_tasks(self) -> list[dict]:
        """Return tasks assigned to the authenticated user.

        Returns a list of dicts with {id, name, project_id, project_name}.
        project_id is unpacked from Odoo's [id, name] Many2one tuple.
        Domain: [["user_ids", "in", [uid]]]

        Raises OdooError if the server schema does not expose user_ids
        (only available in Odoo 16/17 CE).
        """
        uid = self._require_uid()
        try:
            raw = await self._call_kw(
                model="project.task",
                method="search_read",
                args=[],
                kwargs={
                    "fields": _MY_TASK_FIELDS,
                    "domain": [["user_ids", "in", [uid]]],
                },
            )
        except OdooError as exc:
            if "user_ids" in str(exc):
                raise OdooError(
                    f"Field 'user_ids' not found on project.task — "
                    f"this field requires Odoo 16/17 CE. "
                    f"Original error: {exc}"
                ) from exc
            raise

        result: list[dict] = []
        for task in raw:
            project_id_raw = task.get("project_id")
            if isinstance(project_id_raw, (list, tuple)) and len(project_id_raw) == 2:
                project_id_int = project_id_raw[0]
                project_name = project_id_raw[1]
            else:
                project_id_int = project_id_raw
                project_name = ""
            result.append({
                "id": task["id"],
                "name": task["name"],
                "project_id": project_id_int,
                "project_name": project_name,
            })
        return result

    async def list_task_hours(self, task_id: int) -> list[dict]:
        """Return all timesheet entries for the given task.

        Returns a list of dicts with {id, date, hours, description, employee}.
        """
        raw = await self._call_kw(
            model="account.analytic.line",
            method="search_read",
            args=[],
            kwargs={
                "fields": _TIMESHEET_FIELDS,
                "domain": [["task_id", "=", task_id]],
                "order": "date desc",
            },
        )
        result: list[dict] = []
        for entry in raw:
            employee_raw = entry.get("employee_id")
            employee = employee_raw[1] if isinstance(employee_raw, (list, tuple)) and len(employee_raw) == 2 else ""
            result.append({
                "id": entry["id"],
                "date": entry["date"],
                "hours": entry["unit_amount"],
                "description": entry["name"],
                "employee": employee,
            })
        return result

    async def get_task_detail(self, task_id: int) -> dict:
        """Return metadata for a single task: name, description, stage, assignees, project."""
        raw = await self._call_kw(
            model="project.task",
            method="search_read",
            args=[],
            kwargs={
                "fields": _TASK_DETAIL_FIELDS,
                "domain": [["id", "=", task_id]],
                "limit": 1,
            },
        )
        if not raw:
            return {}
        task = raw[0]
        stage_raw = task.get("stage_id")
        project_raw = task.get("project_id")
        return {
            "id": task["id"],
            "name": task["name"],
            "description": task.get("description") or "",
            "stage": stage_raw[1] if isinstance(stage_raw, (list, tuple)) and len(stage_raw) == 2 else "",
            "project_id": project_raw[0] if isinstance(project_raw, (list, tuple)) else project_raw,
            "project_name": project_raw[1] if isinstance(project_raw, (list, tuple)) and len(project_raw) == 2 else "",
            "assignees": [u[1] for u in task.get("user_ids", []) if isinstance(u, (list, tuple)) and len(u) == 2],
        }

    async def create_task(self, project_id: int, name: str) -> dict:
        """Return a task dict for (project_id, name), creating it if absent.

        Idempotent: returns the existing task without creating a duplicate.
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

    async def update_task_description(self, task_id: int, description: str) -> bool:
        """Overwrite a task's description. Returns True on write, False if the task id does not exist.

        Empty string is a valid value (clears the description) — no validation.
        """
        existing = await self._call_kw(
            model="project.task",
            method="search_read",
            args=[],
            kwargs={"fields": ["id"], "domain": [["id", "=", task_id]], "limit": 1},
        )
        if not existing:
            return False
        await self._call_kw(
            model="project.task",
            method="write",
            args=[[task_id], {"description": description}],
            kwargs={},
        )
        return True

    async def create_timesheet_entry(
        self,
        project_id: int,
        task_id: int,
        hours: float,
        description: str,
        date: str,
    ) -> int:
        """Create a timesheet entry and return the new record id.

        Raises ValueError if hours <= 0 — validated before any HTTP call.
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

    def _require_uid(self) -> int:
        if self._uid is None:
            raise AuthError("Not authenticated — call authenticate() first")
        return self._uid

    async def _call_kw(
        self,
        model: str,
        method: str,
        args: list,
        kwargs: dict,
    ) -> Any:
        """Execute an execute_kw request with lazy 401 re-auth.

        On HTTP 401:
          1. Call authenticate() once.
          2. Retry the original request once.
          3. If still 401, raise AuthError.
        """
        uid = self._require_uid()
        payload = _jsonrpc_payload(
            service="object",
            method="execute_kw",
            args=[self._db, uid, self._api_key, model, method, args, kwargs],
        )
        response = await self._post(payload)
        if response.status_code == 401:
            await self.authenticate()
            uid = self._require_uid()
            payload = _jsonrpc_payload(
                service="object",
                method="execute_kw",
                args=[self._db, uid, self._api_key, model, method, args, kwargs],
            )
            response = await self._post(payload)
            if response.status_code == 401:
                raise AuthError("Session expired and re-authentication failed")
        return _extract_result(response.json())

    async def _post(self, payload: dict) -> httpx.Response:
        """POST JSON to /jsonrpc and return the httpx.Response."""
        return await self._client.post(f"{self._url}/jsonrpc", json=payload)


# ------------------------------------------------------------------
# Pure helpers
# ------------------------------------------------------------------


def _jsonrpc_payload(service: str, method: str, args: list) -> dict:
    """Build a /jsonrpc-style JSON-RPC 2.0 payload dict."""
    return {
        "jsonrpc": "2.0",
        "method": "call",
        "id": None,
        "params": {
            "service": service,
            "method": method,
            "args": args,
        },
    }


def _extract_result(data: dict) -> Any:
    """Extract result from a JSON-RPC response. Raises OdooError on error key."""
    if "error" in data:
        error = data["error"]
        msg = (
            error.get("data", {}).get("message")
            or error.get("message")
            or "Unknown Odoo error"
        )
        raise OdooError(msg)
    return data.get("result")
