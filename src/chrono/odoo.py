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

from datetime import date
from typing import Any

import httpx

from chrono.errors import AuthError, OdooError

_PROJECT_FIELDS = ["id", "name"]
_TASK_FIELDS = ["id", "name"]
_MY_TASK_FIELDS = ["id", "name", "project_id"]  # project_id is Many2one → [id, name]
_TIMESHEET_FIELDS = ["id", "date", "unit_amount", "name", "employee_id"]
_TASK_DETAIL_FIELDS = ["id", "name", "description", "stage_id", "user_ids", "project_id"]
_TASK_HIERARCHY_FIELDS = ["id", "parent_id", "child_ids"]  # parent_id Many2one, child_ids One2many (ints)
_TASK_CHILD_FIELDS = ["id", "name", "stage_id"]
_STAGE_FIELDS = ["id", "name"]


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

    async def get_subtasks(self, task_id: int) -> dict:
        """Return a task's parent and its direct subtasks.

        Fetches parent_id and child_ids in a single search_read, then fetches
        child details if child_ids is non-empty.  Returns {} if the task does
        not exist (mirrors get_task_detail empty behaviour).

        Return shape::

            {
                "task_id": int,
                "parent_id": int | None,
                "parent_name": str | None,
                "subtasks": [{"id": int, "name": str, "stage": str}, ...],
            }
        """
        raw = await self._call_kw(
            model="project.task",
            method="search_read",
            args=[],
            kwargs={
                "fields": _TASK_HIERARCHY_FIELDS,
                "domain": [["id", "=", task_id]],
                "limit": 1,
            },
        )
        if not raw:
            return {}
        task = raw[0]

        # Unwrap parent_id Many2one — comes back as [id, name] or False
        parent_raw = task.get("parent_id")
        if isinstance(parent_raw, (list, tuple)) and len(parent_raw) == 2:
            parent_id_int: int | None = parent_raw[0]
            parent_name: str | None = parent_raw[1]
        else:
            parent_id_int = None
            parent_name = None

        # child_ids is a flat list of ints (One2many)
        child_ids: list[int] = task.get("child_ids") or []

        subtasks: list[dict] = []
        if child_ids:
            children_raw = await self._call_kw(
                model="project.task",
                method="search_read",
                args=[],
                kwargs={
                    "fields": _TASK_CHILD_FIELDS,
                    "domain": [["id", "in", child_ids]],
                },
            )
            for child in children_raw:
                stage_raw = child.get("stage_id")
                stage_name = (
                    stage_raw[1]
                    if isinstance(stage_raw, (list, tuple)) and len(stage_raw) == 2
                    else ""
                )
                subtasks.append({
                    "id": child["id"],
                    "name": child["name"],
                    "stage": stage_name,
                })

        return {
            "task_id": task_id,
            "parent_id": parent_id_int,
            "parent_name": parent_name,
            "subtasks": subtasks,
        }

    async def set_parent_task(self, task_id: int, parent_id: int | None) -> bool:
        """Set (or clear) the parent of a task.

        Passing parent_id=None clears the parent (writes False to Odoo's Many2one).
        Returns True on success, False if the task does not exist.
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
            args=[[task_id], {"parent_id": parent_id if parent_id is not None else False}],
            kwargs={},
        )
        return True

    async def delete_task(self, task_id: int, cascade: bool = False) -> dict:
        """Delete a task from Odoo.

        Safety guard: refuses to delete a task that has subtasks unless
        cascade=True is explicitly passed.  This prevents silently orphaning
        or destroying entire sub-trees.

        Return shapes:

        - ``{"status": "deleted", "task_id": int}`` — unlink succeeded.
        - ``{"status": "not_found", "task_id": int}`` — task does not exist.
        - ``{"status": "has_subtasks", "child_count": int, "child_ids": list[int]}``
          — task has children and cascade was not requested; nothing was deleted.
          With cascade=True the parent is unlinked; whether children are deleted
          or orphaned depends on the ``ondelete`` rule for ``parent_id`` in this
          Odoo version — verify against the live instance.
        """
        raw = await self._call_kw(
            model="project.task",
            method="search_read",
            args=[],
            kwargs={
                "fields": ["id", "child_ids"],
                "domain": [["id", "=", task_id]],
                "limit": 1,
            },
        )
        if not raw:
            return {"status": "not_found", "task_id": task_id}

        child_ids: list[int] = raw[0].get("child_ids") or []
        if child_ids and not cascade:
            return {
                "status": "has_subtasks",
                "child_count": len(child_ids),
                "child_ids": child_ids,
            }

        await self._call_kw(
            model="project.task",
            method="unlink",
            args=[[task_id]],
            kwargs={},
        )
        return {"status": "deleted", "task_id": task_id}

    async def update_task_stage(self, task_id: int, stage: str) -> dict:
        """Move a task to a named stage (e.g. 'To Do', 'En Proceso', 'Delivery').

        Stage name is resolved to an id via the project.task.type model.
        A global name match is used (v1 — not project-scoped).

        Return shapes:

        - ``{"status": "ok", "task_id": int, "stage": str}`` — stage updated.
        - ``{"status": "stage_not_found", "stage": str}`` — no stage with that name.
        - ``{"status": "not_found", "task_id": int}`` — task does not exist.
        """
        # Resolve stage name → id first so stage errors are caught early
        stage_rows = await self._call_kw(
            model="project.task.type",
            method="search_read",
            args=[],
            kwargs={
                "fields": _STAGE_FIELDS,
                "domain": [["name", "=", stage]],
                "limit": 1,
            },
        )
        if not stage_rows:
            return {"status": "stage_not_found", "stage": stage}
        stage_id = stage_rows[0]["id"]

        existing = await self._call_kw(
            model="project.task",
            method="search_read",
            args=[],
            kwargs={"fields": ["id"], "domain": [["id", "=", task_id]], "limit": 1},
        )
        if not existing:
            return {"status": "not_found", "task_id": task_id}

        await self._call_kw(
            model="project.task",
            method="write",
            args=[[task_id], {"stage_id": stage_id}],
            kwargs={},
        )
        return {"status": "ok", "task_id": task_id, "stage": stage}

    async def list_my_hours_today(self) -> list[dict]:
        """Return today's timesheet entries for the authenticated user.

        Domain: [["user_id","=",uid],["date","=",today_iso]].
        Fields include task_id and project_id (Many2one → [id, name]) in addition to
        the standard _TIMESHEET_FIELDS. These are not in _TIMESHEET_FIELDS (which is
        used for task-scoped queries), so a local field list is built here.

        Returns a list of dicts::

            {
                "id": int,
                "date": str,
                "hours": float,          # from unit_amount
                "description": str,      # from name
                "employee": str,         # from employee_id[1] or ""
                "task_id": str | None,   # task name from task_id Many2one
                "task_id_num": int | None,
                "project": str | None,   # project name from project_id Many2one
                "project_id_num": int | None,
            }
        """
        uid = self._require_uid()
        today = date.today().isoformat()
        fields = ["id", "date", "unit_amount", "name", "employee_id", "task_id", "project_id"]
        raw = await self._call_kw(
            model="account.analytic.line",
            method="search_read",
            args=[],
            kwargs={
                "fields": fields,
                "domain": [["user_id", "=", uid], ["date", "=", today]],
                "order": "date desc",
            },
        )
        result: list[dict] = []
        for entry in raw:
            employee_raw = entry.get("employee_id")
            employee = (
                employee_raw[1]
                if isinstance(employee_raw, (list, tuple)) and len(employee_raw) == 2
                else ""
            )
            task_raw = entry.get("task_id")
            if isinstance(task_raw, (list, tuple)) and len(task_raw) == 2:
                task_name: str | None = task_raw[1]
                task_id_num: int | None = task_raw[0]
            else:
                task_name = None
                task_id_num = None

            project_raw = entry.get("project_id")
            if isinstance(project_raw, (list, tuple)) and len(project_raw) == 2:
                project_name: str | None = project_raw[1]
                project_id_num: int | None = project_raw[0]
            else:
                project_name = None
                project_id_num = None

            result.append({
                "id": entry["id"],
                "date": entry["date"],
                "hours": entry["unit_amount"],
                "description": entry["name"],
                "employee": employee,
                "task_id": task_name,
                "task_id_num": task_id_num,
                "project": project_name,
                "project_id_num": project_id_num,
            })
        return result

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
