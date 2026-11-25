"""Tests for OdooClient — JSON-RPC client for Odoo.

Design contract:
    class OdooClient:
        def __init__(self, url: str, user: str, db: str, api_key: str) -> None
        async def authenticate(self) -> None         # raises AuthError on failure
        async def list_projects(self) -> list[dict]  # filtered to current user
        async def list_tasks(self, project_id: int) -> list[dict]
        async def create_task(self, project_id: int, name: str) -> dict
        async def create_timesheet_entry(
            self, project_id: int, task_id: int,
            hours: float, description: str, date: str
        ) -> int

JSON-RPC endpoint: POST /jsonrpc
    service=common / method=authenticate  → uid (int) or False
    service=object  / method=execute_kw   → model method calls

401 retry semantics:
    1st request (execute_kw) → HTTP 401 (call #1)
    client re-authenticates → HTTP 401 (call #2)
    AuthError raised. Total = exactly 2 HTTP requests.
"""

import json
from typing import Any

import httpx
import pytest

from chrono.errors import AuthError, OdooError
from chrono.odoo import OdooClient


# ---------------------------------------------------------------------------
# Transport helpers
# ---------------------------------------------------------------------------


def make_transport(responses: list[dict | tuple]) -> httpx.MockTransport:
    """Return an httpx.MockTransport that serves the given responses in order.

    Each entry in `responses` is either:
      - dict  → returned as JSON with HTTP 200
      - tuple (status_code, dict) → returned with given status and body
    Cycles through the list (modulo length) if more requests than responses.
    """
    idx = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal idx
        entry = responses[idx % len(responses)]
        idx += 1
        if isinstance(entry, tuple):
            status_code, body = entry
            return httpx.Response(status_code, json=body)
        return httpx.Response(200, json=entry)

    return httpx.MockTransport(handler)


def counting_transport(response: dict | tuple, *, calls: list[int]) -> httpx.MockTransport:
    """MockTransport that records call count into the ``calls`` list and always
    returns the same response.  ``calls`` is mutated in-place."""

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        if isinstance(response, tuple):
            status_code, body = response
            return httpx.Response(status_code, json=body)
        return httpx.Response(200, json=response)

    return httpx.MockTransport(handler)


def make_client(transport: httpx.MockTransport, api_key: str = "test_key") -> OdooClient:
    """Convenience factory: create OdooClient backed by a MockTransport."""
    return OdooClient(
        url="http://odoo.test",
        db="test-db",
        user="user@test.com",
        api_key=api_key,
        transport=transport,
    )


# ---------------------------------------------------------------------------
# Authentication
# ---------------------------------------------------------------------------


class TestAuthenticate:
    async def test_authenticate_stores_uid_on_success(self):
        """authenticate() must store the uid returned by /web/session/authenticate."""
        transport = make_transport([{"jsonrpc": "2.0", "id": None, "result": 42}])
        client = make_client(transport)
        await client.authenticate()
        # Authenticated — list_projects should succeed (uid is stored internally).
        # We verify by checking that a subsequent call_kw does not re-auth unnecessarily.
        # Direct UID check: inspect _uid attribute (private but verifiable).
        assert client._uid == 42

    async def test_authenticate_raises_auth_error_when_uid_is_false(self):
        """authenticate() must raise AuthError when Odoo returns uid=False."""
        transport = make_transport([{"jsonrpc": "2.0", "id": None, "result": False}])
        client = make_client(transport)
        with pytest.raises(AuthError):
            await client.authenticate()


# ---------------------------------------------------------------------------
# list_projects — happy path
# ---------------------------------------------------------------------------


class TestListProjects:
    async def test_happy_path_returns_list_of_dicts(self):
        """list_projects() must return the list from the Odoo JSON-RPC result."""
        projects_payload = [{"id": 1, "name": "My Project"}, {"id": 2, "name": "Other"}]
        # First response = authenticate → uid=1, second = list_projects result
        transport = make_transport([
            {"jsonrpc": "2.0", "id": None, "result": 1},           # authenticate
            {"jsonrpc": "2.0", "id": None, "result": projects_payload},  # list_projects
        ])
        client = make_client(transport)
        await client.authenticate()
        result = await client.list_projects()
        assert len(result) == 2
        assert result[0]["id"] == 1
        assert result[0]["name"] == "My Project"

    async def test_empty_result_returns_empty_list(self):
        """list_projects() with an empty Odoo result must return []."""
        transport = make_transport([
            {"jsonrpc": "2.0", "id": None, "result": 1},   # authenticate
            {"jsonrpc": "2.0", "id": None, "result": []},  # list_projects → empty
        ])
        client = make_client(transport)
        await client.authenticate()
        result = await client.list_projects()
        assert result == []

    async def test_filters_by_authenticated_uid(self):
        """list_projects() must filter projects to those where the user is a member."""
        import json

        recorded: list[bytes] = []

        def handler(request: httpx.Request) -> httpx.Response:
            recorded.append(request.content)
            body = json.loads(request.content)
            call_num = len(recorded)
            if call_num == 1:
                # authenticate → return uid 42
                return httpx.Response(200, json={"jsonrpc": "2.0", "id": None, "result": 42})
            # list_projects call
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": None, "result": []})

        transport = httpx.MockTransport(handler)
        client = make_client(transport)
        await client.authenticate()
        await client.list_projects()

        # Inspect the second request (list_projects) for the uid filter
        second = json.loads(recorded[1])
        # execute_kw args: [db, uid, api_key, model, method, args_list, kwargs]
        domain = second["params"]["args"][6]["domain"]
        assert ["favorite_user_ids", "in", [42]] in domain


# ---------------------------------------------------------------------------
# list_tasks — happy path
# ---------------------------------------------------------------------------


class TestListTasks:
    async def test_happy_path_returns_tasks_for_project(self):
        """list_tasks(project_id) must return tasks filtered by that project."""
        tasks_payload = [
            {"id": 10, "name": "Task A"},
            {"id": 11, "name": "Task B"},
        ]
        transport = make_transport([
            {"jsonrpc": "2.0", "id": None, "result": 1},             # authenticate
            {"jsonrpc": "2.0", "id": None, "result": tasks_payload}, # list_tasks
        ])
        client = make_client(transport)
        await client.authenticate()
        result = await client.list_tasks(project_id=5)
        assert len(result) == 2
        assert result[0]["id"] == 10
        assert result[0]["name"] == "Task A"


# ---------------------------------------------------------------------------
# create_task — idempotency and new creation
# ---------------------------------------------------------------------------


class TestCreateTask:
    async def test_idempotent_returns_existing_task_without_creating(self):
        """create_task() must return the existing task when one already exists.

        Sequence: authenticate → search_read (returns existing) → no create call.
        The returned dict must contain the existing task's id and name.
        """
        existing_task = {"id": 99, "name": "Existing Task"}
        transport = make_transport([
            {"jsonrpc": "2.0", "id": None, "result": 1},              # authenticate
            {"jsonrpc": "2.0", "id": None, "result": [existing_task]},# search_read → found
        ])
        client = make_client(transport)
        await client.authenticate()
        result = await client.create_task(project_id=5, name="Existing Task")
        assert result["id"] == 99
        assert result["name"] == "Existing Task"

    async def test_new_task_creates_and_returns_new_dict(self):
        """create_task() must call create when search returns empty and return new id."""
        new_id = 200
        transport = make_transport([
            {"jsonrpc": "2.0", "id": None, "result": 1},   # authenticate
            {"jsonrpc": "2.0", "id": None, "result": []},  # search_read → empty
            {"jsonrpc": "2.0", "id": None, "result": new_id},  # create → new id
        ])
        client = make_client(transport)
        await client.authenticate()
        result = await client.create_task(project_id=5, name="Brand New Task")
        assert result["id"] == new_id
        assert result["name"] == "Brand New Task"


# ---------------------------------------------------------------------------
# create_timesheet_entry — happy path
# ---------------------------------------------------------------------------


class TestCreateTimesheetEntry:
    async def test_happy_path_returns_entry_id(self):
        """create_timesheet_entry() must return the int id from the create result."""
        entry_id = 777
        transport = make_transport([
            {"jsonrpc": "2.0", "id": None, "result": 1},        # authenticate
            {"jsonrpc": "2.0", "id": None, "result": entry_id}, # create → entry id
        ])
        client = make_client(transport)
        await client.authenticate()
        result = await client.create_timesheet_entry(
            project_id=5,
            task_id=10,
            hours=1.5,
            description="worked on login",
            date="2026-04-30",
        )
        assert result == entry_id

    async def test_negative_hours_raises_value_error(self):
        """Negative hours must raise ValueError before any HTTP call."""
        calls: list[int] = []
        transport = counting_transport(
            {"jsonrpc": "2.0", "id": None, "result": 999},
            calls=calls,
        )
        client = make_client(transport)
        with pytest.raises(ValueError, match="hours"):
            await client.create_timesheet_entry(
                project_id=5,
                task_id=10,
                hours=-1.0,
                description="negative",
                date="2026-04-30",
            )
        # No HTTP request must have been made
        assert len(calls) == 0


# ---------------------------------------------------------------------------
# 401 retry — raises AuthError after exactly 2 HTTP calls
# ---------------------------------------------------------------------------


class TestRetryOn401:
    async def test_401_triggers_one_auth_retry_then_raises_auth_error(self):
        """401 from call_kw triggers one re-authenticate attempt.

        Retry sequence (all mocked to return 401):
          Call #1: list_projects → POST /web/dataset/call_kw → HTTP 401
          Call #2: re-authenticate → POST /web/session/authenticate → HTTP 401
          → AuthError raised

        Total HTTP requests = exactly 2.
        """
        calls: list[int] = []
        transport = counting_transport((401, {}), calls=calls)
        client = OdooClient(
            url="http://odoo.test",
            db="test-db",
            user="user@test.com",
            api_key="secret_key",
            transport=transport,
        )
        # Pre-set uid so we skip the initial authenticate step and go straight
        # to list_projects hitting call_kw.
        client._uid = 1  # type: ignore[attr-defined]
        with pytest.raises(AuthError):
            await client.list_projects()
        # Exactly 2 HTTP calls: 1 for list_projects (call_kw) + 1 for re-auth
        assert len(calls) == 2


# ---------------------------------------------------------------------------
# API error in result → OdooError
# ---------------------------------------------------------------------------


class TestApiErrorRaisesOdooError:
    async def test_error_key_in_result_raises_odoo_error(self):
        """JSON-RPC error in result body must raise OdooError."""
        error_payload = {
            "jsonrpc": "2.0",
            "id": None,
            "error": {
                "code": 200,
                "message": "Odoo Server Error",
                "data": {"message": "something went wrong"},
            },
        }
        transport = make_transport([
            {"jsonrpc": "2.0", "id": None, "result": 1},  # authenticate
            error_payload,                                  # list_projects → error
        ])
        client = make_client(transport)
        await client.authenticate()
        with pytest.raises(OdooError):
            await client.list_projects()

    async def test_odoo_error_message_does_not_contain_api_key(self):
        """OdooError raised from an API error must NOT include the api_key in its message."""
        api_key = "super_secret_api_key_123"
        error_payload = {
            "jsonrpc": "2.0",
            "id": None,
            "error": {
                "code": 200,
                "message": "Odoo Server Error",
                "data": {"message": "something went wrong"},
            },
        }
        transport = make_transport([
            {"jsonrpc": "2.0", "id": None, "result": 1},  # authenticate
            error_payload,                                  # list_projects → error
        ])
        client = OdooClient(
            url="http://odoo.test",
            db="test-db",
            user="user@test.com",
            api_key=api_key,
            transport=transport,
        )
        await client.authenticate()
        try:
            await client.list_projects()
            pytest.fail("Expected OdooError was not raised")
        except OdooError as exc:
            assert api_key not in str(exc), (
                f"api_key leaked into OdooError message: {str(exc)!r}"
            )


# ---------------------------------------------------------------------------
# list_my_tasks — Phase 2
# ---------------------------------------------------------------------------


class TestListMyTasks:
    async def test_happy_path_sends_correct_domain_and_unpacks_many2one(self):
        """list_my_tasks() must use domain [["user_ids","in",[uid]]] and unpack
        project_id from Odoo's Many2one [id, name] tuple into separate fields."""
        recorded: list[bytes] = []

        tasks_payload = [
            {"id": 10, "name": "Build parser", "project_id": [5, "Project Alpha"]},
            {"id": 11, "name": "Write docs",   "project_id": [5, "Project Alpha"]},
        ]

        def handler(request: httpx.Request) -> httpx.Response:
            recorded.append(request.content)
            call_num = len(recorded)
            if call_num == 1:
                return httpx.Response(200, json={"jsonrpc": "2.0", "id": None, "result": 42})
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": None, "result": tasks_payload})

        transport = httpx.MockTransport(handler)
        client = make_client(transport)
        await client.authenticate()
        result = await client.list_my_tasks()

        # Domain check
        second = json.loads(recorded[1])
        domain = second["params"]["args"][6]["domain"]
        assert ["user_ids", "in", [42]] in domain

        # Return shape check — Many2one tuple must be unpacked
        assert len(result) == 2
        assert result[0]["id"] == 10
        assert result[0]["name"] == "Build parser"
        assert result[0]["project_id"] == 5
        assert result[0]["project_name"] == "Project Alpha"
        assert result[1]["project_id"] == 5
        assert result[1]["project_name"] == "Project Alpha"

    async def test_no_assigned_tasks_returns_empty_list(self):
        """list_my_tasks() with zero assigned tasks must return [] without error."""
        transport = make_transport([
            {"jsonrpc": "2.0", "id": None, "result": 1},   # authenticate
            {"jsonrpc": "2.0", "id": None, "result": []},  # list_my_tasks → empty
        ])
        client = make_client(transport)
        await client.authenticate()
        result = await client.list_my_tasks()
        assert result == []

    async def test_missing_user_ids_field_raises_odoo_error(self):
        """list_my_tasks() must raise OdooError referencing user_ids and Odoo 16/17 CE
        when the server schema does not expose the user_ids field."""
        error_payload = {
            "jsonrpc": "2.0",
            "id": None,
            "error": {
                "code": 200,
                "message": "Odoo Server Error",
                "data": {"message": "Invalid field 'user_ids' on model 'project.task'"},
            },
        }
        transport = make_transport([
            {"jsonrpc": "2.0", "id": None, "result": 1},  # authenticate
            error_payload,                                  # list_my_tasks → error
        ])
        client = make_client(transport)
        await client.authenticate()
        with pytest.raises(OdooError) as exc_info:
            await client.list_my_tasks()
        msg = str(exc_info.value)
        assert "user_ids" in msg
        assert "16" in msg or "17" in msg


# ---------------------------------------------------------------------------
# update_task_description — happy path, not_found, empty description
# ---------------------------------------------------------------------------


class TestUpdateTaskDescription:
    async def test_happy_path_issues_write_and_returns_true(self):
        """update_task_description() must issue search_read then write and return True.

        Sequence: authenticate → search_read (found) → write.
        HIGHEST-VALUE assertion: the write request carries the exact payload shape:
        params["args"][4] == "write", params["args"][5] == [[task_id], {"description": desc}].
        """
        recorded: list[bytes] = []

        def handler(request: httpx.Request) -> httpx.Response:
            recorded.append(request.content)
            call_num = len(recorded)
            if call_num == 1:
                # authenticate
                return httpx.Response(200, json={"jsonrpc": "2.0", "id": None, "result": 1})
            if call_num == 2:
                # search_read → task found
                return httpx.Response(200, json={"jsonrpc": "2.0", "id": None, "result": [{"id": 10}]})
            # write → True
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": None, "result": True})

        transport = httpx.MockTransport(handler)
        client = make_client(transport)
        await client.authenticate()
        result = await client.update_task_description(10, "new desc")

        assert result is True
        assert len(recorded) == 3

        # Verify the write request shape on the wire
        third = json.loads(recorded[2])
        assert third["params"]["args"][4] == "write"
        assert third["params"]["args"][5] == [[10], {"description": "new desc"}]

    async def test_not_found_returns_false_and_issues_no_write(self):
        """update_task_description() must return False and issue NO write when task is absent.

        Sequence: authenticate → search_read (empty) — no third request.
        Assert request count == 2 AND no recorded body has args[4] == "write".
        (make_transport cycles responses, so count alone cannot prove write suppression.)
        """
        recorded: list[bytes] = []

        def handler(request: httpx.Request) -> httpx.Response:
            recorded.append(request.content)
            call_num = len(recorded)
            if call_num == 1:
                # authenticate
                return httpx.Response(200, json={"jsonrpc": "2.0", "id": None, "result": 1})
            # search_read → empty (task not found)
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": None, "result": []})

        transport = httpx.MockTransport(handler)
        client = make_client(transport)
        await client.authenticate()
        result = await client.update_task_description(999, "some text")

        assert result is False
        assert len(recorded) == 2

        # Belt-and-suspenders: confirm no recorded request used "write"
        for raw in recorded:
            body = json.loads(raw)
            args = body["params"].get("args", [])
            # execute_kw args[4] is the Odoo method; only present when len >= 5
            if len(args) >= 5:
                assert args[4] != "write", "write must NOT be issued when task is not found"

    async def test_empty_description_still_issues_write(self):
        """update_task_description() with description="" must still issue write and return True.

        Empty string is a valid clear/reset — no validation applied.
        Assert: returns True, 3 requests, write args carry empty description.
        """
        recorded: list[bytes] = []

        def handler(request: httpx.Request) -> httpx.Response:
            recorded.append(request.content)
            call_num = len(recorded)
            if call_num == 1:
                return httpx.Response(200, json={"jsonrpc": "2.0", "id": None, "result": 1})
            if call_num == 2:
                return httpx.Response(200, json={"jsonrpc": "2.0", "id": None, "result": [{"id": 10}]})
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": None, "result": True})

        transport = httpx.MockTransport(handler)
        client = make_client(transport)
        await client.authenticate()
        result = await client.update_task_description(10, "")

        assert result is True
        assert len(recorded) == 3

        third = json.loads(recorded[2])
        assert third["params"]["args"][4] == "write"
        assert third["params"]["args"][5] == [[10], {"description": ""}]


# ---------------------------------------------------------------------------
# get_subtasks — hierarchy: parent + children
# ---------------------------------------------------------------------------


class TestGetSubtasks:
    async def test_happy_path_returns_parent_and_subtasks(self):
        """get_subtasks() must return parent_id, parent_name, and subtask details.

        Sequence: authenticate → search_read (task hierarchy) → search_read (children).
        parent_id comes back as a [id, name] Many2one tuple; child_ids as flat ints.
        """
        hierarchy_payload = [{
            "id": 10,
            "parent_id": [5, "Parent Task"],
            "child_ids": [20, 21],
        }]
        children_payload = [
            {"id": 20, "name": "Child A", "stage_id": [3, "To Do"]},
            {"id": 21, "name": "Child B", "stage_id": [4, "En Proceso"]},
        ]
        transport = make_transport([
            {"jsonrpc": "2.0", "id": None, "result": 1},                  # authenticate
            {"jsonrpc": "2.0", "id": None, "result": hierarchy_payload},  # search task
            {"jsonrpc": "2.0", "id": None, "result": children_payload},   # search children
        ])
        client = make_client(transport)
        await client.authenticate()
        result = await client.get_subtasks(10)

        assert result["task_id"] == 10
        assert result["parent_id"] == 5
        assert result["parent_name"] == "Parent Task"
        assert len(result["subtasks"]) == 2
        assert result["subtasks"][0] == {"id": 20, "name": "Child A", "stage": "To Do"}
        assert result["subtasks"][1] == {"id": 21, "name": "Child B", "stage": "En Proceso"}

    async def test_task_with_no_parent_and_no_children(self):
        """get_subtasks() with parent_id=False and child_ids=[] must return None parent and empty subtasks.

        Only ONE search_read must be issued (no second call for children).
        """
        recorded: list[bytes] = []

        def handler(request: httpx.Request) -> httpx.Response:
            recorded.append(request.content)
            call_num = len(recorded)
            if call_num == 1:
                return httpx.Response(200, json={"jsonrpc": "2.0", "id": None, "result": 1})
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": None, "result": [
                {"id": 10, "parent_id": False, "child_ids": []}
            ]})

        transport = httpx.MockTransport(handler)
        client = make_client(transport)
        await client.authenticate()
        result = await client.get_subtasks(10)

        assert result["parent_id"] is None
        assert result["parent_name"] is None
        assert result["subtasks"] == []
        # Only 2 calls: authenticate + one search_read (no second call for empty children)
        assert len(recorded) == 2

    async def test_not_found_returns_empty_dict(self):
        """get_subtasks() must return {} when the task does not exist (mirrors get_task_detail)."""
        transport = make_transport([
            {"jsonrpc": "2.0", "id": None, "result": 1},  # authenticate
            {"jsonrpc": "2.0", "id": None, "result": []}, # search_read → not found
        ])
        client = make_client(transport)
        await client.authenticate()
        result = await client.get_subtasks(999)
        assert result == {}


# ---------------------------------------------------------------------------
# set_parent_task — reparenting
# ---------------------------------------------------------------------------


class TestSetParentTask:
    async def test_happy_path_issues_write_with_parent_id(self):
        """set_parent_task() must issue search_read then write {"parent_id": id} and return True.

        Assert on the wire: write args[5] == [[task_id], {"parent_id": parent_id}].
        """
        recorded: list[bytes] = []

        def handler(request: httpx.Request) -> httpx.Response:
            recorded.append(request.content)
            call_num = len(recorded)
            if call_num == 1:
                return httpx.Response(200, json={"jsonrpc": "2.0", "id": None, "result": 1})
            if call_num == 2:
                return httpx.Response(200, json={"jsonrpc": "2.0", "id": None, "result": [{"id": 10}]})
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": None, "result": True})

        transport = httpx.MockTransport(handler)
        client = make_client(transport)
        await client.authenticate()
        result = await client.set_parent_task(10, 5)

        assert result is True
        assert len(recorded) == 3
        third = json.loads(recorded[2])
        assert third["params"]["args"][4] == "write"
        assert third["params"]["args"][5] == [[10], {"parent_id": 5}]

    async def test_clear_parent_writes_false_to_odoo(self):
        """set_parent_task(task_id, None) must write {"parent_id": False} (Odoo clears Many2one with False).

        Assert on the wire: write args[5] == [[task_id], {"parent_id": False}].
        No "write" with None must appear.
        """
        recorded: list[bytes] = []

        def handler(request: httpx.Request) -> httpx.Response:
            recorded.append(request.content)
            call_num = len(recorded)
            if call_num == 1:
                return httpx.Response(200, json={"jsonrpc": "2.0", "id": None, "result": 1})
            if call_num == 2:
                return httpx.Response(200, json={"jsonrpc": "2.0", "id": None, "result": [{"id": 10}]})
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": None, "result": True})

        transport = httpx.MockTransport(handler)
        client = make_client(transport)
        await client.authenticate()
        result = await client.set_parent_task(10, None)

        assert result is True
        third = json.loads(recorded[2])
        assert third["params"]["args"][4] == "write"
        # Odoo Many2one is cleared with False, NOT None
        assert third["params"]["args"][5] == [[10], {"parent_id": False}]

    async def test_not_found_returns_false_and_no_write(self):
        """set_parent_task() must return False and issue no write when task is absent."""
        recorded: list[bytes] = []

        def handler(request: httpx.Request) -> httpx.Response:
            recorded.append(request.content)
            call_num = len(recorded)
            if call_num == 1:
                return httpx.Response(200, json={"jsonrpc": "2.0", "id": None, "result": 1})
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": None, "result": []})

        transport = httpx.MockTransport(handler)
        client = make_client(transport)
        await client.authenticate()
        result = await client.set_parent_task(999, 5)

        assert result is False
        assert len(recorded) == 2
        for raw in recorded:
            body = json.loads(raw)
            args = body["params"].get("args", [])
            if len(args) >= 5:
                assert args[4] != "write", "write must NOT be issued when task is not found"


# ---------------------------------------------------------------------------
# delete_task — guard + cascade + not_found
# ---------------------------------------------------------------------------


class TestDeleteTask:
    async def test_happy_path_no_children_calls_unlink(self):
        """delete_task() with no children must call unlink and return deleted status."""
        recorded: list[bytes] = []

        def handler(request: httpx.Request) -> httpx.Response:
            recorded.append(request.content)
            call_num = len(recorded)
            if call_num == 1:
                return httpx.Response(200, json={"jsonrpc": "2.0", "id": None, "result": 1})
            if call_num == 2:
                return httpx.Response(200, json={"jsonrpc": "2.0", "id": None, "result": [
                    {"id": 10, "child_ids": []}
                ]})
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": None, "result": True})

        transport = httpx.MockTransport(handler)
        client = make_client(transport)
        await client.authenticate()
        result = await client.delete_task(10)

        assert result == {"status": "deleted", "task_id": 10}
        # Verify unlink was called on the wire
        third = json.loads(recorded[2])
        assert third["params"]["args"][4] == "unlink"
        assert third["params"]["args"][5] == [[10]]

    async def test_has_subtasks_without_cascade_refuses_deletion(self):
        """delete_task() with children and cascade=False must return has_subtasks and NOT call unlink.

        This is the footgun guard: never silently delete a parent with children.
        Assert on the wire: no request with args[4]=='unlink' appears.
        """
        recorded: list[bytes] = []

        def handler(request: httpx.Request) -> httpx.Response:
            recorded.append(request.content)
            call_num = len(recorded)
            if call_num == 1:
                return httpx.Response(200, json={"jsonrpc": "2.0", "id": None, "result": 1})
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": None, "result": [
                {"id": 10, "child_ids": [20, 21]}
            ]})

        transport = httpx.MockTransport(handler)
        client = make_client(transport)
        await client.authenticate()
        result = await client.delete_task(10, cascade=False)

        assert result["status"] == "has_subtasks"
        assert result["child_count"] == 2
        assert result["child_ids"] == [20, 21]

        # Belt-and-suspenders: no unlink must have been issued
        for raw in recorded:
            body = json.loads(raw)
            args = body["params"].get("args", [])
            if len(args) >= 5:
                assert args[4] != "unlink", "unlink must NOT be issued when task has children without cascade"

    async def test_has_subtasks_with_cascade_calls_unlink(self):
        """delete_task() with children and cascade=True must call unlink."""
        transport = make_transport([
            {"jsonrpc": "2.0", "id": None, "result": 1},                                        # authenticate
            {"jsonrpc": "2.0", "id": None, "result": [{"id": 10, "child_ids": [20, 21]}]},      # search_read
            {"jsonrpc": "2.0", "id": None, "result": True},                                     # unlink
        ])
        client = make_client(transport)
        await client.authenticate()
        result = await client.delete_task(10, cascade=True)
        assert result == {"status": "deleted", "task_id": 10}

    async def test_not_found_returns_not_found_dict(self):
        """delete_task() must return not_found when task does not exist."""
        transport = make_transport([
            {"jsonrpc": "2.0", "id": None, "result": 1},  # authenticate
            {"jsonrpc": "2.0", "id": None, "result": []}, # search_read → empty
        ])
        client = make_client(transport)
        await client.authenticate()
        result = await client.delete_task(999)
        assert result == {"status": "not_found", "task_id": 999}


# ---------------------------------------------------------------------------
# update_task_stage — stage resolution + task write
# ---------------------------------------------------------------------------


class TestUpdateTaskStage:
    async def test_happy_path_resolves_stage_and_writes_stage_id(self):
        """update_task_stage() must resolve stage name → id then write stage_id on the task.

        Sequence: authenticate → search stage → search task → write.
        Assert on the wire: write args[5] == [[task_id], {"stage_id": stage_id}].
        """
        recorded: list[bytes] = []

        def handler(request: httpx.Request) -> httpx.Response:
            recorded.append(request.content)
            call_num = len(recorded)
            if call_num == 1:
                return httpx.Response(200, json={"jsonrpc": "2.0", "id": None, "result": 1})
            if call_num == 2:
                # stage search
                return httpx.Response(200, json={"jsonrpc": "2.0", "id": None, "result": [{"id": 7, "name": "En Proceso"}]})
            if call_num == 3:
                # task existence check
                return httpx.Response(200, json={"jsonrpc": "2.0", "id": None, "result": [{"id": 10}]})
            # write
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": None, "result": True})

        transport = httpx.MockTransport(handler)
        client = make_client(transport)
        await client.authenticate()
        result = await client.update_task_stage(10, "En Proceso")

        assert result == {"status": "ok", "task_id": 10, "stage": "En Proceso"}
        fourth = json.loads(recorded[3])
        assert fourth["params"]["args"][4] == "write"
        assert fourth["params"]["args"][5] == [[10], {"stage_id": 7}]

    async def test_stage_not_found_returns_stage_not_found_dict(self):
        """update_task_stage() must return stage_not_found when no matching stage exists.

        No task lookup or write must occur.
        """
        recorded: list[bytes] = []

        def handler(request: httpx.Request) -> httpx.Response:
            recorded.append(request.content)
            call_num = len(recorded)
            if call_num == 1:
                return httpx.Response(200, json={"jsonrpc": "2.0", "id": None, "result": 1})
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": None, "result": []})

        transport = httpx.MockTransport(handler)
        client = make_client(transport)
        await client.authenticate()
        result = await client.update_task_stage(10, "Nonexistent Stage")

        assert result == {"status": "stage_not_found", "stage": "Nonexistent Stage"}
        # Only 2 calls: authenticate + stage search
        assert len(recorded) == 2
        for raw in recorded:
            body = json.loads(raw)
            args = body["params"].get("args", [])
            if len(args) >= 5:
                assert args[4] != "write", "write must NOT be issued when stage is not found"

    async def test_task_not_found_returns_not_found_dict(self):
        """update_task_stage() must return not_found when stage resolves but task is absent."""
        transport = make_transport([
            {"jsonrpc": "2.0", "id": None, "result": 1},                             # authenticate
            {"jsonrpc": "2.0", "id": None, "result": [{"id": 7, "name": "To Do"}]},  # stage found
            {"jsonrpc": "2.0", "id": None, "result": []},                             # task not found
        ])
        client = make_client(transport)
        await client.authenticate()
        result = await client.update_task_stage(999, "To Do")
        assert result == {"status": "not_found", "task_id": 999}


# ---------------------------------------------------------------------------
# list_my_hours_today — timesheet entries for the current user, today
# ---------------------------------------------------------------------------


class TestListMyHoursToday:
    async def test_maps_raw_rows_to_correct_shape(self):
        """list_my_hours_today() must map raw account.analytic.line rows to the
        expected shape: hours from unit_amount, employee from employee_id[1],
        task_id/task_id_num from task_id Many2one, project/project_id_num from project_id Many2one.

        Setup: 2 rows across 2 different tasks/projects.
        Assert: all fields are correctly unwrapped.
        """
        from datetime import date

        today = date.today().isoformat()
        raw_rows = [
            {
                "id": 101,
                "date": today,
                "unit_amount": 1.5,
                "name": "worked on feature",
                "employee_id": [7, "Joel German"],
                "task_id": [10, "Build parser"],
                "project_id": [5, "Project Alpha"],
            },
            {
                "id": 102,
                "date": today,
                "unit_amount": 2.0,
                "name": "wrote tests",
                "employee_id": [7, "Joel German"],
                "task_id": [11, "Write docs"],
                "project_id": [5, "Project Alpha"],
            },
        ]

        transport = make_transport([
            {"jsonrpc": "2.0", "id": None, "result": 42},      # authenticate → uid=42
            {"jsonrpc": "2.0", "id": None, "result": raw_rows}, # search_read
        ])
        client = make_client(transport)
        await client.authenticate()
        result = await client.list_my_hours_today()

        assert len(result) == 2

        # First entry
        assert result[0]["id"] == 101
        assert result[0]["date"] == today
        assert result[0]["hours"] == 1.5
        assert result[0]["description"] == "worked on feature"
        assert result[0]["employee"] == "Joel German"
        assert result[0]["task_id"] == "Build parser"
        assert result[0]["task_id_num"] == 10
        assert result[0]["project"] == "Project Alpha"
        assert result[0]["project_id_num"] == 5

        # Second entry
        assert result[1]["id"] == 102
        assert result[1]["hours"] == 2.0
        assert result[1]["task_id"] == "Write docs"
        assert result[1]["task_id_num"] == 11

    async def test_domain_includes_uid_and_today(self):
        """list_my_hours_today() must send domain [["user_id","=",uid],["date","=",today]]."""
        from datetime import date

        recorded: list[bytes] = []

        def handler(request: httpx.Request) -> httpx.Response:
            recorded.append(request.content)
            call_num = len(recorded)
            if call_num == 1:
                return httpx.Response(200, json={"jsonrpc": "2.0", "id": None, "result": 42})
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": None, "result": []})

        transport = httpx.MockTransport(handler)
        client = make_client(transport)
        await client.authenticate()
        await client.list_my_hours_today()

        # Inspect search_read request
        second = json.loads(recorded[1])
        domain = second["params"]["args"][6]["domain"]

        today = date.today().isoformat()
        assert ["user_id", "=", 42] in domain
        assert ["date", "=", today] in domain

    async def test_none_many2one_fields_fall_back_to_none(self):
        """list_my_hours_today() with False/None task_id and project_id must return None values."""
        from datetime import date

        today = date.today().isoformat()
        raw_rows = [
            {
                "id": 103,
                "date": today,
                "unit_amount": 0.5,
                "name": "misc work",
                "employee_id": False,
                "task_id": False,
                "project_id": False,
            },
        ]
        transport = make_transport([
            {"jsonrpc": "2.0", "id": None, "result": 1},
            {"jsonrpc": "2.0", "id": None, "result": raw_rows},
        ])
        client = make_client(transport)
        await client.authenticate()
        result = await client.list_my_hours_today()

        assert len(result) == 1
        assert result[0]["task_id"] is None
        assert result[0]["task_id_num"] is None
        assert result[0]["project"] is None
        assert result[0]["project_id_num"] is None
        assert result[0]["employee"] == ""
