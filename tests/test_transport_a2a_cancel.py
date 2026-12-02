"""Cancelling a running task on the a2a transport (cabal issue 508)."""

import asyncio
import sys

import pytest

fastapi = pytest.importorskip("fastapi")
import httpx  # noqa: E402

from daedalus.task import Task  # noqa: E402
from daedalus.transports.a2a import build_a2a_app  # noqa: E402
from tests.test_transport_a2a_ownership import TokenVerifier, as_  # noqa: E402


class SlowHandler:
    """Runs a child process and waits on it, the way a Claude Code run does,
    killing it when cancelled, as the exec builtin and the SDK stream do."""

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.proc: asyncio.subprocess.Process | None = None

    async def handle_task(self, task: Task) -> Task:
        self.proc = await asyncio.create_subprocess_exec(
            sys.executable, "-c", "import time; time.sleep(60)"
        )
        self.started.set()
        try:
            await self.proc.wait()
        except asyncio.CancelledError:
            self.proc.kill()
            await self.proc.wait()
            raise
        return task.reply("done")


def _envelope(task_id: str) -> dict:
    return {
        "id": task_id,
        "status": {"message": {"role": "user", "parts": [{"kind": "text", "text": "work"}]}},
    }


@pytest.fixture()
def handler():
    return SlowHandler()


@pytest.fixture()
async def client(handler):
    app = build_a2a_app(handler, verifier=TokenVerifier())
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as c:
        yield c


async def test_a_cancel_stops_the_running_task_and_its_process(client, handler):
    dispatch = asyncio.create_task(
        client.post("/a2a/tasks", json=_envelope("t-1"), headers=as_("alice"))
    )
    await asyncio.wait_for(handler.started.wait(), 5)

    resp = await client.post("/a2a/tasks/t-1/cancel", headers=as_("alice"))

    assert resp.status_code == 200, resp.text
    assert resp.json()["status"]["state"] == "canceled"
    assert handler.proc is not None and handler.proc.returncode is not None  # the child is gone
    answered = await asyncio.wait_for(dispatch, 5)
    assert answered.json()["status"]["state"] == "canceled"
    got = await client.post(
        "/",
        json={"jsonrpc": "2.0", "id": 1, "method": "tasks/get", "params": {"id": "t-1"}},
        headers=as_("alice"),
    )
    assert got.json()["result"]["status"]["state"] == "canceled"


async def test_only_the_tasks_owner_can_cancel_it(client, handler):
    dispatch = asyncio.create_task(
        client.post("/a2a/tasks", json=_envelope("t-2"), headers=as_("alice"))
    )
    await asyncio.wait_for(handler.started.wait(), 5)

    resp = await client.post("/a2a/tasks/t-2/cancel", headers=as_("bob"))

    assert resp.status_code == 404
    assert handler.proc is not None and handler.proc.returncode is None  # still running
    await client.post("/a2a/tasks/t-2/cancel", headers=as_("alice"))
    await asyncio.wait_for(dispatch, 5)


async def test_an_unknown_task_cannot_be_canceled(client):
    assert (await client.post("/a2a/tasks/nope/cancel", headers=as_("alice"))).status_code == 404


async def test_tasks_cancel_over_json_rpc(client, handler):
    dispatch = asyncio.create_task(
        client.post("/a2a/tasks", json=_envelope("t-3"), headers=as_("alice"))
    )
    await asyncio.wait_for(handler.started.wait(), 5)

    def rpc(task_id):
        body = {"jsonrpc": "2.0", "id": 1, "method": "tasks/cancel", "params": {"id": task_id}}
        return client.post("/", json=body, headers=as_("alice"))

    assert (await rpc("t-3")).json()["result"]["status"]["state"] == "canceled"
    await asyncio.wait_for(dispatch, 5)
    again = (await rpc("t-3")).json()
    assert (
        again["error"]["code"] == -32602
        and "is not running; it is canceled" in again["error"]["message"]
    )


async def test_a_finished_task_cannot_be_canceled(client, handler):
    dispatch = asyncio.create_task(
        client.post("/a2a/tasks", json=_envelope("t-4"), headers=as_("alice"))
    )
    await asyncio.wait_for(handler.started.wait(), 5)
    await client.post("/a2a/tasks/t-4/cancel", headers=as_("alice"))
    await asyncio.wait_for(dispatch, 5)

    again = await client.post("/a2a/tasks/t-4/cancel", headers=as_("alice"))

    assert again.status_code == 409
    assert "is not running; it is canceled" in again.json()["error"]


async def test_a_handler_cancelled_before_it_starts_still_ends_its_task(
    client, handler, monkeypatch
):
    # PR 301 review: a cancel or disconnect in the loop turn before the job's
    # first step skipped run_handler's except and left the task SUBMITTED.
    from daedalus.transports import a2a

    def start_cancelled(coro):
        job = asyncio.ensure_future(coro)
        job.cancel()
        return job

    monkeypatch.setattr(a2a, "_start_handler", start_cancelled)
    with pytest.raises(asyncio.CancelledError):  # the request itself ends cancelled
        await client.post("/a2a/tasks", json=_envelope("t-5"), headers=as_("alice"))
    monkeypatch.undo()
    got = await client.post(
        "/",
        json={"jsonrpc": "2.0", "id": 1, "method": "tasks/get", "params": {"id": "t-5"}},
        headers=as_("alice"),
    )
    status = got.json()["result"]["status"]
    assert status["state"] == "failed"
    assert not handler.started.is_set()
