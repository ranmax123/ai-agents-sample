"""Control panel: one screen for worker health, queues, missions and results.

Reads Temporal directly (no one writes status reports) plus the supervisor's state file.

    seo_worker\\.venv\\Scripts\\python -m uvicorn panel.app:app --port 8600
"""
from __future__ import annotations

import asyncio
import json
import socket
import time
from datetime import datetime, timezone
from pathlib import Path

import psutil
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel
from temporalio.api.enums.v1 import TaskQueueType
from temporalio.api.workflowservice.v1 import (
    DescribeTaskQueueRequest,
    ListWorkersRequest,
)
from temporalio.api.taskqueue.v1 import TaskQueue
from temporalio.client import Client, WorkflowExecutionStatus
from temporalio.common import WorkflowIDConflictPolicy, WorkflowIDReusePolicy
from temporalio.exceptions import WorkflowAlreadyStartedError

from seo_worker import shared
from seo_worker.cli_runner import kill_tree
from seo_worker.shared import MissionInput
from seo_worker.start_mission import workflow_id

app = FastAPI(title="Worker panel")
STATIC = Path(__file__).parent / "static"
QUEUES = [shared.TASK_QUEUE, shared.RESEARCH_TASK_QUEUE]
_client: Client | None = None


async def client() -> Client:
    global _client
    if _client is None:
        _client = await Client.connect(shared.TEMPORAL_ADDRESS, namespace=shared.TEMPORAL_NAMESPACE)
    return _client


def _ago(ts) -> float | None:
    """Seconds since a protobuf Timestamp or datetime."""
    if ts is None:
        return None
    if hasattr(ts, "ToDatetime"):
        if not ts.seconds:
            return None
        ts = ts.ToDatetime(tzinfo=timezone.utc)
    return round((datetime.now(timezone.utc) - ts).total_seconds(), 1)


def _supervisor() -> dict:
    try:
        s = json.loads(shared.SUPERVISOR_STATE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"running": False, "workers": []}
    s["running"] = time.time() - s.get("updated_at", 0) < 5
    for w in s["workers"]:
        w["pids"], w["frozen"] = [], False
        try:
            procs = [psutil.Process(w["pid"])] + psutil.Process(w["pid"]).children(True) if w["pid"] else []
            w["pids"] = [p.pid for p in procs]
            w["frozen"] = any(p.status() == psutil.STATUS_STOPPED for p in procs)
        except psutil.Error:
            pass
    return s


def _verdicts() -> list[dict]:
    """Recent verifier decisions, newest first, from data/work/<mission>/round-N/verdict.json."""
    items = []
    for f in shared.WORK_DIR.glob("*/round-*/verdict.json"):
        try:
            v = json.loads(f.read_text(encoding="utf-8"))
            items.append({"mission": f.parent.parent.name, "round": f.parent.name.split("-")[1],
                          "accepted": v.get("accepted"), "by": v.get("by"), "problems": v.get("problems", [])[:3],
                          "ago": round(time.time() - f.stat().st_mtime, 1)})
        except (OSError, ValueError):
            pass
    return sorted(items, key=lambda d: d["ago"])[:10]


async def _workers(c: Client) -> list[dict]:
    out = []
    for q in QUEUES:
        resp = await c.workflow_service.list_workers(
            ListWorkersRequest(namespace=shared.TEMPORAL_NAMESPACE, query=f'TaskQueue="{q}"', page_size=100))
        for info in resp.workers_info:
            hb = info.worker_heartbeat
            act = hb.activity_task_slots_info
            pid = int(hb.host_info.process_id) if str(hb.host_info.process_id).isdigit() else None
            # Temporal keeps listing a dead worker until its entry expires. On this machine we can
            # check directly whether the process still exists; elsewhere we can't tell (None).
            alive = psutil.pid_exists(pid) if pid and hb.host_info.host_name == socket.gethostname() else None
            out.append({
                "alive": alive,
                "identity": hb.worker_identity, "queue": hb.task_queue,
                "pid": pid,  # the proto field is a string
                "status": {1: "running", 2: "shutting down", 3: "shut down"}.get(hb.status, "unknown"),
                "heartbeat_ago": _ago(hb.heartbeat_time),
                "slots_used": act.current_used_slots, "slots_free": act.current_available_slots,
                "processed": act.total_processed_tasks, "failed": act.total_failed_tasks,
            })
    out.sort(key=lambda w: (w["queue"], w["identity"]))
    return out


async def _queues(c: Client) -> list[dict]:
    out = []
    for q in QUEUES:
        row = {"queue": q}
        for kind, tt in (("activity", TaskQueueType.TASK_QUEUE_TYPE_ACTIVITY), ("workflow", TaskQueueType.TASK_QUEUE_TYPE_WORKFLOW)):
            r = await c.workflow_service.describe_task_queue(DescribeTaskQueueRequest(
                namespace=shared.TEMPORAL_NAMESPACE, task_queue=TaskQueue(name=q), task_queue_type=tt, report_stats=True))
            row[kind] = {"backlog": r.stats.approximate_backlog_count,
                         "backlog_age": r.stats.approximate_backlog_age.seconds,
                         "pollers": [{"identity": p.identity, "last_ago": _ago(p.last_access_time)} for p in r.pollers]}
        out.append(row)
    return out


async def _missions(c: Client) -> list[dict]:
    rows = []
    async for wf in c.list_workflows("WorkflowType='SEOAuditWorkflow' OR TaskQueue='openai-agents-task-queue'", limit=40):
        rows.append(wf)
    out = []
    for wf in rows:
        st = wf.status.name.lower() if wf.status else "unknown"
        try:
            topic = (await wf.memo()).get("topic")
        except Exception:
            topic = None
        m = {"id": wf.id, "type": wf.workflow_type, "status": st, "topic": topic, "started_ago": _ago(wf.start_time),
             "closed_ago": _ago(wf.close_time) if wf.close_time else None,
             "duration": round((wf.close_time - wf.start_time).total_seconds(), 1) if wf.close_time else None}
        h = c.get_workflow_handle(wf.id, run_id=wf.run_id)
        if wf.status == WorkflowExecutionStatus.RUNNING:
            if wf.workflow_type == "SEOAuditWorkflow":
                try:
                    m["live"] = await asyncio.wait_for(h.query("status"), 3)
                except Exception as e:  # worker down: the query can't be answered
                    m["live"] = {"phase": f"no worker answering ({type(e).__name__})"}
            d = await h.describe()
            m["pending"] = [{
                "activity": p.activity_type.name, "attempt": p.attempt, "state": p.state,
                "worker": p.last_worker_identity, "heartbeat_ago": _ago(p.last_heartbeat_time),
                "last_failure": p.last_failure.message if p.HasField("last_failure") else "",
                "next_try_in": (-_ago(p.next_attempt_schedule_time)) if p.HasField("next_attempt_schedule_time") and p.next_attempt_schedule_time.seconds else None,
            } for p in d.raw_description.pending_activities]
        elif wf.status == WorkflowExecutionStatus.FAILED and len([x for x in out if x["status"] == "failed"]) < 6:
            try:
                async for ev in h.fetch_history_events():
                    if ev.HasField("workflow_execution_failed_event_attributes"):
                        m["failure"] = ev.workflow_execution_failed_event_attributes.failure.message
            except Exception:
                pass
        out.append(m)
    return out


def _deliveries() -> list[dict]:
    items = []
    for f in shared.OUTBOX_DIR.glob("*/delivered.json"):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
            d["ago"] = round(time.time() - f.stat().st_mtime, 1)
            items.append(d)
        except (OSError, ValueError):
            pass
    return sorted(items, key=lambda d: d["ago"])[:10]


@app.get("/api/state")
async def state() -> dict:
    try:
        c = await client()
        workers, queues, missions = await asyncio.gather(_workers(c), _queues(c), _missions(c))
        err = None
    except Exception as e:
        workers, queues, missions, err = [], [], [], f"{type(e).__name__}: {e}"
    return {"temporal": shared.TEMPORAL_ADDRESS, "error": err, "now": time.time(), "workers": workers,
            "queues": queues, "missions": missions, "deliveries": _deliveries(), "verdicts": _verdicts(),
            "supervisor": _supervisor(),
            "temporal_ui": f"http://localhost:{int(shared.TEMPORAL_ADDRESS.rsplit(':', 1)[1]) + 1000}"}


class MissionReq(BaseModel):
    url: str
    mission_id: str | None = None
    defect: bool = False
    stall: bool = False


@app.post("/api/missions")
async def start_mission(r: MissionReq) -> dict:
    mid = r.mission_id or f"m-{int(time.time())}"
    try:
        h = await (await client()).start_workflow(
            "SEOAuditWorkflow", MissionInput(mid, r.url, inject_defect=r.defect, stall_first_attempt=r.stall),
            id=workflow_id(mid), task_queue=shared.TASK_QUEUE,
            id_reuse_policy=WorkflowIDReusePolicy.REJECT_DUPLICATE, id_conflict_policy=WorkflowIDConflictPolicy.FAIL)
    except WorkflowAlreadyStartedError:
        raise HTTPException(409, f"Mission {mid} already exists. Duplicate start rejected.")
    return {"started": h.id}


class ResearchReq(BaseModel):
    topic: str


@app.post("/api/research")
async def start_research(r: ResearchReq) -> dict:
    """Give the research worker a topic. It runs research_bot's ResearchWorkflow on its own queue."""
    topic = r.topic.strip()
    if not topic:
        raise HTTPException(400, "Enter a research topic.")
    wid = f"research-{int(time.time())}"
    try:
        h = await (await client()).start_workflow(
            "ResearchWorkflow", topic, id=wid, task_queue=shared.RESEARCH_TASK_QUEUE, memo={"topic": topic},
            id_reuse_policy=WorkflowIDReusePolicy.REJECT_DUPLICATE, id_conflict_policy=WorkflowIDConflictPolicy.FAIL)
    except WorkflowAlreadyStartedError:
        raise HTTPException(409, f"{wid} already exists. Wait a second and try again.")
    return {"started": h.id}


@app.get("/api/research/{wid}")
async def research_report(wid: str) -> PlainTextResponse:
    """The finished research report, as Markdown text."""
    h = (await client()).get_workflow_handle(wid)
    d = await h.describe()
    if d.status != WorkflowExecutionStatus.COMPLETED:
        raise HTTPException(409, f"{wid} is {d.status.name.lower() if d.status else 'unknown'}, not completed")
    return PlainTextResponse(str(await h.result()), media_type="text/markdown; charset=utf-8")


def _supervised_pid(name: str) -> int:
    for w in _supervisor().get("workers", []):
        if w["name"] == name and w["pid"]:
            return w["pid"]
    raise HTTPException(404, f"{name} is not a running supervised worker")


@app.post("/api/workers/{name}/{action}")
async def worker_action(name: str, action: str) -> dict:
    """Demo controls. Only acts on processes the supervisor started."""
    pid = _supervised_pid(name)
    procs = [psutil.Process(pid)] + psutil.Process(pid).children(recursive=True)
    if action == "crash":
        kill_tree(pid)
    elif action == "freeze":
        for p in procs:
            p.suspend()
    elif action == "resume":
        for p in procs:
            p.resume()
    else:
        raise HTTPException(400, "action must be crash, freeze or resume")
    return {"ok": True, "worker": name, "action": action, "pid": pid}


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")
