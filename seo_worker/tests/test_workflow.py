"""Workflow tests against a throwaway local Temporal server, with stub activities (no model calls).

Covers: rejected work goes back for correction and is re-verified; repeated rejection fails
the mission for a person; a duplicate mission start is refused.
"""
import uuid
from pathlib import Path

import pytest
import pytest_asyncio
from temporalio import activity
from temporalio.client import WorkflowFailureError
from temporalio.exceptions import WorkflowAlreadyStartedError
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import Worker

from seo_worker import activities, shared
from seo_worker.activities import deterministic_checks, extract_facts, inject_defect
from seo_worker.shared import AuditRequest, MissionInput, VerifyRequest
from seo_worker.start_mission import start
from seo_worker.workflows import SEOAuditWorkflow
from seo_worker.tests.test_units import FIXTURE, good_audit

TEMPORAL = Path.home() / "AppData/Local/Microsoft/WinGet/Packages/Temporal.TemporalCLI_Microsoft.Winget.Source_8wekyb3d8bbwe/temporal.exe"
FACTS = extract_facts(FIXTURE.read_text(encoding="utf-8"), "http://localhost:8765/page.html")
ALWAYS_BAD = "always-bad"
calls: list[str] = []


@activity.defn(name="fetch_page")
async def fetch_stub(url: str) -> dict:
    return FACTS


@activity.defn(name="run_audit")
async def audit_stub(req: AuditRequest) -> dict:
    calls.append(f"audit r{req.round} feedback={len(req.feedback)}")
    a = good_audit(req.page)
    if req.mission_id.startswith(ALWAYS_BAD) or (req.inject_defect and req.round == 1):
        a = inject_defect(a)
    return a


@activity.defn(name="verify_audit")
async def verify_stub(req: VerifyRequest) -> dict:
    problems = deterministic_checks(req.page, req.audit)
    calls.append(f"verify r{req.round} accepted={not problems}")
    return {"accepted": not problems, "problems": problems, "by": "stub checks"}


@pytest_asyncio.fixture
async def env(tmp_path, monkeypatch):
    monkeypatch.setattr(shared, "OUTBOX_DIR", tmp_path)
    kw = {"dev_server_existing_path": str(TEMPORAL)} if TEMPORAL.exists() else {}
    async with await WorkflowEnvironment.start_local(**kw) as e:
        async with Worker(e.client, task_queue=shared.TASK_QUEUE, workflows=[SEOAuditWorkflow],
                          activities=[fetch_stub, audit_stub, verify_stub, activities.deliver]):
            calls.clear()
            yield e


@pytest.mark.asyncio
async def test_defect_is_returned_for_correction_then_delivered(env):
    h = await start(env.client, MissionInput(f"defect-{uuid.uuid4().hex[:6]}", FACTS["url"], inject_defect=True))
    receipt = await h.result()
    assert receipt["rounds"] == 2
    assert calls == ["audit r1 feedback=0", "verify r1 accepted=False", "audit r2 feedback=4", "verify r2 accepted=True"]
    status = await h.query(SEOAuditWorkflow.status)
    assert status["phase"] == "delivered" and [r["accepted"] for r in status["rounds"]] == [False, True]
    assert status["rounds"][0]["defect"] is True


@pytest.mark.asyncio
async def test_repeated_rejection_fails_for_a_person(env):
    h = await start(env.client, MissionInput(f"{ALWAYS_BAD}-{uuid.uuid4().hex[:6]}", FACTS["url"], max_rounds=3))
    with pytest.raises(WorkflowFailureError) as e:
        await h.result()
    assert "rejected 3 times" in str(e.value.cause)
    assert sum(c.startswith("verify") for c in calls) == 3


@pytest.mark.asyncio
async def test_duplicate_mission_is_refused(env):
    m = MissionInput(f"dup-{uuid.uuid4().hex[:6]}", FACTS["url"])
    h = await start(env.client, m)
    await h.result()
    with pytest.raises(WorkflowAlreadyStartedError):
        await start(env.client, m)  # same mission ID: refused even after the first one finished
