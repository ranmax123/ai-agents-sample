"""Start an SEO audit mission. The workflow ID is the mission ID, so a duplicate start is refused.

    python -m seo_worker.start_mission https://example.com --mission-id m-001 --wait
    python -m seo_worker.start_mission http://localhost:8765/ --defect      # verifier must reject round 1
    python -m seo_worker.start_mission http://localhost:8765/ --stall       # attempt 1 hangs silently
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time

from temporalio.client import Client, WorkflowFailureError
from temporalio.common import WorkflowIDConflictPolicy, WorkflowIDReusePolicy
from temporalio.exceptions import WorkflowAlreadyStartedError

from . import shared
from .shared import MissionInput
from .workflows import SEOAuditWorkflow


def workflow_id(mission_id: str) -> str:
    return f"seo-{mission_id}"


async def start(client: Client, m: MissionInput):
    return await client.start_workflow(
        SEOAuditWorkflow.run, m,
        id=workflow_id(m.mission_id),
        task_queue=shared.TASK_QUEUE,
        id_reuse_policy=WorkflowIDReusePolicy.REJECT_DUPLICATE,
        id_conflict_policy=WorkflowIDConflictPolicy.FAIL,
    )


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("--mission-id", default=f"m-{int(time.time())}")
    ap.add_argument("--defect", action="store_true", help="corrupt the round 1 audit (verifier demo)")
    ap.add_argument("--stall", action="store_true", help="first audit attempt hangs silently (frozen worker demo)")
    ap.add_argument("--wait", action="store_true", help="wait for the result")
    a = ap.parse_args()

    client = await Client.connect(shared.TEMPORAL_ADDRESS, namespace=shared.TEMPORAL_NAMESPACE)
    m = MissionInput(a.mission_id, a.url, inject_defect=a.defect, stall_first_attempt=a.stall)
    try:
        handle = await start(client, m)
    except WorkflowAlreadyStartedError:
        print(f"REJECTED: mission {a.mission_id} already exists (workflow {workflow_id(a.mission_id)}). Not started again.")
        return 2
    print(f"started {handle.id}")
    if not a.wait:
        return 0
    try:
        print(json.dumps(await handle.result(), indent=2))
        return 0
    except WorkflowFailureError as e:
        print(f"FAILED: {e.cause}")
        return 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
