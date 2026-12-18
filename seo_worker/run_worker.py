"""Run one SEO worker. It polls only seo-task-queue, so it never picks up another department's work.

    python -m seo_worker.run_worker --name seo-worker-1
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import os
import socket

from temporalio.client import Client
from temporalio.worker import Worker

from . import shared
from .activities import deliver, fetch_page, run_audit, verify_audit
from .workflows import SEOAuditWorkflow


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default=f"seo-worker-{os.getpid()}")
    ap.add_argument("--slots", type=int, default=2, help="concurrent activities")
    args = ap.parse_args()
    os.environ["SEO_WORKER_NAME"] = args.name
    logging.basicConfig(level=logging.INFO, format=f"%(asctime)s {args.name} %(levelname)s %(name)s: %(message)s")

    client = await Client.connect(shared.TEMPORAL_ADDRESS, namespace=shared.TEMPORAL_NAMESPACE)
    worker = Worker(
        client,
        task_queue=shared.TASK_QUEUE,
        workflows=[SEOAuditWorkflow],
        activities=[fetch_page, run_audit, verify_audit, deliver],
        identity=f"{args.name}@{socket.gethostname()} pid {os.getpid()}",
        max_concurrent_activities=args.slots,
    )
    logging.info("polling %s on %s", shared.TASK_QUEUE, shared.TEMPORAL_ADDRESS)
    await worker.run()


if __name__ == "__main__":
    asyncio.run(main())
