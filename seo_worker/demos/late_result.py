"""Demo: a frozen worker comes back with a stale result, and Temporal refuses it.

Freeze the worker running a mission's audit (process suspended: no output, no heartbeats).
Temporal times the attempt out and retries it on another worker. Then resume the frozen
worker: its old attempt finishes and tries to report, and the server rejects it.

    python -m seo_worker.demos.late_result http://127.0.0.1:8765/page.html --mission-id late-001
"""
from __future__ import annotations

import argparse
import json
import time

from .kill_mid_audit import api, mission


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("--mission-id", default=f"late-{int(time.time())}")
    a = ap.parse_args()
    wf = api("/api/missions", {"url": a.url, "mission_id": a.mission_id})["started"]
    t0 = time.time()
    log = lambda msg: print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)
    log(f"started {wf}")

    victim = None
    while victim is None and time.time() - t0 < 120:
        m = mission(api("/api/state"), wf) or {}
        for p in m.get("pending", []):
            if p["activity"] == "run_audit" and p["worker"] and p["heartbeat_ago"] is not None:
                victim = p["worker"].split("@")[0]
        time.sleep(0.5)
    if not victim:
        raise SystemExit("audit never started heartbeating")
    log(f"audit attempt 1 running on {victim}; freezing it: {json.dumps(api(f'/api/workers/{victim}/freeze', {}))}")

    while time.time() - t0 < 300:
        m = mission(api("/api/state"), wf) or {}
        p = next((p for p in m.get("pending", []) if p["activity"] == "run_audit"), None)
        if (p and p["attempt"] >= 2) or (m.get("live", {}).get("phase") not in (None, "auditing") and "no worker" not in str(m.get("live"))):
            log(f"Temporal moved on: {json.dumps(p) if p else m.get('live')}")
            break
        time.sleep(2)
    time.sleep(3)
    log(f"resuming {victim} so its stale attempt tries to report: {json.dumps(api(f'/api/workers/{victim}/resume', {}))}")

    while time.time() - t0 < 900:
        s = api("/api/state")
        m = mission(s, wf) or {}
        if m.get("status") not in (None, "running"):
            break
        time.sleep(2)
    d = [x for x in s["deliveries"] if x["mission_id"] == a.mission_id]
    log(f"final: {m.get('status')}; deliveries for this mission: {len(d)}; victim was {victim}")


if __name__ == "__main__":
    main()
