"""Demo: crash the worker that is running a mission's audit, then watch the mission finish anyway.

Needs the supervisor and the panel running. Uses the panel's API, so it only touches
processes the supervisor started.

    python -m seo_worker.demos.kill_mid_audit http://127.0.0.1:8765/page.html --mission-id kill-001
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request

PANEL = "http://localhost:8600"


def api(path: str, body: dict | None = None) -> dict:
    req = urllib.request.Request(PANEL + path, method="POST" if body is not None else "GET",
                                 data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


def mission(state: dict, wf_id: str) -> dict | None:
    return next((m for m in state["missions"] if m["id"] == wf_id), None)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("--mission-id", default=f"kill-{int(time.time())}")
    a = ap.parse_args()
    wf = api("/api/missions", {"url": a.url, "mission_id": a.mission_id})["started"]
    t0 = time.time()
    log = lambda msg: print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)
    log(f"started {wf}")

    victim = None
    while victim is None and time.time() - t0 < 120:
        s = api("/api/state")
        m = mission(s, wf) or {}
        for p in m.get("pending", []):
            if p["activity"] == "run_audit" and p["worker"] and p["heartbeat_ago"] is not None:
                victim = p["worker"].split("@")[0]
                log(f"audit is running on {victim} (heartbeat {p['heartbeat_ago']}s ago); crashing it")
        time.sleep(1)
    if not victim:
        raise SystemExit("audit never started heartbeating")
    log(json.dumps(api(f"/api/workers/{victim}/crash", {})))

    last = ""
    while time.time() - t0 < 900:
        s = api("/api/state")
        m = mission(s, wf) or {}
        sup = {w["name"]: w for w in s["supervisor"]["workers"]}
        line = f"mission {m.get('status')} phase={m.get('live', {}).get('phase')} " + " ".join(
            f"[{p['activity']} attempt {p['attempt']} on {(p['worker'] or '-').split('@')[0]}"
            f"{', last failure: ' + p['last_failure'][:80] if p['last_failure'] else ''}]" for p in m.get("pending", [])
        ) + f" | {victim}: {sup.get(victim, {}).get('status')} restarts={sup.get(victim, {}).get('restarts')}"
        if line != last:
            log(line)
            last = line
        if m.get("status") not in (None, "running"):
            break
        time.sleep(2)
    d = next((d for d in s["deliveries"] if d["mission_id"] == a.mission_id), None)
    log(f"final: {m.get('status')}; delivered: {json.dumps(d) if d else 'no'}")


if __name__ == "__main__":
    main()
