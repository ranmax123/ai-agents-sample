"""Keep the workers running: start each as a child process and restart any that exit.

This stands in for Kubernetes or systemd. Temporal makes sure no work is lost when
a worker dies; this makes sure a dead worker comes back without a person noticing.

    python -m seo_worker.supervisor                    # 1 SEO worker + the research worker
    python -m seo_worker.supervisor --seo-workers 2    # a second SEO worker, to show failover

State for the panel is written to data/supervisor.json every second.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from . import shared
from .cli_runner import kill_tree

REPO = shared.ROOT.parent
SEO_PY = shared.ROOT / ".venv" / "Scripts" / "python.exe"
RESEARCH_PY = REPO / "research_bot" / ".venv" / "Scripts" / "python.exe"
LOGS = shared.ROOT / "logs"


class Child:
    def __init__(self, name: str, cmd: list[str], queue: str) -> None:
        self.name, self.cmd, self.queue = name, cmd, queue
        self.proc: subprocess.Popen | None = None
        self.restarts = 0
        self.started = 0.0
        self.last_exit: int | None = None
        self.next_start = 0.0
        self.recent: list[float] = []

    def start(self, env: dict) -> None:
        log = open(LOGS / f"{self.name}.log", "a", encoding="utf-8")
        log.write(f"\n--- supervisor start {time.strftime('%Y-%m-%d %H:%M:%S')} ---\n")
        log.flush()
        self.proc = subprocess.Popen(self.cmd, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT,
                                     creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
        self.started = time.time()

    def state(self) -> dict:
        running = self.proc is not None and self.proc.poll() is None
        return {"name": self.name, "queue": self.queue, "pid": self.proc.pid if self.proc else None,
                "status": "running" if running else "restarting", "started_at": self.started,
                "restarts": self.restarts, "last_exit": self.last_exit,
                "restart_in": max(0, round(self.next_start - time.time(), 1)) if not running else 0}


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} supervisor: {msg}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seo-workers", type=int, default=1)
    ap.add_argument("--no-research", action="store_true")
    a = ap.parse_args()
    LOGS.mkdir(exist_ok=True)
    shared.DATA_DIR.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ, TEMPORAL_ADDRESS=shared.TEMPORAL_ADDRESS, CODEX_HOME=shared.CODEX_HOME, PYTHONIOENCODING="utf-8")
    kids = [Child(f"seo-worker-{i}", [str(SEO_PY), "-u", "-m", "seo_worker.run_worker", "--name", f"seo-worker-{i}"],
                  shared.TASK_QUEUE) for i in range(1, a.seo_workers + 1)]
    if not a.no_research:
        kids.append(Child("research-worker-1", [str(RESEARCH_PY), "-u", "-m", "research_bot.run_worker"],
                          shared.RESEARCH_TASK_QUEUE))
    for k in kids:
        k.start(env)
        log(f"started {k.name} pid {k.proc.pid}")

    stopping = False

    def stop(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    try:
        while not stopping:
            now = time.time()
            for k in kids:
                if k.proc and k.proc.poll() is not None and k.next_start == 0:
                    k.last_exit = k.proc.returncode
                    k.recent = [t for t in k.recent if now - t < 300] + [now]
                    delay = min(2 ** (len(k.recent) - 1), 30)  # back off if it keeps crashing
                    k.next_start = now + delay
                    log(f"{k.name} exited with code {k.last_exit}; restarting in {delay}s")
                if k.next_start and now >= k.next_start:
                    k.start(env)
                    k.restarts += 1
                    k.next_start = 0
                    log(f"restarted {k.name} pid {k.proc.pid} (restart #{k.restarts})")
            state = {"supervisor_pid": os.getpid(), "updated_at": now, "temporal": shared.TEMPORAL_ADDRESS,
                     "workers": [k.state() for k in kids]}
            try:
                shared.atomic_write_text(shared.SUPERVISOR_STATE, json.dumps(state, indent=2))
            except OSError as e:  # the panel's view can lag a second; never let this stop supervision
                log(f"could not write state file: {e}")
            time.sleep(1)
    finally:
        log("stopping workers")
        for k in kids:
            if k.proc and k.proc.poll() is None:
                kill_tree(k.proc.pid)
        shared.SUPERVISOR_STATE.unlink(missing_ok=True)


if __name__ == "__main__":
    sys.exit(main())
