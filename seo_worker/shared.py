"""Settings shared by the SEO worker, the starter, the supervisor and the panel.

Every value can be overridden with an environment variable of the same name.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent

TEMPORAL_ADDRESS = os.environ.get("TEMPORAL_ADDRESS", "localhost:7233")
TEMPORAL_NAMESPACE = os.environ.get("TEMPORAL_NAMESPACE", "default")

TASK_QUEUE = "seo-task-queue"
RESEARCH_TASK_QUEUE = "openai-agents-task-queue"

# CLIs. Codex is run as `node codex.js` so no cmd.exe wrapper sits in between
# (quoting, the 8 KB command-line limit, and tree-kill problems all go away).
CLAUDE_BIN = os.environ.get("CLAUDE_BIN", str(Path.home() / ".local" / "bin" / "claude.exe"))
NODE_BIN = os.environ.get("NODE_BIN", r"C:\Program Files\nodejs\node.exe")
CODEX_JS = os.environ.get("CODEX_JS", r"D:\Tools\npm-global\node_modules\@openai\codex\bin\codex.js")
CODEX_HOME = os.environ.get("CODEX_HOME", r"D:\Tools\codex-home")

CLAUDE_MODEL = os.environ.get("CLAUDE_MODEL", "")  # empty = Claude Code's default
CODEX_MODEL = os.environ.get("CODEX_MODEL", "gpt-6-luna")

DATA_DIR = Path(os.environ.get("SEO_DATA_DIR", ROOT / "data"))
OUTBOX_DIR = Path(os.environ.get("SEO_OUTBOX_DIR", ROOT / "outbox"))
WORK_DIR = DATA_DIR / "work"
SUPERVISOR_STATE = DATA_DIR / "supervisor.json"

MAX_ROUNDS = 3  # audit -> verify rounds before the mission waits for a person

# Silence limits. The activity's Temporal heartbeat timeout is (silence - grace),
# so the server times out a silent attempt first and schedules the retry on
# another worker. Shortly after, the CLI runner kills the silent child so it
# stops holding the worker's slot; its late failure is then ignored by the
# server. A fully frozen worker process is caught the same way.
AUDIT_SILENCE = timedelta(seconds=int(os.environ.get("AUDIT_SILENCE_S", "75")))
VERIFY_SILENCE = timedelta(seconds=int(os.environ.get("VERIFY_SILENCE_S", "150")))
HEARTBEAT_GRACE = timedelta(seconds=15)


def atomic_write_text(path: Path, text: str, attempts: int = 20) -> None:
    """Write via a temp file and os.replace. On Windows the replace fails with
    PermissionError while another process (e.g. the panel) has the target open,
    so retry briefly instead of failing."""
    import time

    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    for i in range(attempts):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if i == attempts - 1:
                raise
            time.sleep(0.05)


@dataclass
class MissionInput:
    mission_id: str
    url: str
    max_rounds: int = MAX_ROUNDS
    # Demo switches
    inject_defect: bool = False  # round 1 audit is deliberately corrupted before verification
    stall_first_attempt: bool = False  # attempt 1 of the first audit runs a CLI that hangs silently


@dataclass
class AuditRequest:
    mission_id: str
    round: int
    page: dict
    feedback: list[str] = field(default_factory=list)
    inject_defect: bool = False
    stall_first_attempt: bool = False


@dataclass
class VerifyRequest:
    mission_id: str
    round: int
    page: dict
    audit: dict


@dataclass
class DeliverRequest:
    mission_id: str
    url: str
    rounds: int
    audit: dict
    verdict: dict
