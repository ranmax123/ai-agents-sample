# SEO worker and control panel

A second Temporal worker next to the research bot. It audits a web page with **Claude Code**
(headless), has the audit checked by **Codex** (`gpt-6-luna`) as an independent verifier, sends
rejected work back for correction, and delivers the accepted report. A supervisor keeps every
worker running, and a local control panel shows worker health, queues, missions and results
live from Temporal.

```
                       ┌──────────── Temporal server ────────────┐
 start_mission / panel │  seo-task-queue    openai-agents-task-q │
          ──────────►  └──────┬────────────────────────┬─────────┘
                              │                        │
              seo-worker-1, seo-worker-2        research-worker-1
              (supervisor restarts them)        (research_bot)

 SEOAuditWorkflow:  fetch_page ─► run_audit (Claude Code) ─► verify_audit (checks + Codex)
                                      ▲                            │ rejected: feedback
                                      └────────────────────────────┘ (up to 3 rounds)
                                                                   │ accepted
                                                                   ▼
                                                          deliver (outbox/, once)
```

## Setup (everything on D:)

Prerequisites: Python 3.11, Node.js, the Temporal CLI, Claude Code signed in, and `OPENAI_API_KEY` set.

```powershell
# Codex CLI, installed on D:
& "C:\Program Files\nodejs\npm.cmd" install -g @openai/codex --prefix D:\Tools\npm-global --cache D:\Tools\npm-cache
$env:CODEX_HOME = "D:\Tools\codex-home"
$env:OPENAI_API_KEY | & "C:\Program Files\nodejs\node.exe" D:\Tools\npm-global\node_modules\@openai\codex\bin\codex.js login --with-api-key

# Python environment
cd D:\Work\2025\projects\ai-agents-sample\seo_worker
py -3.11 -m venv .venv
.\.venv\Scripts\python -m pip install --cache-dir D:\Tools\pip-cache -r requirements.txt
```

Paths and models are in `shared.py`, and each can be overridden with an environment variable
(`CLAUDE_BIN`, `CODEX_JS`, `CODEX_HOME`, `CODEX_MODEL`, `TEMPORAL_ADDRESS`, …).

## Running it

Run everything from the repo root (`ai-agents-sample`), one terminal each:

```powershell
# 1. Temporal server that keeps its state on disk (survives restarts)
temporal server start-dev --port 7244 --ui-port 8244 --db-filename D:\Work\2025\projects\ai-agents-sample\seo_worker\data\temporal.db

# 2. Supervisor: 1 SEO worker + the research worker (add --seo-workers 2 to show failover)
$env:TEMPORAL_ADDRESS = "localhost:7244"
seo_worker\.venv\Scripts\python -m seo_worker.supervisor

# 3. Control panel at http://localhost:8600
$env:TEMPORAL_ADDRESS = "localhost:7244"
seo_worker\.venv\Scripts\python -m uvicorn panel.app:app --port 8600
```

The panel has two forms: **SEO worker** (a page URL to audit) and **Research worker** (a topic;
it runs `research_bot`'s ResearchWorkflow, takes a few minutes, and its report opens from
"Reports as they land").

### Who does what

- The **Temporal server** holds the queues and remembers every step. It never runs your code.
- **Workers** ask the server for work on their own queue and run it: the SEO worker polls
  `seo-task-queue`, the research worker polls `openai-agents-task-queue`.
- **Starters** add work: the panel's forms, `start_mission`, or `research_bot.run_research_workflow`.
- When a worker crashes, two independent things happen. The **supervisor** starts the same
  worker again (same name, new process, this PC). **Temporal** notices the unfinished step has
  stopped heartbeating, and after the timeout puts it back on the queue, where the next worker
  that asks (here, the restarted one) picks it up.

Start an SEO mission from the command line:

```powershell
$env:TEMPORAL_ADDRESS = "localhost:7244"
seo_worker\.venv\Scripts\python -m seo_worker.start_mission https://example.com --mission-id m-001 --wait
```

Reports land in `seo_worker/outbox/<mission>/report.md`. Each round's audit, verdict and raw
CLI output are kept in `seo_worker/data/work/<mission>/round-N/`.

## Failure handling

| Problem | What happens | Where it lives |
|---|---|---|
| Worker crashes | Its activity stops heartbeating. After the heartbeat timeout (60s for the audit, 135s for the verify step) Temporal retries it on another worker. The supervisor restarts the dead process within seconds. | `workflows.py`, `supervisor.py` |
| Worker is alive but frozen (CLI hangs, no output) | A heartbeat is sent **only when the CLI prints something**, so a silent CLI looks exactly like a dead one: Temporal times out the attempt and retries it elsewhere. The SDK then cancels the stuck attempt on its worker, and the runner kills the CLI's whole process tree so it stops holding a slot. If the server can't be reached, the runner's own silence limit (75s) kills it anyway. | `cli_runner.py`, `activities.run_audit` |
| A frozen worker wakes up with an obsolete attempt | Once Temporal has timed out an attempt, only the new attempt can complete the step. In the recorded run (`logs/demo-7-late-result.log`), the resumed worker's SDK saw the timeout had passed and cancelled the stale attempt at once (CLI tree killed), and its failure report was ignored. Exactly one delivery. A stale *successful* result would also be refused by the server, but that path wasn't observed here because the SDK cancels first. | Temporal SDK and server |
| Duplicate mission | Workflow ID = mission ID, with reuse rejected, so a second start fails even after the first one finished. `deliver` is idempotent too, so a retried delivery never sends twice. | `start_mission.py`, `activities.deliver` |
| Defective work | Deterministic checks (numbers against the page facts, shape, vague recommendations) run first, then Codex reviews for unsupported claims. A rejection goes back to Claude Code with the reviewer's points, up to 3 rounds; after that the mission fails and waits for a person. | `activities.verify_audit`, `workflows.py` |
| Department isolation | SEO workers poll only `seo-task-queue` and register only SEO code, so they can never pick up research work, and the reverse. | `run_worker.py` |
| Server restart | With `--db-filename`, mission state and history survive a restart. Workers and the panel reconnect on their own. | Temporal server |
| Transient API or CLI errors | Retried with backoff (2s, 4s, 8s; 4 attempts). | `workflows.CLI_RETRY` |
| AI usage limits (reset in minutes or hours) | **Not built.** Four attempts run out in about 15 seconds, so a real usage limit fails the mission. Proper handling would detect the limit message, read the reset time and wait for it (a durable Temporal timer) instead of retrying. | — |

## Demos

The panel has crash, freeze and resume buttons for each supervised worker (they act only on
processes the supervisor started), plus checkboxes to start a mission with a defective first
draft or a stalled first attempt.

```powershell
# Serve the fixture page used by the demos
seo_worker\.venv\Scripts\python -m http.server 8765 --bind 127.0.0.1 --directory seo_worker\tests\fixtures

seo_worker\.venv\Scripts\python -m seo_worker.start_mission http://127.0.0.1:8765/page.html --defect --wait   # rejected, corrected, delivered
seo_worker\.venv\Scripts\python -m seo_worker.start_mission http://127.0.0.1:8765/page.html --stall --wait    # silent attempt timed out, retried
seo_worker\.venv\Scripts\python -m seo_worker.demos.kill_mid_audit http://127.0.0.1:8765/page.html            # crash the worker mid-audit
```

Logs from the recorded runs are in `seo_worker/logs/demo-*.log`.

## Tests

```powershell
seo_worker\.venv\Scripts\python -m pytest -c seo_worker\pytest.ini seo_worker\tests -v
```

The unit tests cover page facts, verifier checks, defect injection, the CLI runner killing a
silent child, and idempotent delivery. The workflow tests run against a throwaway local Temporal
server with stub activities, so they make no model calls; they cover correction rounds,
failing after repeated rejection, and refusing duplicates.

## Notes

- Worker heartbeats in Temporal's worker list arrive about every 60 seconds, so the panel only
  marks a worker as "No heartbeat" after 90 seconds. For faster liveness it uses the supervisor's
  process state, and for stuck work it uses the activity heartbeats.
- The panel runs locally because it reads Temporal on your machine. A claude.ai artifact can't
  reach localhost.
