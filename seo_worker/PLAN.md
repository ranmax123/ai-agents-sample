# SEO worker + control panel: execution plan

Goal: a second Temporal worker (SEO page audit) built with the Claude Code and Codex CLIs,
running next to the existing research worker, plus a local control panel that reads worker
health straight from Temporal. Everything installs on D:.

Status key: `[ ]` to do, `[x]` done.

## 0. Environment (all on D:)
- [x] Install Codex CLI with npm prefix `D:\Tools\npm-global`, cache `D:\Tools\npm-cache`, `CODEX_HOME=D:\Tools\codex-home` (codex-cli 0.179.0)
- [x] Sign Codex in with the existing `OPENAI_API_KEY`; confirm `codex exec -m gpt-6-luna` answers
- [x] Confirm Claude Code headless (`claude -p`) answers from a script
- [x] Create `seo_worker/.venv` (pip cache on D:) and install `requirements.txt`

## 1. SEO worker (`seo_worker/`)
- [x] `shared.py`: task queue `seo-task-queue`, models, timeouts, CLI paths, data dirs
- [x] `cli_runner.py`: run a CLI as a subprocess, send a Temporal heartbeat only when it produces output, and kill it locally if it goes silent (frozen-but-alive detection)
- [x] `activities.py`
  - [x] `fetch_page`: download the page and extract facts in Python (title, meta description, headings, links, image alt text, word count)
  - [x] `run_audit`: Claude Code (`claude -p`, streaming JSON) writes the audit as JSON; uses verifier feedback on later rounds; optional deliberate defect and deliberate stall for demos
  - [x] `verify_audit`: deterministic checks against the page facts, then Codex (`codex exec -m gpt-6-luna`, read-only sandbox) as an independent reviewer
  - [x] `deliver`: write the accepted report to `outbox/`, idempotent per mission so a retry never delivers twice
- [x] `workflows.py`: `SEOAuditWorkflow` = fetch, then audit and verify up to 3 rounds (rejected work goes back with feedback), then deliver; `status` query for the panel; fails for a person only after 3 rejections
- [x] `run_worker.py`: polls only `seo-task-queue` (department isolation), readable worker identity
- [x] `start_mission.py`: workflow ID = mission ID, duplicate starts rejected
- [x] First real mission (example.com) delivered end to end: Claude Code audit, accepted by Codex gpt-6-luna in round 1

## 2. Supervisor
- [x] `supervisor.py`: starts the research worker and N SEO workers as child processes, restarts any that exit, writes `data/supervisor.json` (name, PID, restarts) for the panel
- [x] Fix: on Windows, replacing `supervisor.json` while the panel was reading it raised PermissionError and crashed the supervisor (taking its workers down). Writes now retry briefly and can never stop supervision; survived ~143k concurrent reads in 30s
- [x] `research_bot` reads `TEMPORAL_ADDRESS` (default `localhost:7233`) so the supervisor can point it at the demo server

## 3. Control panel (`panel/`)
- [x] `app.py` (FastAPI): `/api/state` reads workers (Temporal worker list), queue backlog and pollers for both queues, recent workflows, live status of running SEO missions, delivered reports, supervisor processes
- [x] Actions: start a mission (normal, with defect, with stall), crash or freeze/resume a supervised worker (demo only, supervisor PIDs only)
- [x] `static/index.html`: the dashboard UI (same look as the simulation), polling every 2s

## 4. Tests and live demos
- [x] Unit tests: page extraction, deterministic verifier checks, defect injection, CLI runner kills a silent process (9 tests, plus idempotent delivery)
- [x] Workflow tests against a local Temporal server with stub activities: rejected work is returned and re-verified; three rejections fail the workflow; duplicate start is refused (3 tests; all 12 pass, `logs/tests.log`)
- [x] Live end-to-end runs with logs in `seo_worker/logs/`:
  - [x] normal mission delivered (`normal-002`, example.com, round 1)
  - [x] deliberate defect rejected by the verifier, corrected, then delivered (`defect-001`, 3 rounds)
  - [x] stalled CLI (alive, no output) detected and retried (`stall-002`: server heartbeat timeout at 60s, worker cancelled attempt 1 and killed the child tree, attempt 2 delivered)
  - [x] worker killed mid-audit, supervisor restarts it, the mission still completes (`kill-001`)
  - [x] duplicate mission start rejected (CLI exit 2, panel HTTP 409)
  - [x] Temporal server restarted mid-mission (`--db-filename`), mission resumes (`restart-001`)
- [x] Panel `/api/state` returns real data from the runs above; page script rendered against it in Node (no browser tools this session)
- [x] Freeze/resume controls suspend and resume a supervised worker; panel shows it as Frozen
- [x] Frozen worker resumed after Temporal retried its attempt elsewhere: stale attempt cancelled on wake, one delivery (`late-001`, `logs/demo-7-late-result.log`)

## 5. Docs
- [x] `seo_worker/README.md`: setup, running, demos, how each failure is handled
- [x] `.gitignore` for `.venv`, `data/`, `outbox/`, `logs/` (in `seo_worker/` and `panel/`, since the repo has no root one)
