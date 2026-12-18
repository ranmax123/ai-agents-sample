"""Unit tests: page facts, verifier checks, defect injection, CLI runner, idempotent delivery."""
import asyncio
import sys
from pathlib import Path

import psutil
import pytest
from temporalio.testing import ActivityEnvironment

from seo_worker import activities, shared
from seo_worker.activities import deterministic_checks, extract_facts, inject_defect, parse_json_text
from seo_worker.cli_runner import CliFailedError, CliSilentError, run_cli
from seo_worker.shared import DeliverRequest

FIXTURE = Path(__file__).parent / "fixtures" / "page.html"


@pytest.fixture
def facts():
    return extract_facts(FIXTURE.read_text(encoding="utf-8"), "http://localhost:8765/page.html")


def good_audit(f: dict) -> dict:
    return {
        "summary": "The page has a strong title but a short meta description and two H1 headings.",
        "score": 62,
        "facts_checked": {k: f[k] for k in activities.FACT_KEYS},
        "issues": [
            {"severity": "high", "area": "headings", "finding": "Two H1 headings", "recommendation": "Keep one H1 and turn 'Call Us Any Time' into an H2."},
            {"severity": "medium", "area": "meta", "finding": "Meta description is 32 characters", "recommendation": "Write a 140-160 character description naming services and Austin."},
            {"severity": "medium", "area": "images", "finding": "2 images lack alt text", "recommendation": "Add descriptive alt text to team.jpg and pipe.jpg."},
        ],
        "quick_wins": ["Merge the two H1s"],
    }


def test_extract_facts(facts):
    assert facts["title"] == "Emergency Plumber in Austin | 24/7 Leak Repair"
    assert facts["title_length"] == 46
    assert facts["meta_description_length"] == len("Fast plumbing repairs in Austin.")
    assert facts["h1_count"] == 2 and facts["h2"] == ["Burst pipes", "Water heaters"]
    assert facts["images"] == 3 and facts["images_missing_alt"] == 2
    assert facts["links_internal"] == 4 and facts["links_external"] == 1  # /, /services, /contact, /privacy; tel: ignored
    assert facts["lang"] == "en"
    assert "tracking" not in facts["text_sample"]  # script text excluded


def test_checks_accept_good_audit(facts):
    assert deterministic_checks(facts, good_audit(facts)) == []


def test_checks_reject_injected_defect(facts):
    problems = deterministic_checks(facts, inject_defect(good_audit(facts)))
    assert any("title_length" in p for p in problems)
    assert sum("recommendation" in p for p in problems) == 3


def test_checks_reject_bad_shape(facts):
    bad = good_audit(facts) | {"score": 140, "issues": [{"severity": "urgent"}]}
    problems = deterministic_checks(facts, bad)
    assert any("score" in p for p in problems) and any("at least 3 issues" in p for p in problems)


def test_parse_json_text():
    assert parse_json_text('Here you go:\n```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json_text('{"accepted": true, "problems": []}')["accepted"] is True
    with pytest.raises(ValueError):
        parse_json_text("no json here")


def test_cli_runner_collects_output(tmp_path):
    seen = []
    res = asyncio.run(run_cli([sys.executable, "-c", "import sys; print(sys.stdin.read().upper()); print('two')"],
                              "héllo ₹", cwd=str(tmp_path), silence=20, on_progress=lambda n, l: seen.append(n)))
    assert res.lines == ["HÉLLO ₹", "two"] and seen == [1, 2]


def test_cli_runner_kills_silent_child(tmp_path):
    pids = []

    async def go():
        # The child prints its PID, then hangs silently: alive but making no progress.
        await run_cli([sys.executable, "-c", "import os,time; print(os.getpid(), flush=True); time.sleep(600)"],
                      "", cwd=str(tmp_path), silence=3, on_progress=lambda n, l: pids.append(int(l)))

    with pytest.raises(CliSilentError):
        asyncio.run(go())
    assert pids and not psutil.pid_exists(pids[0])


def test_cli_runner_reports_failure(tmp_path):
    with pytest.raises(CliFailedError):
        asyncio.run(run_cli([sys.executable, "-c", "import sys; sys.exit(3)"], "", cwd=str(tmp_path), silence=20))


def test_deliver_is_idempotent(tmp_path, monkeypatch, facts):
    monkeypatch.setattr(shared, "OUTBOX_DIR", tmp_path)
    req = DeliverRequest("m-1", facts["url"], 2, good_audit(facts), {"accepted": True, "by": "test"})
    env = ActivityEnvironment()
    first = asyncio.run(env.run(activities.deliver, req))
    second = asyncio.run(env.run(activities.deliver, req))
    assert "duplicate_call" not in first and second["duplicate_call"] is True
    assert (tmp_path / "m-1" / "report.md").read_text(encoding="utf-8").startswith("# SEO audit")
