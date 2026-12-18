"""Temporal activities for the SEO page audit.

fetch_page    download the page and extract facts in plain Python
run_audit     Claude Code (headless) writes the audit as JSON
verify_audit  deterministic checks, then Codex as an independent reviewer
deliver       write the accepted report to the outbox, once per mission
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import ssl
import sys
import urllib.error
import urllib.request

import truststore
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin, urlparse

from temporalio import activity
from temporalio.exceptions import ApplicationError

from . import shared
from .cli_runner import CliFailedError, CliSilentError, run_cli
from .shared import AuditRequest, DeliverRequest, VerifyRequest

SEVERITIES = {"high", "medium", "low"}
FACT_KEYS = ["title_length", "meta_description_length", "h1_count", "images_missing_alt", "word_count"]


# ---------------------------------------------------------------- page facts
_VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"}


class _PageParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title = ""
        self.meta: dict[str, str] = {}
        self.canonical = ""
        self.lang = ""
        self.headings: dict[str, list[str]] = {"h1": [], "h2": [], "h3": []}
        self.images = 0
        self.images_missing_alt = 0
        self.links: list[str] = []
        self.text: list[str] = []
        self._stack: list[str] = []
        self._heading: str | None = None
        self._buf: list[str] = []

    def handle_starttag(self, tag, attrs):
        a = {k.lower(): (v or "") for k, v in attrs}
        if tag not in _VOID:
            self._stack.append(tag)
        if tag == "html":
            self.lang = a.get("lang", "")
        elif tag == "meta":
            name = (a.get("name") or a.get("property") or "").lower()
            if name:
                self.meta[name] = a.get("content", "").strip()
        elif tag == "link" and "canonical" in a.get("rel", "").lower():
            self.canonical = a.get("href", "")
        elif tag == "img":
            self.images += 1
            if not a.get("alt", "").strip():
                self.images_missing_alt += 1
        elif tag == "a" and a.get("href"):
            self.links.append(a["href"])
        elif tag in self.headings:
            self._heading, self._buf = tag, []

    def handle_endtag(self, tag):
        if tag == self._heading:
            self.headings[tag].append(" ".join("".join(self._buf).split()))
            self._heading = None
        if tag in self._stack:  # pop to the matching open tag, tolerating unclosed children
            while self._stack and self._stack.pop() != tag:
                pass

    def handle_data(self, data):
        cur = self._stack[-1] if self._stack else ""
        if cur == "title":
            self.title += data
        if cur in ("script", "style", "noscript", "title"):
            return
        if self._heading:
            self._buf.append(data)
        if data.strip():
            self.text.append(data.strip())


def extract_facts(html: str, url: str, status: int = 200) -> dict:
    """Pure function: page HTML -> facts used by both the auditor and the verifier."""
    p = _PageParser()
    p.feed(html)
    host = urlparse(url).netloc
    internal = external = 0
    for href in p.links:
        if href.startswith(("#", "mailto:", "tel:", "javascript:")):
            continue
        h = urlparse(urljoin(url, href)).netloc
        internal, external = (internal + 1, external) if h == host else (internal, external + 1)
    text = " ".join(p.text)
    title = " ".join(p.title.split())
    desc = p.meta.get("description", "")
    return {
        "url": url,
        "status": status,
        "title": title,
        "title_length": len(title),
        "meta_description": desc,
        "meta_description_length": len(desc),
        "meta_robots": p.meta.get("robots", ""),
        "canonical": p.canonical,
        "lang": p.lang,
        "h1": p.headings["h1"][:10],
        "h1_count": len(p.headings["h1"]),
        "h2": p.headings["h2"][:20],
        "images": p.images,
        "images_missing_alt": p.images_missing_alt,
        "links_internal": internal,
        "links_external": external,
        "word_count": len(re.findall(r"\w+", text)),
        "text_sample": text[:1500],
    }


@activity.defn
async def fetch_page(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "seo-audit-worker/1.0"})
    ctx = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)  # verify against the OS certificate store
    try:
        with urllib.request.urlopen(req, timeout=20, context=ctx) as r:
            body = r.read(2_000_000)
            charset = r.headers.get_content_charset() or "utf-8"
            status, final = r.status, r.geturl()
    except urllib.error.HTTPError as e:
        if 400 <= e.code < 500:
            raise ApplicationError(f"page returned HTTP {e.code}", non_retryable=True)
        raise
    facts = extract_facts(body.decode(charset, "replace"), final, status)
    activity.logger.info("fetched %s: %s words, title %s chars", final, facts["word_count"], facts["title_length"])
    return facts


# ---------------------------------------------------------------- helpers
def _mission_dir(mission_id: str, round_no: int) -> Path:
    d = shared.WORK_DIR / mission_id / f"round-{round_no}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _write_json(path: Path, data) -> None:
    shared.atomic_write_text(path, json.dumps(data, indent=2, ensure_ascii=False))


def parse_json_text(text: str) -> dict:
    """Take the first JSON object out of a model reply (tolerates ```json fences)."""
    t = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", t, re.S)
    if m:
        t = m.group(1)
    start, end = t.find("{"), t.rfind("}")
    if start < 0 or end < start:
        raise ValueError("no JSON object in reply")
    return json.loads(t[start : end + 1])


def _facts_for_prompt(page: dict) -> str:
    return json.dumps(page, indent=2, ensure_ascii=False)


AUDIT_SCHEMA = """{
  "summary": "two or three sentences on the page's SEO health",
  "score": 0-100 integer,
  "facts_checked": {"title_length": int, "meta_description_length": int, "h1_count": int, "images_missing_alt": int, "word_count": int},
  "issues": [{"severity": "high|medium|low", "area": "title|meta|headings|images|links|content|technical", "finding": "what is wrong, citing the facts", "recommendation": "the specific change to make"}],
  "quick_wins": ["short, specific actions"]
}"""


def build_audit_prompt(req: AuditRequest) -> str:
    fb = ""
    if req.feedback:
        fb = (
            "\n\nA reviewer rejected your previous audit of this page. Fix every point below:\n- "
            + "\n- ".join(req.feedback)
        )
    return (
        "You are an SEO auditor. Audit the web page described by the facts below. "
        "Use only these facts; do not invent elements that are not listed.\n\n"
        f"PAGE FACTS:\n{_facts_for_prompt(req.page)}\n\n"
        "Return ONLY a JSON object in this shape, with no other text:\n"
        f"{AUDIT_SCHEMA}\n\n"
        "Rules: copy the five facts_checked numbers exactly from the page facts; give at least 3 issues; "
        "every issue needs a concrete recommendation. Every finding must be directly shown by a listed fact: "
        "do not claim anything the facts can't show (structured data, page speed, image contents, phone formatting, "
        "what other pages exist), and do not describe what images depict. An independent reviewer will reject "
        "any unsupported claim."
        + fb
    )


def inject_defect(audit: dict) -> dict:
    """Deliberately corrupt an audit (demo): wrong title length and empty recommendations."""
    bad = json.loads(json.dumps(audit))
    bad.setdefault("facts_checked", {})["title_length"] = int(bad["facts_checked"].get("title_length", 0)) + 37
    for issue in bad.get("issues", []):
        issue["recommendation"] = ""
    bad["_defect_injected"] = True
    return bad


# ---------------------------------------------------------------- audit (Claude Code)
@activity.defn
async def run_audit(req: AuditRequest) -> dict:
    info = activity.info()
    d = _mission_dir(req.mission_id, req.round)
    silence = shared.AUDIT_SILENCE.total_seconds()

    def beat(n: int, _line: str) -> None:
        activity.heartbeat({"step": "audit", "round": req.round, "lines": n})

    if req.stall_first_attempt and req.round == 1 and info.attempt == 1:
        # Demo: a CLI that stays alive but never prints anything.
        activity.logger.warning("demo stall: attempt 1 runs a silent process")
        cmd = [sys.executable, "-c", "import time; time.sleep(3600)"]
    else:
        cmd = [shared.CLAUDE_BIN, "-p", "--output-format", "stream-json", "--verbose", "--include-partial-messages",
               "--tools", "", "--strict-mcp-config", "--no-session-persistence"]
        if shared.CLAUDE_MODEL:
            cmd += ["--model", shared.CLAUDE_MODEL]

    try:
        res = await run_cli(cmd, build_audit_prompt(req), cwd=str(d), silence=silence, on_progress=beat)
    except asyncio.CancelledError:
        # Temporal cancelled this attempt (heartbeat timeout or workflow cancel). The runner's
        # finally block has killed the child tree; the retry is already running elsewhere.
        activity.logger.warning("audit attempt %s cancelled by Temporal; CLI process tree killed", info.attempt)
        raise
    except CliSilentError as e:
        activity.logger.warning("audit attempt %s killed: %s", info.attempt, e)
        raise ApplicationError(f"auditor went silent: {e}", type="CliSilent")
    except CliFailedError as e:
        raise ApplicationError(f"auditor failed: {e}", type="CliFailed")

    (d / f"claude-attempt-{info.attempt}.jsonl").write_text("\n".join(res.lines), encoding="utf-8")
    results = [json.loads(l) for l in res.lines if l.startswith("{") and '"type":"result"' in l.replace(" ", "")]
    if not results or results[-1].get("is_error"):
        raise ApplicationError(f"Claude Code returned no result: {results[-1] if results else res.stderr[-300:]}", type="CliFailed")
    try:
        audit = parse_json_text(results[-1].get("result", ""))
    except (ValueError, json.JSONDecodeError) as e:
        raise ApplicationError(f"audit was not valid JSON: {e}", type="BadOutput")

    if req.inject_defect and req.round == 1:
        audit = inject_defect(audit)
        activity.logger.warning("demo defect injected into round 1 audit")
    audit["_meta"] = {"by": "claude-code", "worker": os.environ.get("SEO_WORKER_NAME", ""), "attempt": info.attempt,
                      "seconds": round(res.seconds, 1), "cost_usd": results[-1].get("total_cost_usd")}
    _write_json(d / "audit.json", audit)
    return audit


# ---------------------------------------------------------------- verify (checks + Codex)
def deterministic_checks(page: dict, audit: dict) -> list[str]:
    """Checks that need no model: shape, ranges, and numbers against the page facts."""
    problems: list[str] = []
    if not isinstance(audit.get("summary"), str) or len(audit["summary"]) < 20:
        problems.append("summary is missing or too short")
    score = audit.get("score")
    if not isinstance(score, int) or not 0 <= score <= 100:
        problems.append(f"score must be an integer from 0 to 100, got {score!r}")
    facts = audit.get("facts_checked") or {}
    for k in FACT_KEYS:
        if facts.get(k) != page.get(k):
            problems.append(f"facts_checked.{k} is {facts.get(k)!r} but the page has {page.get(k)!r}")
    issues = audit.get("issues")
    if not isinstance(issues, list) or len(issues) < 3:
        problems.append("needs at least 3 issues")
    else:
        for i, it in enumerate(issues, 1):
            if it.get("severity") not in SEVERITIES:
                problems.append(f"issue {i}: severity must be high, medium or low")
            if not str(it.get("finding", "")).strip():
                problems.append(f"issue {i}: finding is empty")
            if len(str(it.get("recommendation", "")).strip()) < 15:
                problems.append(f"issue {i}: recommendation is missing or too vague")
    return problems


def build_review_prompt(page: dict, audit: dict) -> str:
    clean = {k: v for k, v in audit.items() if not k.startswith("_")}
    return (
        "You are an independent SEO reviewer checking another agent's audit. You did not write it.\n\n"
        f"PAGE FACTS (ground truth):\n{_facts_for_prompt(page)}\n\n"
        f"AUDIT TO REVIEW:\n{json.dumps(clean, indent=2, ensure_ascii=False)}\n\n"
        "Reject only for real problems: a finding that contradicts or is not supported by the page facts, "
        "an invented page element, or a recommendation too vague to act on. Do not reject for style.\n"
        'Return ONLY JSON: {"accepted": true|false, "problems": ["specific problem", ...]}'
    )


@activity.defn
async def verify_audit(req: VerifyRequest) -> dict:
    info = activity.info()
    d = _mission_dir(req.mission_id, req.round)
    problems = deterministic_checks(req.page, req.audit)
    if problems:
        verdict = {"accepted": False, "problems": problems, "by": "deterministic checks"}
        _write_json(d / "verdict.json", verdict)
        activity.logger.info("round %s rejected by checks: %s problems", req.round, len(problems))
        return verdict

    last = d / f"codex-last-{info.attempt}.txt"
    cmd = [shared.NODE_BIN, shared.CODEX_JS, "exec", "--json", "-m", shared.CODEX_MODEL, "--sandbox", "read-only",
           "--skip-git-repo-check", "--ephemeral", "-C", str(d), "-o", str(last), "-"]

    def beat(n: int, _line: str) -> None:
        activity.heartbeat({"step": "verify", "round": req.round, "lines": n})

    try:
        res = await run_cli(cmd, build_review_prompt(req.page, req.audit), cwd=str(d),
                            silence=shared.VERIFY_SILENCE.total_seconds(), on_progress=beat)
    except CliSilentError as e:
        raise ApplicationError(f"verifier went silent: {e}", type="CliSilent")
    except CliFailedError as e:
        raise ApplicationError(f"verifier failed: {e}", type="CliFailed")
    (d / f"codex-attempt-{info.attempt}.jsonl").write_text("\n".join(res.lines), encoding="utf-8")
    try:
        review = parse_json_text(last.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError) as e:
        raise ApplicationError(f"verifier reply was not valid JSON: {e}", type="BadOutput")
    verdict = {"accepted": bool(review.get("accepted")), "problems": [str(p) for p in review.get("problems", [])],
               "by": f"codex ({shared.CODEX_MODEL})", "seconds": round(res.seconds, 1)}
    _write_json(d / "verdict.json", verdict)
    activity.logger.info("round %s %s by codex", req.round, "accepted" if verdict["accepted"] else "rejected")
    return verdict


# ---------------------------------------------------------------- deliver
def render_report(req: DeliverRequest) -> str:
    a = req.audit
    rows = "\n".join(
        f"| {i.get('severity','')} | {i.get('area','')} | {i.get('finding','')} | {i.get('recommendation','')} |"
        for i in a.get("issues", [])
    )
    wins = "\n".join(f"- {w}" for w in a.get("quick_wins", []))
    return (
        f"# SEO audit: {req.url}\n\nMission `{req.mission_id}`, score **{a.get('score')}/100**, "
        f"accepted by {req.verdict.get('by')} after {req.rounds} round(s).\n\n{a.get('summary','')}\n\n"
        f"## Issues\n\n| Severity | Area | Finding | Recommendation |\n|---|---|---|---|\n{rows}\n\n"
        f"## Quick wins\n\n{wins}\n"
    )


@activity.defn
async def deliver(req: DeliverRequest) -> dict:
    """Write the report to outbox/<mission>/. A second call for the same mission is a no-op."""
    out = shared.OUTBOX_DIR / req.mission_id
    receipt = out / "delivered.json"
    if receipt.exists():
        activity.logger.info("mission %s already delivered, skipping", req.mission_id)
        return json.loads(receipt.read_text(encoding="utf-8")) | {"duplicate_call": True}
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text(render_report(req), encoding="utf-8")
    _write_json(out / "audit.json", req.audit)
    info = activity.info()
    rec = {"mission_id": req.mission_id, "url": req.url, "score": req.audit.get("score"), "rounds": req.rounds,
           "verified_by": req.verdict.get("by"), "report": str(out / "report.md"), "workflow_id": info.workflow_id}
    _write_json(receipt, rec)
    return rec
