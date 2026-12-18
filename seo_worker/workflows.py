"""SEOAuditWorkflow: fetch -> (audit -> verify) x up to N rounds -> deliver."""
from __future__ import annotations

from datetime import timedelta

from temporalio import workflow
from temporalio.common import RetryPolicy
from temporalio.exceptions import ApplicationError

with workflow.unsafe.imports_passed_through():
    from . import shared
    from .activities import deliver, fetch_page, run_audit, verify_audit
    from .shared import AuditRequest, DeliverRequest, MissionInput, VerifyRequest

CLI_RETRY = RetryPolicy(initial_interval=timedelta(seconds=2), backoff_coefficient=2.0, maximum_attempts=4)


@workflow.defn
class SEOAuditWorkflow:
    def __init__(self) -> None:
        self._status: dict = {"phase": "starting", "round": 0, "rounds": []}

    @workflow.query
    def status(self) -> dict:
        """Live state for the panel: phase, current round, and each round's verdict."""
        return self._status

    def _phase(self, phase: str, **kw) -> None:
        self._status.update(phase=phase, **kw)

    @workflow.run
    async def run(self, m: MissionInput) -> dict:
        self._status.update(url=m.url, mission_id=m.mission_id, max_rounds=m.max_rounds)
        self._phase("fetching")
        page = await workflow.execute_activity(
            fetch_page, m.url,
            start_to_close_timeout=timedelta(seconds=60),
            retry_policy=RetryPolicy(maximum_attempts=3),
        )
        self._status["page"] = {k: page[k] for k in ("title", "word_count", "h1_count", "images_missing_alt")}

        feedback: list[str] = []
        for rnd in range(1, m.max_rounds + 1):
            self._phase("auditing", round=rnd)
            audit = await workflow.execute_activity(
                run_audit,
                AuditRequest(m.mission_id, rnd, page, feedback, m.inject_defect, m.stall_first_attempt),
                start_to_close_timeout=timedelta(minutes=10),
                heartbeat_timeout=shared.AUDIT_SILENCE - shared.HEARTBEAT_GRACE,
                retry_policy=CLI_RETRY,
            )
            self._phase("verifying", round=rnd)
            verdict = await workflow.execute_activity(
                verify_audit,
                VerifyRequest(m.mission_id, rnd, page, audit),
                start_to_close_timeout=timedelta(minutes=10),
                heartbeat_timeout=shared.VERIFY_SILENCE - shared.HEARTBEAT_GRACE,
                retry_policy=CLI_RETRY,
            )
            self._status["rounds"].append(
                {"round": rnd, "accepted": verdict["accepted"], "by": verdict.get("by"),
                 "problems": verdict.get("problems", [])[:6], "defect": bool(audit.get("_defect_injected"))}
            )
            if verdict["accepted"]:
                self._phase("delivering")
                receipt = await workflow.execute_activity(
                    deliver,
                    DeliverRequest(m.mission_id, m.url, rnd, audit, verdict),
                    start_to_close_timeout=timedelta(seconds=60),
                    retry_policy=RetryPolicy(maximum_attempts=5),
                )
                self._phase("delivered")
                return receipt
            feedback = verdict.get("problems", [])
            workflow.logger.info("round %s rejected, returning %s problems for correction", rnd, len(feedback))

        self._phase("needs a person")
        raise ApplicationError(
            f"audit rejected {m.max_rounds} times; last problems: {'; '.join(feedback[:3])}",
            type="RejectedTooOften", non_retryable=True,
        )
