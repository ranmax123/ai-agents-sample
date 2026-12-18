"""Run a CLI agent as a child process with progress-based heartbeats.

The rule that catches a frozen worker: a Temporal heartbeat is sent only when the
child produces new output. A child that is alive but silent sends nothing, so the
activity's heartbeat_timeout fires on the server and Temporal retries the attempt
on another worker. As a second line of defence, the runner itself kills a child
that stays silent past `silence`, so a hung CLI doesn't hold the worker's slot.
"""
from __future__ import annotations

import asyncio
import os
import time
from dataclasses import dataclass
from typing import Callable, Optional

import psutil

from . import shared


class CliSilentError(Exception):
    """The child produced no output for longer than the silence limit."""


class CliFailedError(Exception):
    """The child exited with a non-zero code."""


@dataclass
class CliResult:
    lines: list[str]
    stderr: str
    seconds: float


def child_env() -> dict[str, str]:
    """Environment for CLI children: no nested Claude Code session variables, Codex home on D:."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("CLAUDECODE", "CLAUDE_CODE_"))}
    env["CODEX_HOME"] = shared.CODEX_HOME
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def kill_tree(pid: int) -> None:
    """Kill a process and all its descendants (Windows has no process groups to signal)."""
    try:
        parent = psutil.Process(pid)
    except psutil.NoSuchProcess:
        return
    procs = parent.children(recursive=True) + [parent]
    for p in procs:
        try:
            p.kill()
        except psutil.NoSuchProcess:
            pass
    psutil.wait_procs(procs, timeout=5)


async def run_cli(
    cmd: list[str],
    prompt: str,
    *,
    cwd: str,
    silence: float,
    on_progress: Optional[Callable[[int, str], None]] = None,
) -> CliResult:
    """Run `cmd`, write `prompt` to its stdin, and collect stdout lines.

    `on_progress(line_count, line)` is called for every stdout line; the activity
    uses it to heartbeat. Raises CliSilentError if no line arrives within
    `silence` seconds, CliFailedError on a non-zero exit.
    """
    t0 = time.monotonic()
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        cwd=cwd,
        env=child_env(),
        limit=16 * 1024 * 1024,
    )
    assert proc.stdin and proc.stdout and proc.stderr
    stderr_task = asyncio.create_task(proc.stderr.read())
    lines: list[str] = []
    try:
        proc.stdin.write(prompt.encode("utf-8"))
        await proc.stdin.drain()
        proc.stdin.close()
        while True:
            try:
                raw = await asyncio.wait_for(proc.stdout.readline(), timeout=silence)
            except asyncio.TimeoutError:
                raise CliSilentError(f"no output for {silence:.0f}s from {os.path.basename(cmd[0])}")
            if not raw:
                break
            line = raw.decode("utf-8", "replace").rstrip("\r\n")
            lines.append(line)
            if on_progress:
                on_progress(len(lines), line)
        code = await proc.wait()
        err = (await stderr_task).decode("utf-8", "replace")
        if code != 0:
            raise CliFailedError(f"{os.path.basename(cmd[0])} exited {code}: {err[-600:]}")
        return CliResult(lines=lines, stderr=err, seconds=time.monotonic() - t0)
    finally:
        if proc.returncode is None:
            kill_tree(proc.pid)
            try:
                await asyncio.wait_for(proc.wait(), timeout=5)
            except asyncio.TimeoutError:
                pass
        if not stderr_task.done():
            stderr_task.cancel()
