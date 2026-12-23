"""Run a Tirion session as an Omega subagent instead of a plain subprocess.

``run_tirion`` already takes a *runner* with ``subprocess.run``'s shape, so only the launcher
changes: :func:`runner` returns one that hands the command to ``crew/omega/fixer_subagent.mjs``,
which drives Omega's ``CommandSubagentRunner`` in a ``LocalSandbox``. Everything the crew decides
stays on the Python side: the tirion flags, the working folder, the result JSON on stdout, the exit
code (75 included, so the one retry still happens) and the Checker that judges the result.

Two rules differ from a plain subprocess, both asked for:

* The sandbox is built with ``inheritEnv: false``, so the session's environment is only what
  :data:`TIRION_ENV_KEEP` selects out of the environment the crew built, plus the variables the
  sandbox always sets (PATH, HOME and the temp directories). A model session with a shell can read
  its own environment, and the crew's own settings are not its business.
* A child that outlives its limit is cancelled rather than waited on. The sandbox stops it at the
  limit the plain launcher used; the Node side then cancels, and either outcome is reported here as
  ``subprocess.TimeoutExpired`` -- the same exception the old launcher raised, which ``run_tirion``
  already turns into exit 143.
"""

import json
import os
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from crew import codebase

RUNNER_MJS = codebase.REPO / "crew" / "omega" / "fixer_subagent.mjs"
OMEGA_CORE = Path.home() / "omega-examples" / "packages" / "core" / "dist" / "index.js"
# Everything a Tirion session legitimately needs. Its credentials and model settings live in its
# own home, so the home folder is the whole of the real configuration; the FAKE_TIRION_* knobs are
# what a rehearsal's stand-in reads. Anything else of ours stays out of the session.
TIRION_ENV_KEEP = ("TIRION_HOME", "LANG", "LC_ALL")
TIRION_ENV_PREFIXES = ("FAKE_TIRION_",)
# How long the Node side may take to start, run and report beyond the child's own limit.
NODE_OVERHEAD_S = 30


def core_path() -> Path:
    """Where @omega/core is built; ``OMEGA_CORE`` overrides it, as it does for the workflow."""
    return Path(os.environ.get("OMEGA_CORE") or OMEGA_CORE)


def session_env(env: dict[str, str]) -> dict[str, str]:
    """The part of ``env`` a Tirion session needs, and nothing else."""
    return {
        name: value
        for name, value in env.items()
        if name in TIRION_ENV_KEEP or name.startswith(TIRION_ENV_PREFIXES)
    }


def runner(events: list[dict[str, Any]] | None = None, node: str | None = None):
    """A ``run_tirion`` runner that launches the command as an Omega subagent.

    ``events`` collects Omega's subagent events (started, finished, status) for the run log; the
    same list is appended to for every attempt the returned runner makes.
    """

    def run(
        command: Sequence[str],
        *,
        cwd: Path | str = ".",
        env: dict[str, str] | None = None,
        timeout: float | None = None,
        **_: Any,
    ) -> subprocess.CompletedProcess[str]:
        timeout_ms = int((timeout or 0) * 1000)
        request = {
            "command": command[0],
            "args": list(command[1:]),
            "cwd": str(cwd),
            "env": session_env(env or {}),
            "timeoutMs": timeout_ms,
            "task": f"Fixer attempt in {Path(cwd).name}",
        }
        done = subprocess.run(
            [node or "node", str(RUNNER_MJS)],
            input=json.dumps(request),
            capture_output=True,
            text=True,
            # The Node side stops the child itself; this only catches a launcher that never reports.
            timeout=(timeout or 0) + NODE_OVERHEAD_S,
            check=False,
            cwd=codebase.REPO,
            env={**os.environ, "OMEGA_CORE": str(core_path())},
        )
        reply = _reply(done)
        if events is not None:
            events.extend(reply.get("events", []))
        if reply.get("timedOut") or reply.get("cancelled"):
            raise subprocess.TimeoutExpired(
                list(command), timeout or 0, output=reply.get("stdout"), stderr=reply.get("stderr")
            )
        return subprocess.CompletedProcess(
            list(command),
            int(reply["exitCode"]),
            reply.get("stdout", ""),
            reply.get("stderr", ""),
        )

    return run


def _reply(done: subprocess.CompletedProcess[str]) -> dict[str, Any]:
    """The Node side's JSON, or an error that reads like any other failed launcher."""
    try:
        reply = json.loads(done.stdout)
    except json.JSONDecodeError:
        raise RuntimeError(
            f"the Omega subagent launcher printed no result (exit {done.returncode}): "
            f"{(done.stderr or done.stdout)[-400:]}"
        ) from None
    if reply.get("exitCode") is None:
        raise RuntimeError(f"the Omega subagent did not run: {reply.get('error', reply)}")
    return reply
