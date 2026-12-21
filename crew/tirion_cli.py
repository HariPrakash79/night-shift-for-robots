"""Run the `tirion` command line headlessly and keep its result.

Exit 75 means the provider was unreachable and the same command is safe to repeat.
"""

import json
import os
import subprocess
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

RETRY_EXIT = 75
GRACE_S = 60  # extra time for tirion to write its result after its own --timeout fires

Runner = Callable[..., subprocess.CompletedProcess[str]]
# Settings only the crew's own steps need. A model session with a shell could read them, and
# they name the replay-spec folder that only the Checker may use.
SCRUBBED_ENV = ("CREW_STAGED_ARGS", "NIGHT_STOP_FLAG", "OMEGA_CORE", "PYTHON_BIN")


class ProviderDownError(RuntimeError):
    """The provider stayed unreachable after the one retry (exit 75 twice)."""


@dataclass(frozen=True)
class CliRun:
    """One finished tirion invocation."""

    exit_code: int
    result: dict[str, Any] | None
    stderr: str
    seconds: float
    attempts: int


# What tirion prints when the provider, not the work, is at fault. Exit 75 is its own signal for
# "unreachable, safe to repeat", but a plan or quota that has run out exits 1 with one of these.
PROVIDER_DOWN_MESSAGES = (
    "plan is unavailable",
    "plan unavailable",
    "provider is unavailable",
    "no provider",
    "service unavailable",
    "overloaded",
    "rate limit",
    "usage limit",
    "quota",
    "insufficient credit",
)


def provider_down(run: CliRun) -> bool:
    """True if the run failed because the provider was unusable, not because of the task."""
    if run.exit_code == RETRY_EXIT:
        return True
    lowered = run.stderr.lower()
    return run.exit_code != 0 and any(text in lowered for text in PROVIDER_DOWN_MESSAGES)


def short_error(text: str, limit: int = 200) -> str:
    """The tail of an error message on one line, for a log or a report."""
    return " ".join(text.split())[-limit:]


def binary() -> str:
    """The tirion executable; tests point TIRION_BIN at a fake one."""
    return os.environ.get("TIRION_BIN", "tirion")


def child_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """The environment of a tirion run: ours without the crew's settings, plus ``extra``."""
    kept = {name: value for name, value in os.environ.items() if name not in SCRUBBED_ENV}
    return {**kept, **(extra or {})}


def _parse(text: str) -> dict[str, Any] | None:
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def run_tirion(
    args: Sequence[str],
    cwd: Path,
    timeout_s: int,
    runner: Runner | None = None,
    *,
    extra_env: dict[str, str] | None = None,
) -> CliRun:
    """Run once, and once more if the provider could not be reached."""
    runner = runner or subprocess.run
    started = time.perf_counter()
    done: subprocess.CompletedProcess[str] | None = None
    attempts = 0
    while attempts < 2:  # noqa: PLR2004 - one retry, as agreed
        attempts += 1
        try:
            done = runner(
                [binary(), *args],
                cwd=cwd,
                env=child_env(extra_env),
                capture_output=True,
                text=True,
                timeout=timeout_s + GRACE_S,
                check=False,
            )
        except subprocess.TimeoutExpired as error:
            stderr = error.stderr if isinstance(error.stderr, str) else ""
            return CliRun(143, None, stderr, time.perf_counter() - started, attempts)
        if done.returncode != RETRY_EXIT:
            break
    assert done is not None
    return CliRun(
        done.returncode, _parse(done.stdout), done.stderr, time.perf_counter() - started, attempts
    )


def usage(result: dict[str, Any] | None) -> dict[str, Any]:
    """Tokens and cost as reported by tirion, found by key name.

    The shape of the result JSON is not documented in the help text, so this reports every
    numeric value whose key mentions cost, usd or tokens, and picks the shallowest cost.
    """
    found: dict[str, float] = {}

    def walk(node: Any, path: str) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                walk(value, f"{path}.{key}" if path else str(key))
        elif isinstance(node, (int, float)) and not isinstance(node, bool):
            name = path.lower()
            if any(word in name for word in ("cost", "usd", "token")):
                found[path] = node

    walk(result, "")
    micros = found.get(
        "usage.turn.estimated_usd_micros", found.get("usage.session.estimated_usd_micros")
    )
    if micros is not None:  # tirion's own estimate, in millionths of a dollar
        return {"cost_usd": micros / 1_000_000, "cost_is_estimate": True, "reported": found}
    costs = sorted((p for p in found if "cost" in p.lower() or "usd" in p.lower()), key=_depth)
    return {"cost_usd": found[costs[0]] if costs else None, "reported": found}


def _depth(path: str) -> int:
    return path.count(".")


def total_cost(usages: Sequence[dict[str, Any]]) -> float | None:
    """Sum of the costs that were reported; None if none was."""
    costs = [u["cost_usd"] for u in usages if u.get("cost_usd") is not None]
    return float(sum(costs)) if costs else None
