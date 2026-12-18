"""The Checker: plain Python, no model. It decides whether a fix is accepted.

All of these must hold:
1. The failed shift, replayed with the fix, keeps at most 20% of the excess minutes lost
   (minutes beyond each flagged robot's healthy usual) that it had before the fix.
2. On 300 unseen 10-minute, one-zone scenarios the fix is no worse than the deployed code.
3. The existing tests pass, and nothing outside robot_code/ changed.

Replays run in subprocesses inside code trees, so the code under test is the code that runs.
"""

import json
import re
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from crew import codebase
from crew.profile import Profile
from crew.watcher import LOST

MAX_REMAINING_EXCESS = 0.20  # a fix must remove at least 80% of the excess
MAX_MINUTES_WORSE = 0.01  # unseen scenarios: at most 1% more minutes lost in total
MAX_TASKS_WORSE = 0.005  # ... and at most 0.5% fewer tasks done
REPLAY_TOLERANCE_MIN = 0.01  # replay must reproduce the incident's own figures
SCENARIOS = 300
SCENARIO_TICKS = 600
TEST_TIMEOUT_S = 900
JOB_TIMEOUT_S = 600

Job = Callable[[Path, str, Path, Path, Sequence[str]], Any]


def run_job(tree: Path, kind: str, spec_path: Path, out: Path, extra: Sequence[str] = ()) -> Any:
    """Run one replay job inside ``tree`` and return what it wrote."""
    command = [
        sys.executable,
        "-B",
        "-m",
        "crew.replay_job",
        kind,
        str(spec_path),
        str(out),
        *extra,
    ]
    subprocess.run(command, cwd=tree, check=True, capture_output=True, timeout=JOB_TIMEOUT_S)
    return json.loads(out.read_text(encoding="utf-8"))


def run_tests(tree: Path) -> dict[str, Any]:
    """The project's own test suite, run in ``tree``."""
    started = time.perf_counter()
    done = subprocess.run(
        [sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider"],
        cwd=tree,
        capture_output=True,
        text=True,
        timeout=TEST_TIMEOUT_S,
        check=False,
    )
    tail = done.stdout.strip().splitlines()[-1] if done.stdout.strip() else ""
    counts = {word: int(n) for n, word in re.findall(r"(\d+) (passed|failed|error|errors)", tail)}
    return {
        "ran": True,
        "exit_code": done.returncode,
        "summary": tail,
        "passed": counts.get("passed", 0),
        "failed": counts.get("failed", 0) + counts.get("error", 0) + counts.get("errors", 0),
        "seconds": round(time.perf_counter() - started, 1),
    }


def excess(minutes: dict[str, float], robots: Sequence[int], usual: dict[int, float]) -> float:
    """Minutes lost beyond the usual, summed over the robots (signed, so noise cancels)."""
    return sum(minutes[str(robot)] - usual[robot] for robot in robots)


def shift_numbers(
    before: dict[str, Any],
    after: dict[str, Any],
    incident: dict[str, Any],
    profile: Profile,
) -> dict[str, Any]:
    """Every number behind check 1."""
    zone_robots = [int(r) for r in before["minutes"]]
    robots = [r for r in incident["robot_ids"] if r in zone_robots]
    usual = {r: float(profile.own[LOST, r, -1]) for r in zone_robots}
    reported = {r["robot_id"]: r["minutes_lost"] for r in incident["robots"]}
    mismatch = max(
        (
            abs(before["minutes"][str(r)] - m)
            for r, m in reported.items()
            if str(r) in before["minutes"]
        ),
        default=0.0,
    )
    excess_before = excess(before["minutes"], robots, usual)
    excess_after = excess(after["minutes"], robots, usual)
    kept = excess_after / excess_before if excess_before > 0 else None
    return {
        "robots": robots,
        "excess_minutes_before": round(excess_before, 2),
        "excess_minutes_after": round(excess_after, 2),
        "excess_kept": None if kept is None else round(kept, 4),
        "excess_removed": None if kept is None else round(1 - kept, 4),
        "zone_minutes_before": round(sum(before["minutes"].values()), 2),
        "zone_minutes_after": round(sum(after["minutes"].values()), 2),
        "tasks_done_before": before["tasks_done"],
        "tasks_done_after": after["tasks_done"],
        "replay_matches_incident_within_min": round(mismatch, 4),
        "identical_to_before": before["digest"] == after["digest"],
        "passed": kept is not None and kept <= MAX_REMAINING_EXCESS,
        "replay_valid": mismatch <= REPLAY_TOLERANCE_MIN,
    }


def _totals(rows: list[dict[str, Any]]) -> dict[str, float]:
    return {
        "minutes": round(sum(r["minutes"] for r in rows), 2),
        "tasks_done": sum(r["tasks_done"] for r in rows),
        "tasks_released": sum(r["tasks_released"] for r in rows),
    }


def unseen_numbers(before: list[dict[str, Any]], after: list[dict[str, Any]]) -> dict[str, Any]:
    """Every number behind check 2; scenarios are paired by seed."""
    pairs = list(zip(before, after, strict=True))
    if any(b["seed"] != a["seed"] for b, a in pairs):
        raise ValueError("before and after replays used different seeds")
    halves = {}
    for name, flag in (("healthy", False), ("with_conditions", True)):
        chosen = [(b, a) for b, a in pairs if b["conditions"] is flag]
        halves[name] = {
            "before": _totals([b for b, _ in chosen]),
            "after": _totals([a for _, a in chosen]),
        }
    total_before, total_after = _totals(before), _totals(after)
    minutes_ok = total_after["minutes"] <= total_before["minutes"] * (1 + MAX_MINUTES_WORSE)
    tasks_ok = total_after["tasks_done"] >= total_before["tasks_done"] * (1 - MAX_TASKS_WORSE)
    return {
        "scenarios": len(pairs),
        "ticks_each": SCENARIO_TICKS,
        "first_seed": before[0]["seed"] if before else None,
        "before": total_before,
        "after": total_after,
        "by_kind": halves,
        "scenarios_with_more_minutes": sum(a["minutes"] > b["minutes"] + 1e-9 for b, a in pairs),
        "scenarios_with_fewer_minutes": sum(a["minutes"] < b["minutes"] - 1e-9 for b, a in pairs),
        "minutes_ok": minutes_ok,
        "tasks_ok": tasks_ok,
        "passed": minutes_ok and tasks_ok,
    }


def check(
    number: int,
    attempt_dir: Path,
    *,
    deployed: Path,
    incident: dict[str, Any],
    spec_path: Path,
    profile: Profile,
    work: Path,
    ref: str = codebase.CODE_REF,
    job: Job = run_job,
    tests: Callable[[Path], dict[str, Any]] = run_tests,
    scenarios: int = SCENARIOS,
) -> dict[str, Any]:
    """Run every check on one fix attempt and return the verdict."""
    started = time.perf_counter()
    before_tree = work / "tree_deployed"
    if not before_tree.exists():
        codebase.full_tree(before_tree, ref)
    after_tree = codebase.full_tree(work / f"tree_fix_{number}", ref)
    codebase.shutil.rmtree(after_tree / "robot_code")
    codebase.shutil.copytree(
        attempt_dir / "robot_code", after_tree / "robot_code",
        ignore=codebase.shutil.ignore_patterns("__pycache__"),
    )  # fmt: skip
    outside = codebase.outside_changes(attempt_dir, deployed)
    extra = ["--count", str(scenarios), "--ticks", str(SCENARIO_TICKS)]

    def replay(tree: Path, name: str, kind: str, args: Sequence[str] = ()) -> Any:
        return job(tree, kind, spec_path, work / f"{name}.json", args)

    shift = shift_numbers(
        replay(before_tree, "shift_before", "shift"),
        replay(after_tree, f"shift_after_{number}", "shift"),
        incident,
        profile,
    )
    unseen = unseen_numbers(
        replay(before_tree, "unseen_before", "unseen", extra),
        replay(after_tree, f"unseen_after_{number}", "unseen", extra),
    )
    replays_ok = shift["passed"] and shift["replay_valid"] and unseen["passed"] and not outside
    if replays_ok:
        test_numbers = tests(after_tree)
    else:
        test_numbers = {"ran": False, "reason": "an earlier check already failed"}
    tests_ok = bool(test_numbers["ran"]) and test_numbers["exit_code"] == 0
    return {
        "attempt": number,
        "passed": replays_ok and tests_ok,
        "checks": {
            "failed_shift_excess_removed_at_least_80pct": shift["passed"],
            "replay_reproduces_the_incident": shift["replay_valid"],
            "unseen_scenarios_no_worse": unseen["passed"],
            "nothing_outside_robot_code_changed": not outside,
            "existing_tests_pass": tests_ok,
        },
        "failed_shift": shift,
        "unseen_scenarios": unseen,
        "outside_changes": outside,
        "tests": test_numbers,
        "seconds": round(time.perf_counter() - started, 1),
    }
