"""The Checker: plain Python, no model. It decides whether a fix is accepted.

Checker version 1. All of these must hold:
1. The failed shift is replayed under five seeds (the incident's own plus four others). Over
   them the fix removes at least 70% of the excess minutes lost (minutes beyond each flagged
   robot's healthy usual) on average, and no seed removes less than 50%.
2. On 300 unseen 10-minute, one-zone scenarios the fix is no worse than the deployed code.
3. The existing tests pass, and nothing outside robot_code/ changed.

Verdict levels: ``fail``; ``pass``; ``partial``, which passed but leaves more than 15% of the
excess unremoved. That remainder is unexplained and is flagged for a human.

Replays run in subprocesses inside code trees, so the code under test is the code that runs.
The settings that decide a verdict are frozen in runs/checker_v1.json (see ``freeze``).
"""

import argparse
import hashlib
import json
import re
import statistics
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from crew import codebase
from crew.profile import Profile
from crew.replay_job import FIRST_UNSEEN_SEED
from crew.watcher import LOST
from simulator.safepath import cli_path

CHECKER_VERSION = 1
EXTRA_SHIFT_SEEDS = (4001, 4002, 4003, 4004)  # replayed besides the incident's own seed
MIN_MEAN_REMOVED = 0.70  # on average a fix removes at least 70% of the excess ...
MIN_SEED_REMOVED = 0.50  # ... and no replay removes less than 50%
PARTIAL_REMAINING = 0.15  # a pass that leaves more than this is only "partial"
MAX_MINUTES_WORSE = 0.01  # unseen scenarios: at most 1% more minutes lost in total
MAX_TASKS_WORSE = 0.005  # ... and at most 0.5% fewer tasks done
REPLAY_TOLERANCE_MIN = 0.01  # replay must reproduce the incident's own figures
SCENARIOS = 300
SCENARIO_TICKS = 600
REPLAY_WORKERS = 2  # shift replays at a time; each needs about 1 GB
TEST_TIMEOUT_S = 900
JOB_TIMEOUT_S = 600
FROZEN_PATH = codebase.REPO / "runs" / "checker_v1.json"

STAT_KEYS = ("excess_removed_mean", "excess_removed_min", "excess_removed_max", "excess_removed_sd")

Job = Callable[[Path, str, Path, Path, Sequence[str]], Any]


def settings() -> dict[str, Any]:
    """Everything that decides a verdict, apart from the code under test."""
    return {
        "version": CHECKER_VERSION,
        "extra_shift_seeds": list(EXTRA_SHIFT_SEEDS),
        "min_mean_removed": MIN_MEAN_REMOVED,
        "min_seed_removed": MIN_SEED_REMOVED,
        "partial_remaining": PARTIAL_REMAINING,
        "max_minutes_worse": MAX_MINUTES_WORSE,
        "max_tasks_worse": MAX_TASKS_WORSE,
        "replay_tolerance_min": REPLAY_TOLERANCE_MIN,
        "unseen_scenarios": SCENARIOS,
        "unseen_ticks": SCENARIO_TICKS,
        "first_unseen_seed": FIRST_UNSEEN_SEED,
    }


def settings_hash() -> str:
    """Fingerprint of ``settings()``."""
    text = json.dumps(settings(), sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def freeze(path: Path = FROZEN_PATH, now: datetime | None = None) -> dict[str, Any]:
    """Record the settings and the time they were frozen; an existing record is never changed."""
    if path.exists():
        raise FileExistsError(f"{path} already exists: version {CHECKER_VERSION} is frozen")
    stamp = (now or datetime.now(UTC)).isoformat(timespec="seconds")  # metadata, not simulation
    record = {
        "checker_version": CHECKER_VERSION,
        "frozen_at_utc": stamp,
        "settings": settings(),
        "settings_sha256": settings_hash(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def verify_frozen(path: Path = FROZEN_PATH) -> dict[str, Any]:
    """Raise unless the current settings are the frozen ones."""
    if not path.is_file():
        raise RuntimeError(f"no frozen checker settings at {path}")
    record = json.loads(path.read_text(encoding="utf-8"))
    if record["settings_sha256"] != settings_hash():
        raise RuntimeError(
            f"checker settings changed since they were frozen (version {record['checker_version']}"
            f" at {record['frozen_at_utc']}); a changed rule needs a new version"
        )
    return record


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
    words = "passed|failed|errors|error|skipped"
    counts = {word: int(n) for n, word in re.findall(rf"(\d+) ({words})", tail)}
    return {
        "ran": True,
        "exit_code": done.returncode,
        "summary": tail,
        "passed": counts.get("passed", 0),
        "failed": counts.get("failed", 0) + counts.get("error", 0) + counts.get("errors", 0),
        "skipped": counts.get("skipped", 0),
        "seconds": round(time.perf_counter() - started, 1),
    }


def excess(minutes: dict[str, float], robots: Sequence[int], usual: dict[int, float]) -> float:
    """Minutes lost beyond the usual, summed over the robots (signed, so noise cancels)."""
    return sum(minutes[str(robot)] - usual[robot] for robot in robots)


def _spread(removed: list[float]) -> dict[str, float]:
    return {
        "excess_removed_mean": statistics.mean(removed),
        "excess_removed_min": min(removed),
        "excess_removed_max": max(removed),
        "excess_removed_sd": statistics.stdev(removed) if len(removed) > 1 else 0.0,
    }


def shift_numbers(
    before: Mapping[int, dict[str, Any]],
    after: Mapping[int, dict[str, Any]],
    incident: dict[str, Any],
    profile: Profile,
    original_seed: int,
) -> dict[str, Any]:
    """Every number behind check 1. ``before`` and ``after`` map seed to a shift replay."""
    zone_robots = [int(r) for r in before[original_seed]["minutes"]]
    robots = [r for r in incident["robot_ids"] if r in zone_robots]
    usual = {r: float(profile.own[LOST, r, -1]) for r in zone_robots}
    reported = {r["robot_id"]: r["minutes_lost"] for r in incident["robots"]}
    minutes = before[original_seed]["minutes"]
    mismatch = max(
        (abs(minutes[str(r)] - m) for r, m in reported.items() if str(r) in minutes),
        default=0.0,
    )
    rows, removed = [], []
    for seed in before:
        excess_before = excess(before[seed]["minutes"], robots, usual)
        excess_after = excess(after[seed]["minutes"], robots, usual)
        share = 1 - excess_after / excess_before if excess_before > 0 else None
        rows.append(
            {
                "seed": seed,
                "excess_minutes_before": round(excess_before, 2),
                "excess_minutes_after": round(excess_after, 2),
                "excess_removed": None if share is None else round(share, 4),
                "tasks_done_before": before[seed]["tasks_done"],
                "tasks_done_after": after[seed]["tasks_done"],
            }
        )
        removed.append(share)
    complete = all(share is not None for share in removed)
    stats = (
        _spread([s for s in removed if s is not None])
        if complete
        else dict.fromkeys(STAT_KEYS, 0.0)
    )
    mean_ok = complete and stats["excess_removed_mean"] >= MIN_MEAN_REMOVED
    min_ok = complete and stats["excess_removed_min"] >= MIN_SEED_REMOVED
    remaining = 1 - stats["excess_removed_mean"] if complete else None
    return {
        "robots": robots,
        "seeds": rows,
        **{name: (round(value, 4) if complete else None) for name, value in stats.items()},
        "excess_remaining_mean": None if remaining is None else round(remaining, 4),
        "excess_minutes_remaining_mean": round(
            statistics.mean(row["excess_minutes_after"] for row in rows), 2
        ),
        "zone_minutes_before": round(sum(sum(b["minutes"].values()) for b in before.values()), 2),
        "zone_minutes_after": round(sum(sum(a["minutes"].values()) for a in after.values()), 2),
        "replay_matches_incident_within_min": round(mismatch, 4),
        "identical_to_before": all(before[s]["digest"] == after[s]["digest"] for s in before),
        "mean_ok": mean_ok,
        "min_ok": min_ok,
        "passed": mean_ok and min_ok,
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


def _shift_replays(
    job: Job, trees: Mapping[str, Path], spec_path: Path, work: Path
) -> dict[str, dict[int, dict[str, Any]]]:
    """Replay the failed shift in every tree under every seed, a few at a time."""
    raw = json.loads(spec_path.read_text(encoding="utf-8"))
    seeds = [raw["seed"], *(s for s in EXTRA_SHIFT_SEEDS if s != raw["seed"])]
    specs = work / "specs"
    specs.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        (specs / f"seed_{seed}.json").write_text(json.dumps({**raw, "seed": seed}))

    def one(item: tuple[str, int]) -> dict[str, Any]:
        label, seed = item
        spec, out = specs / f"seed_{seed}.json", work / f"shift_{label}_{seed}.json"
        return job(trees[label], "shift", spec, out, ())

    items = [(label, seed) for label in trees for seed in seeds]
    with ThreadPoolExecutor(REPLAY_WORKERS) as pool:
        results = list(pool.map(one, items))
    found: dict[str, dict[int, dict[str, Any]]] = {label: {} for label in trees}
    for (label, seed), result in zip(items, results, strict=True):
        found[label][seed] = result
    return found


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

    original_seed = json.loads(spec_path.read_text(encoding="utf-8"))["seed"]
    shifts = _shift_replays(job, {"before": before_tree, "after": after_tree}, spec_path, work)
    shift = shift_numbers(shifts["before"], shifts["after"], incident, profile, original_seed)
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
    passed = replays_ok and tests_ok
    partial = passed and shift["excess_remaining_mean"] > PARTIAL_REMAINING
    return {
        "attempt": number,
        "passed": passed,
        "level": "partial" if partial else "pass" if passed else "fail",
        "needs_human": partial,
        "unexplained": _unexplained(shift) if partial else None,
        "checker": {
            "version": CHECKER_VERSION,
            "settings_sha256": settings_hash(),
            "shift_seeds": [row["seed"] for row in shift["seeds"]],
            "unseen_scenarios_run": scenarios,
        },
        "checks": {
            "failed_shift_mean_excess_removed_at_least_70pct": shift["mean_ok"],
            "failed_shift_no_seed_below_50pct": shift["min_ok"],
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


def _unexplained(shift: dict[str, Any]) -> dict[str, Any]:
    return {
        "excess_remaining_mean": shift["excess_remaining_mean"],
        "excess_minutes_remaining_mean": shift["excess_minutes_remaining_mean"],
        "note": (
            f"The fix passed every check, but more than {PARTIAL_REMAINING:.0%} of the excess "
            "minutes lost remain. Their cause is unexplained and a human should look at it."
        ),
    }


def main(argv: Sequence[str] | None = None) -> None:
    """``python -m crew.checker freeze [PATH]`` records the frozen settings."""
    parser = argparse.ArgumentParser(description="Freeze or verify the Checker's settings.")
    parser.add_argument("action", choices=["freeze", "verify"])
    parser.add_argument("path", type=cli_path, nargs="?", default=FROZEN_PATH)
    args = parser.parse_args(argv)
    record = freeze(args.path) if args.action == "freeze" else verify_frozen(args.path)
    print(
        f"checker version {record['checker_version']}, frozen {record['frozen_at_utc']}, "
        f"settings {record['settings_sha256'][:12]}"
    )


if __name__ == "__main__":
    main()
