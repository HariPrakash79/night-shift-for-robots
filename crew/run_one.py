"""CLI: the whole loop for one incident, resumable.

    python -m crew.run_one data/incidents/incident_07.parquet

Each step saves its output under runs/<incident>/ and records a key for its inputs in
state.json. A rerun skips a step whose output exists and whose key is unchanged.
"""

import argparse
import hashlib
import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from crew import analyst, checker, codebase, fixer, self_check, watcher
from crew.heavy import heavy
from crew.profile import PROFILE_PATH, Profile
from crew.tirion_cli import RETRY_EXIT, Runner, total_cost
from simulator.safepath import cli_path

WORK_ROOT = Path.home() / "night-shift-work"
SPEC_DIR = Path.home() / "night-shift-replay"
RUNS = codebase.REPO / "runs"


def _key(*parts: object) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _file_key(path: Path) -> str:
    stat = path.stat()
    return _key(path.name, stat.st_size, stat.st_mtime_ns)


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _save(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


@dataclass(frozen=True)
class Settings:
    """Where things live and which collaborators to use; tests replace the slow ones."""

    work_root: Path = WORK_ROOT
    spec_dir: Path = SPEC_DIR
    profile_path: Path = PROFILE_PATH
    ref: str = codebase.CODE_REF
    runs: Path = RUNS
    tirion_runner: Runner | None = None
    job: checker.Job = checker.run_job
    tests: Callable[[Path], dict[str, Any]] = checker.run_tests
    scenarios: int = checker.SCENARIOS
    frozen_path: Path | None = checker.FROZEN_PATH  # None skips the frozen-settings check
    # The Fixer's own check_fix command writes outside its workspace, which a workspace-access
    # session must ask about; under fail-on-ask that ends the attempt. Off until it writes inside.
    self_check: bool = False


class Loop:
    """State of one incident's run: keys, timings and costs."""

    def __init__(self, out_dir: Path) -> None:
        self.out_dir = out_dir
        self.state_path = out_dir / "state.json"
        self.state: dict[str, Any] = _json(self.state_path) if self.state_path.exists() else {}
        self.steps: list[dict[str, Any]] = []

    def step(self, name: str, key: str, output: Path, work: Callable[[], dict[str, Any]]) -> Any:
        """Run ``work`` unless this step already finished with the same inputs."""
        known = self.state.get(name)
        if known and known["key"] == key and output.exists():
            self.steps.append({"step": name, "seconds": 0.0, "skipped": True, "cost_usd": None})
            return _json(output)
        started = time.perf_counter()
        result = work()  # must have saved its own files; returns {"data":..., "usage":...}
        seconds = round(time.perf_counter() - started, 1)
        self.state[name] = {"key": key, "seconds": seconds}
        _save(self.state_path, self.state)
        record = {
            "step": name,
            "seconds": seconds,
            "skipped": False,
            "cost_usd": result.get("cost_usd"),
        }
        if result.get("omega_events") is not None:  # what Omega reported about its subagent
            record["omega_events"] = result["omega_events"]
        self.steps.append(record)
        return result["data"]


class Pipeline:
    """Watcher, Analyst, then up to two rounds of Fixer and Checker for one shift."""

    def __init__(self, shift: Path, settings: Settings) -> None:
        if settings.frozen_path is not None:
            checker.verify_frozen(settings.frozen_path)
        self.shift = shift
        self.cfg = settings
        self.name = shift.stem
        self.out_dir = settings.runs / self.name
        self.work = settings.work_root / self.name
        self.loop = Loop(self.out_dir)
        self.profile = Profile.read(settings.profile_path)
        self.started = time.perf_counter()
        self.summary: dict[str, Any] = {
            "incident": self.name,
            "outcome": "not_flagged",
            "steps": self.loop.steps,
        }

    def run(self) -> dict[str, Any]:
        """Run every step that is still needed."""
        incident = self._watch()
        if incident["flagged"]:
            deployed = codebase.deployed_copy(self.work / "deployed", self.cfg.ref)
            code_key = _key(codebase.manifest(deployed))
            analysis = self._analyse(incident, deployed, code_key)
            self.summary["cause"] = analysis["cause"]
            self.summary["confidence"] = analysis["confidence"]
            if analysis["cause"] == "code_bug":
                self._fix(incident, analysis, deployed, code_key)
            else:
                self.summary["outcome"] = f"no fix attempted ({analysis['cause']})"
        return self._finish()

    def _watch(self) -> dict[str, Any]:
        path = self.out_dir / "incident.json"
        key = _key(_file_key(self.shift), _file_key(self.cfg.profile_path))

        def work() -> dict[str, Any]:
            with heavy(self.cfg.work_root):
                return {"data": watcher.watch(self.shift, self.profile, self.out_dir)}

        return self.loop.step("watcher", key, path, work)

    def _analyse(self, incident: dict[str, Any], deployed: Path, code_key: str) -> dict[str, Any]:
        path = self.out_dir / "analysis.json"

        def work() -> dict[str, Any]:
            analysis, _ = analyst.analyse(
                incident,
                self.shift,
                deployed,
                self.out_dir,
                self.cfg.tirion_runner,
                guard=heavy(self.cfg.work_root),
            )
            _save(path, analysis)
            return {"data": analysis, "cost_usd": analysis["meta"]["usage"]["cost_usd"]}

        key = _key(incident, code_key, analyst.PROMPT_VERSION)
        return self.loop.step("analyst", key, path, work)

    def _fix(
        self, incident: dict[str, Any], analysis: dict[str, Any], deployed: Path, code_key: str
    ) -> None:
        previous: dict[str, Any] | None = None
        base: Path | None = None  # the last usable attempt, which the next one builds on
        final: dict[str, Any] = {}
        for number in range(1, fixer.MAX_ATTEMPTS + 1):
            final = self._attempt(
                number,
                incident,
                analysis,
                deployed=deployed,
                code_key=code_key,
                previous=previous,
                base=base,
            )
            usable = "checks" in final
            previous = _feedback(final) if usable else final
            base = self.work / f"attempt_{number}" if usable else None
            if final["passed"]:
                break
        _save(self.out_dir / "verdict.json", final)
        record_outcome(self.summary, final)

    def _attempt(
        self,
        number: int,
        incident: dict[str, Any],
        analysis: dict[str, Any],
        *,
        deployed: Path,
        code_key: str,
        previous: dict[str, Any] | None,
        base: Path | None = None,
    ) -> dict[str, Any]:
        out_dir, work = self.out_dir, self.work
        if not (work / f"attempt_{number}").exists():  # the copy was deleted: redo the step
            self.loop.state.pop(f"fixer_{number}", None)
        patch_path = out_dir / f"fix_{number - 1}.patch"
        if base is not None and not (base.exists() and patch_path.exists()):
            base = None
        previous_patch = patch_path.read_text(encoding="utf-8") if base is not None else None
        parts: list[Any] = [analysis, code_key, previous]
        if previous_patch is not None:  # a first attempt keeps the key it always had
            parts.append(previous_patch)
        fix_key = _key(*parts)

        spec_path = self.cfg.spec_dir / f"{self.name}.json"

        def fix() -> dict[str, Any]:
            token = None
            if self.cfg.self_check and spec_path.is_file():  # its own "excess removed" command
                token = self_check.write_token(work, incident, spec_path, self.cfg.profile_path)
            fixer.run_fix(
                number,
                incident,
                analysis,
                deployed=deployed,
                work=work,
                out_dir=out_dir,
                previous_verdict=previous,
                base=base,
                previous_patch=previous_patch,
                self_check_token=token,
                runner=self.cfg.tirion_runner,
            )
            meta = _json(out_dir / f"fix_{number}_meta.json")
            return {
                "data": meta,
                "cost_usd": meta["usage"]["cost_usd"],
                "omega_events": meta.get("omega_events", []),
            }

        meta = self.loop.step(f"fixer_{number}", fix_key, out_dir / f"fix_{number}_meta.json", fix)
        verdict_path = out_dir / f"verdict_{number}.json"
        if meta["exit_code"] != 0 or meta["outside_changes"] or not meta["files_changed"]:
            unusable = {"attempt": number, "passed": False, "reason": _why_unusable(meta)}
            _save(verdict_path, unusable)
            return unusable

        patch = (out_dir / f"fix_{number}.patch").read_text(encoding="utf-8")
        check_key = _key(fix_key, patch, _file_key(spec_path), checker.settings_hash())

        def check() -> dict[str, Any]:
            with heavy(self.cfg.work_root):  # replays need about 1 GB each
                verdict = checker.check(
                    number,
                    work / f"attempt_{number}",
                    deployed=deployed,
                    incident=incident,
                    spec_path=spec_path,
                    profile=self.profile,
                    work=work,
                    ref=self.cfg.ref,
                    job=self.cfg.job,
                    tests=self.cfg.tests,
                    scenarios=self.cfg.scenarios,
                )
            _save(verdict_path, verdict)
            return {"data": verdict}

        return self.loop.step(f"checker_{number}", check_key, verdict_path, check)

    def _finish(self) -> dict[str, Any]:
        steps = self.loop.steps
        self.summary["total_seconds"] = round(time.perf_counter() - self.started, 1)
        self.summary["model_cost_usd"] = total_cost([{"cost_usd": s["cost_usd"]} for s in steps])
        _save(self.out_dir / "summary.json", self.summary)
        return self.summary


def run(shift: Path, settings: Settings | None = None) -> dict[str, Any]:
    """The loop for one shift file."""
    return Pipeline(shift, settings or Settings()).run()


def record_outcome(summary: dict[str, Any], final: dict[str, Any]) -> None:
    """Copy the last attempt's verdict into a run summary."""
    level = final.get("level", "fail")
    summary["level"] = level
    summary["needs_human"] = bool(final.get("needs_human"))
    summary["unexplained"] = final.get("unexplained")
    summary["outcome"] = {
        "pass": "fix accepted",
        "partial": "fix accepted (partial: unexplained excess, flagged for a human)",
    }.get(level, "no fix accepted")
    summary["verdict"] = final.get("checks", final.get("reason"))


def _why_unusable(meta: dict[str, Any]) -> str:
    tail = meta.get("stderr_tail", "")
    if meta.get("provider_down") or meta["exit_code"] == RETRY_EXIT:
        return f"not attempted: provider down (exit {meta['exit_code']}): {tail}"
    if meta["exit_code"] != 0:
        return f"fixer exited with {meta['exit_code']}: {tail}"
    if meta["outside_changes"]:
        return f"changed files outside robot_code/: {meta['outside_changes']}"
    return "the fixer changed nothing"


def _feedback(verdict: dict[str, Any]) -> dict[str, Any]:
    """The numbers a second attempt may see; no replay conditions are included."""
    shift = verdict["failed_shift"]
    return {
        "checks": verdict["checks"],
        "excess_removed_mean": shift["excess_removed_mean"],
        "excess_removed_min": shift["excess_removed_min"],
        "excess_removed_per_replay": [row["excess_removed"] for row in shift["seeds"]],
        "unseen_minutes_before_after": [
            verdict["unseen_scenarios"]["before"]["minutes"],
            verdict["unseen_scenarios"]["after"]["minutes"],
        ],
        "tests": verdict["tests"].get("summary") or verdict["tests"].get("reason"),
    }


def main(argv: Sequence[str] | None = None) -> None:
    """Entry point."""
    parser = argparse.ArgumentParser(description="Fix one incident end to end.")
    parser.add_argument("shift", type=cli_path)
    parser.add_argument("--work-root", type=cli_path, default=WORK_ROOT)
    parser.add_argument("--spec-dir", type=cli_path, default=SPEC_DIR)
    parser.add_argument("--profile", type=cli_path, default=PROFILE_PATH)
    parser.add_argument("--code-ref", default=codebase.CODE_REF)
    args = parser.parse_args(argv)
    settings = Settings(args.work_root, args.spec_dir, args.profile, args.code_ref)
    summary = run(args.shift, settings)
    print(f"{summary['incident']}: {summary['outcome']}")
    if summary.get("needs_human"):
        left = summary["unexplained"]["excess_remaining_mean"]
        print(f"  NEEDS A HUMAN: {left:.0%} of the excess minutes lost remain unexplained")
    for step in summary["steps"]:
        status = "skipped (already done)" if step["skipped"] else f"{step['seconds']} s"
        cost = "" if step["cost_usd"] is None else f", ${step['cost_usd']:.4f}"
        print(f"  {step['step']:<12} {status}{cost}")
    cost = summary["model_cost_usd"]
    print(f"total {summary['total_seconds']} s; model cost "
          f"{'not reported by tirion' if cost is None else f'${cost:.4f}'}")  # fmt: skip


if __name__ == "__main__":
    main()
