"""One workflow step per command: ``python -m crew.staged STEP SHIFT``.

The Omega workflow runs these steps in order. Each step reads what earlier steps saved under
runs/<incident>/, does its part through the same code as ``crew.run_one`` (so a step that already
finished is skipped by its input key), saves its output, and prints one JSON line. Steps that no
longer apply, such as a second attempt after a pass, report why they were skipped.
"""

import argparse
import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from crew import codebase, dry_run
from crew.run_one import (
    Pipeline,
    Settings,
    _feedback,
    _json,
    _key,
    _save,
    record_outcome,
)
from crew.tirion_cli import ProviderDownError, total_cost
from simulator.safepath import cli_path

STEPS = ("watch", "analyse", "attempt_1", "attempt_2", "finish")
STOP_FLAG_ENV = "NIGHT_STOP_FLAG"  # when this file exists, no new model work is started
NOT_ATTEMPTED = "not_attempted.json"


def _not_attempted(out: Path, reason: str, step: str, detail: str = "") -> dict[str, Any]:
    _save(out / NOT_ATTEMPTED, {"reason": reason, "step": step, "detail": detail})
    return {"step": step, "not_attempted": reason, "detail": detail}


def clear_provider_down(out: Path) -> list[str]:
    """Forget the steps that stopped because the provider was unusable, so a retry redoes them.

    A finished step is skipped on a rerun, which is right for work that was actually done. A step
    the provider refused did no work, so its saved record has to go or the retry just reads it
    back. Returns the names of the steps that were cleared.
    """
    state = _json(out / "state.json") if (out / "state.json").exists() else {}
    cleared: list[str] = []
    for meta_path in sorted(out.glob("fix_*_meta.json")):
        meta = _json(meta_path)
        if not meta.get("provider_down"):
            continue
        number = meta_path.name.split("_")[1]
        for name in (f"fix_{number}.json", f"fix_{number}.patch", f"verdict_{number}.json"):
            (out / name).unlink(missing_ok=True)
        meta_path.unlink(missing_ok=True)
        for step in (f"fixer_{number}", f"checker_{number}"):
            if state.pop(step, None) is not None:
                cleared.append(step)
    if not (out / "analysis.json").exists() and state.pop("analyst", None) is not None:
        cleared.append("analyst")
    if cleared:
        _save(out / "state.json", state)
    (out / NOT_ATTEMPTED).unlink(missing_ok=True)
    return cleared


def _model_work_done(step: str, out: Path) -> bool:
    name = "analysis.json" if step == "analyse" else f"fix_{step[-1]}_meta.json"
    return (out / name).exists()


def _skip_reason(step: str, out: Path, incident: dict[str, Any]) -> str | None:
    if not incident["flagged"]:
        return "not flagged"
    if (out / NOT_ATTEMPTED).exists():
        return "not attempted"
    if step == "analyse":
        return None
    cause = _json(out / "analysis.json")["cause"]
    if cause != "code_bug":
        return f"cause is {cause}"
    if step == "attempt_2" and _json(out / "verdict_1.json").get("passed"):
        return "attempt 1 passed"
    return None


def _carry_over(pipe: Pipeline, number: int) -> tuple[dict[str, Any] | None, Path | None]:
    """What attempt ``number`` inherits from the one before it, as ``_fix`` passes it on."""
    if number == 1:
        return None, None
    last = _json(pipe.out_dir / f"verdict_{number - 1}.json")
    if "checks" not in last:
        return last, None
    return _feedback(last), pipe.work / f"attempt_{number - 1}"


def _cost(out: Path, name: str) -> float | None:
    if name == "analyst":
        path, keys = out / "analysis.json", ("meta", "usage")
    elif name.startswith("fixer_"):
        path, keys = out / f"fix_{name[-1]}_meta.json", ("usage",)
    else:
        return None
    if not path.exists():
        return None
    data = _json(path)
    for key in keys:
        data = data[key]
    return data.get("cost_usd")


def _omega_events(out: Path, name: str) -> list[dict[str, Any]] | None:
    """What Omega traced for a Fixer attempt's subagent, read back from the attempt's own record.

    Every step of a night runs as its own process, so the summary is rebuilt here from the files
    the steps saved; the events cannot be carried in memory the way a single ``run_one`` does.
    """
    if not name.startswith("fixer_"):
        return None
    path = out / f"fix_{name[-1]}_meta.json"
    return _json(path).get("omega_events", []) if path.exists() else None


def _finish(pipe: Pipeline, incident: dict[str, Any]) -> dict[str, Any]:
    out = pipe.out_dir
    steps: list[dict[str, Any]] = []
    for name, known in pipe.loop.state.items():
        step = {
            "step": name,
            "seconds": known["seconds"],
            "skipped": False,
            "cost_usd": _cost(out, name),
        }
        events = _omega_events(out, name)
        if events is not None:
            step["omega_events"] = events
        steps.append(step)
    summary: dict[str, Any] = {"incident": pipe.name, "outcome": "not_flagged", "steps": steps}
    if incident["flagged"] and (out / "analysis.json").exists():
        analysis = _json(out / "analysis.json")
        summary["cause"], summary["confidence"] = analysis["cause"], analysis["confidence"]
        last = next(
            (p for p in (out / "verdict_2.json", out / "verdict_1.json") if p.exists()), None
        )
        if analysis["cause"] != "code_bug":
            summary["outcome"] = f"no fix attempted ({analysis['cause']})"
        elif last is not None:
            final = _json(last)
            _save(out / "verdict.json", final)
            record_outcome(summary, final)
    if (out / NOT_ATTEMPTED).exists():
        record = _json(out / NOT_ATTEMPTED)
        summary["outcome"] = f"not attempted: {record['reason']}"
        summary["reason_detail"] = record.get("detail", "")
    summary["total_seconds"] = round(sum(s["seconds"] for s in steps), 1)
    summary["model_cost_usd"] = total_cost([{"cost_usd": s["cost_usd"]} for s in steps])
    _save(out / "summary.json", summary)
    return summary


def run_step(step: str, shift: Path, settings: Settings | None = None) -> dict[str, Any]:
    """Run one step of the loop for ``shift`` and say what happened."""
    pipe = Pipeline(shift, settings or Settings())
    out = pipe.out_dir
    if step == "watch":
        incident = pipe._watch()
        return {
            "step": step,
            "flagged": incident["flagged"],
            "fleet_minutes_lost_above_usual": incident.get("fleet_minutes_lost_above_usual", 0.0),
        }
    incident = _json(out / "incident.json")
    if step == "finish":
        return {"step": step, "outcome": _finish(pipe, incident)["outcome"]}
    reason = _skip_reason(step, out, incident)
    if reason:
        return {"step": step, "skipped": reason}
    stop = os.environ.get(STOP_FLAG_ENV)
    if stop and Path(stop).exists() and not _model_work_done(step, out):
        return _not_attempted(out, "budget", step)
    return _model_step(pipe, step, incident)


def _model_step(pipe: Pipeline, step: str, incident: dict[str, Any]) -> dict[str, Any]:
    """The analyst or one fix attempt with its check."""
    out = pipe.out_dir
    deployed = codebase.deployed_copy(pipe.work / "deployed", pipe.cfg.ref)
    code_key = _key(codebase.manifest(deployed))
    if step == "analyse":
        try:
            analysis = pipe._analyse(incident, deployed, code_key)
        except ProviderDownError as error:
            return _not_attempted(out, "provider down", step, str(error))
        return {"step": step, "cause": analysis["cause"], "confidence": analysis["confidence"]}
    number = int(step.rsplit("_", 1)[1])
    previous, base = _carry_over(pipe, number)
    final = pipe._attempt(
        number,
        incident,
        _json(out / "analysis.json"),
        deployed=deployed,
        code_key=code_key,
        previous=previous,
        base=base,
    )
    reason = str(final.get("reason", ""))
    if reason.startswith("not attempted"):
        return _not_attempted(out, "provider down", step, reason)
    return {"step": step, "passed": final["passed"], "level": final.get("level", "fail")}


def main(argv: Sequence[str] | None = None) -> None:
    """Entry point."""
    parser = argparse.ArgumentParser(description="Run one step of the incident loop.")
    parser.add_argument("step", choices=STEPS)
    parser.add_argument("shift", type=cli_path)
    parser.add_argument("--runs", type=cli_path)
    parser.add_argument("--work-root", type=cli_path)
    parser.add_argument("--spec-dir", type=cli_path)
    parser.add_argument("--profile", type=cli_path)
    parser.add_argument("--code-ref")
    parser.add_argument("--dry-run", action="store_true", help="fake replays and tests")
    args = parser.parse_args(argv)
    given = {
        "runs": args.runs,
        "work_root": args.work_root,
        "spec_dir": args.spec_dir,
        "profile_path": args.profile,
        "ref": args.code_ref,
    }
    options = {name: value for name, value in given.items() if value is not None}
    settings = dry_run.settings(options) if args.dry_run else Settings(**options)
    if args.dry_run and args.step.startswith("attempt"):
        dry_run.ensure_spec(settings, args.shift.stem)
    print(json.dumps(run_step(args.step, args.shift, settings)))


if __name__ == "__main__":
    main()
