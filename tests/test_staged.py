"""The step-by-step commands the Omega workflow runs, with a fake tirion and fake replays."""

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest
from crew_fakes import CODE_BUG, fake_tirion, shorten_timeout
from test_crew_loop import Env
from test_crew_tools import PLAN_GONE

from crew import run_one, staged
from crew.analyst import analyse
from crew.codebase import deployed_copy
from crew.tirion_cli import ProviderDownError
from robot_code.controller import make_controller
from simulator.config import SimConfig
from simulator.engine import simulate
from simulator.telemetry import write_parquet

pytestmark = pytest.mark.needs_git
FAKE_TIRION = Path(__file__).resolve().parents[1] / "crew" / "fake_tirion.py"


@pytest.fixture(scope="module")
def shift(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("shift") / "incident_99.parquet"
    write_parquet(simulate(SimConfig(1, 300, robot_count=20), make_controller), path, 5)
    return path


@pytest.fixture
def env(tmp_path: Path, shift: Path, monkeypatch: pytest.MonkeyPatch) -> Env:
    monkeypatch.delenv(staged.STOP_FLAG_ENV, raising=False)
    return Env(tmp_path, shift, monkeypatch)


def _all_steps(env: Env, runner: Any) -> dict[str, dict[str, Any]]:
    settings = run_one.Settings(**{**env.settings.__dict__, "tirion_runner": runner})
    return {step: staged.run_step(step, env.shift, settings) for step in staged.STEPS}


def _down(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(cmd, 75, "", "provider unreachable")


def _plan_gone(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
    """What tirion did on 2026-12-21: exit 1, saying the plan is gone."""
    return subprocess.CompletedProcess(cmd, 1, "", PLAN_GONE)


def test_each_step_runs_once_and_a_second_attempt_is_skipped_after_a_pass(env: Env) -> None:
    runner = fake_tirion(CODE_BUG, shorten_timeout)
    done = _all_steps(env, runner)
    assert done["watch"]["flagged"] and done["analyse"]["cause"] == "code_bug"
    assert done["attempt_1"] == {"step": "attempt_1", "passed": True, "level": "pass"}
    assert done["attempt_2"]["skipped"] == "attempt 1 passed"
    assert done["finish"]["outcome"] == "fix accepted"
    summary = json.loads((env.settings.runs / "incident_99" / "summary.json").read_text())
    assert summary["model_cost_usd"] == pytest.approx(0.02) and summary["cause"] == "code_bug"
    calls = len(runner.calls)
    _all_steps(env, runner)
    assert len(runner.calls) == calls  # nothing that finished ran again


def test_the_summary_carries_each_attempts_subagent_events(env: Env) -> None:
    """Every step of a night is its own process, so the summary is rebuilt from their own files.

    These tests inject their own launcher, so Omega starts nothing and the attempt records an empty
    list; the events it would hold are written in here, to show they reach the summary the night
    log reads.
    """
    settings = run_one.Settings(
        **{**env.settings.__dict__, "tirion_runner": fake_tirion(CODE_BUG, shorten_timeout)}
    )
    for step in staged.STEPS[:-1]:
        staged.run_step(step, env.shift, settings)
    out = env.settings.runs / "incident_99"
    meta_path = out / "fix_1_meta.json"
    meta = json.loads(meta_path.read_text())
    assert meta["omega_events"] == []
    traced = [
        {"kind": "subagent.started", "status": None, "exitCode": None},
        {"kind": "subagent.finished", "status": "succeeded", "exitCode": 0},
    ]
    meta_path.write_text(json.dumps({**meta, "omega_events": traced}))
    staged.run_step("finish", env.shift, settings)
    steps = json.loads((out / "summary.json").read_text())["steps"]
    assert next(s for s in steps if s["step"] == "fixer_1")["omega_events"] == traced
    assert all("omega_events" not in s for s in steps if not s["step"].startswith("fixer_"))


def test_a_failed_first_attempt_leads_to_a_second_that_builds_on_it(env: Env) -> None:
    env.fix_trees["tree_fix_1"] = 11.0
    done = _all_steps(env, fake_tirion(CODE_BUG, shorten_timeout))
    assert done["attempt_1"]["passed"] is False and done["attempt_2"]["passed"] is True
    brief = (env.settings.work_root / "incident_99" / "attempt_2" / "incident.md").read_text()
    assert "already applied" in brief and done["finish"]["outcome"] == "fix accepted"


def test_a_spent_plan_is_recorded_as_provider_down_and_never_crashes_the_step(
    env: Env, tmp_path: Path
) -> None:
    """The 2026-12-21 failure: tirion exited 1, and every workflow from incident_03 on crashed."""
    with pytest.raises(ProviderDownError, match="plan is unavailable"):
        analyse(
            {"robot_ids": [1], "robots": []},
            env.shift,
            deployed_copy(tmp_path / "deployed"),
            tmp_path / "out",
            _plan_gone,
        )
    done = _all_steps(env, _plan_gone)
    assert done["analyse"]["not_attempted"] == "provider down"
    assert "This Claude plan is unavailable" in done["analyse"]["detail"]
    assert done["attempt_1"]["skipped"] == "not attempted"
    assert done["attempt_2"]["skipped"] == "not attempted"
    assert done["finish"]["outcome"] == "not attempted: provider down"
    summary = json.loads((env.settings.runs / "incident_99" / "summary.json").read_text())
    assert "plan is unavailable" in summary["reason_detail"]
    assert summary["model_cost_usd"] is None


def test_clearing_a_provider_down_step_lets_a_retry_redo_it(tmp_path: Path) -> None:
    state = {
        "watcher": {"key": "w", "seconds": 1.0},
        "analyst": {"key": "a", "seconds": 2.0},
        "fixer_1": {"key": "f", "seconds": 3.0},
        "checker_1": {"key": "c", "seconds": 4.0},
    }
    (tmp_path / "state.json").write_text(json.dumps(state))
    (tmp_path / "analysis.json").write_text(json.dumps({"cause": "code_bug"}))
    for name in ("fix_1.json", "fix_1.patch", "verdict_1.json", staged.NOT_ATTEMPTED):
        (tmp_path / name).write_text("{}")
    (tmp_path / "fix_1_meta.json").write_text(json.dumps({"exit_code": 1, "provider_down": True}))

    assert sorted(staged.clear_provider_down(tmp_path)) == ["checker_1", "fixer_1"]
    left = json.loads((tmp_path / "state.json").read_text())
    assert sorted(left) == ["analyst", "watcher"]  # the work that really happened is kept
    for gone in ("fix_1.json", "fix_1.patch", "fix_1_meta.json", "verdict_1.json"):
        assert not (tmp_path / gone).exists(), gone
    assert not (tmp_path / staged.NOT_ATTEMPTED).exists()
    assert (tmp_path / "analysis.json").exists()


def test_clearing_leaves_a_fix_that_the_provider_did_not_refuse(tmp_path: Path) -> None:
    (tmp_path / "state.json").write_text(json.dumps({"fixer_1": {"key": "f", "seconds": 3.0}}))
    (tmp_path / "fix_1_meta.json").write_text(json.dumps({"exit_code": 0, "provider_down": False}))
    assert staged.clear_provider_down(tmp_path) == []
    assert (tmp_path / "fix_1_meta.json").exists()
    assert json.loads((tmp_path / "state.json").read_text()) == {
        "fixer_1": {"key": "f", "seconds": 3.0}
    }


def test_clearing_forgets_an_analyst_step_that_saved_no_analysis(tmp_path: Path) -> None:
    (tmp_path / "state.json").write_text(json.dumps({"analyst": {"key": "a", "seconds": 2.0}}))
    assert staged.clear_provider_down(tmp_path) == ["analyst"]
    assert json.loads((tmp_path / "state.json").read_text()) == {}
    assert staged.clear_provider_down(tmp_path) == []  # nothing left to clear, and no error


def test_an_unreachable_provider_means_not_attempted_and_the_loop_moves_on(env: Env) -> None:
    runner_calls: list[list[str]] = []

    def down(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        runner_calls.append(cmd)
        return _down(cmd)

    done = _all_steps(env, down)
    assert done["analyse"]["not_attempted"] == "provider down"
    assert done["attempt_1"]["skipped"] == "not attempted" and len(runner_calls) == 2
    assert done["finish"]["outcome"] == "not attempted: provider down"


def test_a_fixer_that_cannot_reach_the_provider_is_not_attempted(env: Env) -> None:
    done = _all_steps(env, fake_tirion(CODE_BUG, shorten_timeout, fixer_code=75))
    assert done["attempt_1"]["not_attempted"] == "provider down"
    assert done["attempt_2"]["skipped"] == "not attempted"
    assert done["finish"]["outcome"] == "not attempted: provider down"


def test_the_stop_flag_blocks_new_model_work_but_not_finished_work(
    env: Env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    flag = tmp_path / "STOP"
    flag.write_text("")
    monkeypatch.setenv(staged.STOP_FLAG_ENV, str(flag))
    done = _all_steps(env, fake_tirion(CODE_BUG, shorten_timeout))
    assert done["analyse"]["not_attempted"] == "budget"
    assert done["finish"]["outcome"] == "not attempted: budget"


def test_nothing_is_fixed_when_the_cause_is_not_a_code_bug(env: Env) -> None:
    worn = {**CODE_BUG, "cause": "worn_part", "evidence": {**CODE_BUG["evidence"], "file": None}}
    done = _all_steps(env, fake_tirion(worn))
    assert done["attempt_1"]["skipped"] == "cause is worn_part"
    assert done["finish"]["outcome"] == "no fix attempted (worn_part)"
    env.flagged = False
    env.settings = run_one.Settings(**{**env.settings.__dict__, "runs": env.settings.runs / "b"})
    quiet = _all_steps(env, fake_tirion(worn))
    assert (
        quiet["analyse"]["skipped"] == "not flagged" and quiet["finish"]["outcome"] == "not_flagged"
    )


def test_the_command_line_runs_a_whole_dry_run(
    env: Env, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("TIRION_BIN", str(FAKE_TIRION))
    cfg = env.settings
    options = [
        "--runs", str(cfg.runs), "--work-root", str(cfg.work_root), "--spec-dir", str(cfg.spec_dir),
        "--profile", str(cfg.profile_path), "--code-ref", "v2", "--dry-run",
    ]  # fmt: skip
    (cfg.spec_dir / "incident_99.json").unlink()  # the dry run makes up its own spec
    for step in staged.STEPS:
        staged.main([step, str(env.shift), *options])
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert lines[0]["flagged"] and lines[1]["cause"] == "code_bug"
    assert lines[2]["passed"] and lines[3]["skipped"] == "attempt 1 passed"
    assert lines[4]["outcome"] == "fix accepted"
    verdict = json.loads((cfg.runs / "incident_99" / "verdict.json").read_text())
    assert verdict["level"] == "pass" and verdict["failed_shift"]["excess_removed_mean"] > 0.8
