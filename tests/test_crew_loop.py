"""Analyst, Fixer, Checker and the resumable loop, driven by a fake tirion and fake replays."""

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from crew_fakes import CODE_BUG, INCIDENT, fake_tirion, shorten_timeout, touch_simulator

from crew import analyst, checker, codebase, fixer, run_one, watcher
from crew.features import METRICS
from crew.profile import Profile
from robot_code.controller import make_controller
from simulator.config import SimConfig
from simulator.engine import simulate
from simulator.telemetry import write_parquet

LOST = list(METRICS).index("minutes_lost")
PASSING_TESTS = {"ran": True, "exit_code": 0, "summary": "1 passed", "passed": 1, "failed": 0}


@pytest.fixture(scope="module")
def deployed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return codebase.deployed_copy(tmp_path_factory.mktemp("code") / "deployed")


@pytest.fixture(scope="module")
def shift(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("shift") / "incident_99.parquet"
    write_parquet(simulate(SimConfig(1, 300, robot_count=20), make_controller), path, 5)
    return path


def _profile() -> Profile:
    own = np.zeros((len(METRICS), 20, 3))
    scale = np.ones((len(METRICS), 3))
    return Profile(3600, own, scale, scale, scale, scale)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"cause": "gremlins"}, "cause must be"),
        ({"confidence": 2}, "confidence"),
        ({"evidence": {}}, "list of numbers"),
        ({"evidence": {"numbers": [], "file": "x.py", "function": "f"}}, "under robot_code"),
        (
            {"evidence": {"numbers": [], "file": "robot_code/no.py", "function": "f"}},
            "does not exist",
        ),
        ({"evidence": {"numbers": [], "file": "robot_code/drive.py", "function": ""}}, "function"),
    ],
)
def test_the_analysis_is_checked_before_it_is_used(
    deployed: Path, change: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        analyst.validate({**CODE_BUG, **change}, deployed)
    with pytest.raises(ValueError, match="JSON object"):
        analyst.validate([], deployed)
    assert analyst.validate(CODE_BUG, deployed) is CODE_BUG
    other = {"cause": "worn_part", "confidence": 0.5, "evidence": {"numbers": []}}
    assert analyst.validate(other, deployed) is other


def test_the_analyst_makes_one_toolless_request_from_an_empty_folder(
    deployed: Path, shift: Path, tmp_path: Path
) -> None:
    runner = fake_tirion(CODE_BUG)
    analysis, run = analyst.analyse(INCIDENT, shift, deployed, tmp_path, runner)
    command = runner.calls[0]  # type: ignore[attr-defined]
    for flag in ("--deny-tool", "--max-model-requests", "--ephemeral", "--output-last-message"):
        assert flag in command
    assert command[command.index("--max-model-requests") + 1] == "1"
    assert analysis["meta"]["usage"]["cost_usd"] == 0.01 and run.attempts == 1
    prompt = (tmp_path / "analyst_prompt.txt").read_text()
    assert "### robot_code/drive.py" in prompt and "answer_key" not in prompt
    assert "## Telemetry digest" in prompt and "tests/" not in prompt
    assert "## Telemetry dictionary" in prompt and "class Command" in prompt
    assert "rival explanations" in prompt and '"alternatives"' in prompt
    assert json.loads((tmp_path / "analyst_result.json").read_text())["usage"]


def test_a_failed_or_empty_analyst_run_is_an_error(
    deployed: Path, shift: Path, tmp_path: Path
) -> None:
    with pytest.raises(RuntimeError, match="exit code 3"):
        analyst.analyse(INCIDENT, shift, deployed, tmp_path, lambda cmd, **kw: _exit(cmd, 3))
    with pytest.raises(ValueError, match="no JSON object"):
        analyst.analyse(INCIDENT, shift, deployed, tmp_path, fake_tirion(None))
    fenced = "```json\n" + json.dumps(CODE_BUG) + "\n```"
    assert analyst.parse_reply(fenced) == CODE_BUG


def _exit(cmd: list[str], code: int) -> Any:
    import subprocess  # noqa: PLC0415

    return subprocess.CompletedProcess(cmd, code, "", "boom")


def test_the_brief_holds_facts_and_the_failing_numbers_of_a_previous_attempt() -> None:
    first = fixer.write_brief(INCIDENT, CODE_BUG, None)
    assert "robot 1: 10.0 min lost" in first and "robot_code/drive.py" in first
    assert "Edit only files under `robot_code/`" in first and "previous attempt" not in first
    again = fixer.write_brief(INCIDENT, CODE_BUG, {"excess_removed": 0.1})
    assert "did not pass" in again and "excess_removed" in again


def test_the_fixer_runs_in_a_history_free_copy_and_every_change_is_recorded(
    deployed: Path, tmp_path: Path
) -> None:
    runner = fake_tirion(edit=shorten_timeout)
    work, out = tmp_path / "work", tmp_path / "out"
    attempt = fixer.run_fix(
        1, INCIDENT, CODE_BUG, deployed=deployed, work=work, out_dir=out, runner=runner
    )
    command = runner.calls[0]  # type: ignore[attr-defined]
    expected = {
        "--prompt": "@incident.md",
        "--access": "workspace",
        "--timeout": "900",
        "--prompt-permission-mode": "fail-on-ask",
        "--format": "result-json",
    }
    for flag, value in expected.items():
        assert command[command.index(flag) + 1] == value
    assert attempt.usable and not (attempt.folder / ".git").exists()
    assert "-COMMAND_TIMEOUT_S = 10" in attempt.patch
    meta = json.loads((out / "fix_1_meta.json").read_text())
    assert meta["files_changed"] == ["robot_code/drive.py"] and meta["usage"]["cost_usd"] == 0.01
    assert (out / "fix_1.json").is_file() and (out / "fix_1.patch").is_file()


@pytest.mark.parametrize(
    ("edit", "code", "usable"),
    [(touch_simulator, 0, False), (None, 0, False), (shorten_timeout, 1, False)],
)
def test_an_attempt_that_changes_nothing_or_too_much_or_fails_is_not_usable(
    deployed: Path, tmp_path: Path, edit: Any, code: int, usable: bool
) -> None:
    runner = fake_tirion(edit=edit, fixer_code=code)
    attempt = fixer.run_fix(
        1, INCIDENT, CODE_BUG, deployed=deployed, work=tmp_path / "w", out_dir=tmp_path / "o",
        runner=runner,
    )  # fmt: skip
    assert attempt.usable is usable
    assert bool(attempt.outside_changes) is (edit is touch_simulator)


def _numbers(minutes: float, tasks: int = 100, digest: str = "d") -> dict[str, Any]:
    return {"minutes": {"1": minutes, "2": 1.0}, "tasks_done": tasks, "digest": digest}


def test_the_shift_check_needs_80_percent_of_the_excess_gone() -> None:
    profile = _profile()
    profile.own[LOST, 1, -1] = 2.0
    incident = {"robot_ids": [1, 99], "robots": [{"robot_id": 1, "minutes_lost": 12.0}]}
    good = checker.shift_numbers(_numbers(12.0), _numbers(3.9, digest="e"), incident, profile)
    assert good["excess_minutes_before"] == 10.0 and good["excess_removed"] == 0.81
    assert good["passed"] and good["replay_valid"] and not good["identical_to_before"]
    bad = checker.shift_numbers(_numbers(12.0), _numbers(4.5), incident, profile)
    assert not bad["passed"] and bad["excess_kept"] == 0.25
    drifted = checker.shift_numbers(_numbers(11.0), _numbers(2.0), incident, profile)
    assert not drifted["replay_valid"]
    none = checker.shift_numbers(_numbers(1.0), _numbers(1.0), incident, profile)
    assert none["excess_kept"] is None and not none["passed"]


def _row(seed: int, conditions: bool, minutes: float, tasks: int = 10) -> dict[str, Any]:
    return {"seed": seed, "conditions": conditions, "minutes": minutes, "tasks_done": tasks,
            "tasks_released": 10}  # fmt: skip


def test_unseen_scenarios_must_not_get_worse() -> None:
    before = [_row(10_000 + i, i % 2 == 1, 10.0) for i in range(4)]
    better = [_row(10_000 + i, i % 2 == 1, 5.0 if i % 2 else 10.0) for i in range(4)]
    result = checker.unseen_numbers(before, better)
    assert result["passed"] and result["scenarios_with_fewer_minutes"] == 2
    assert result["by_kind"]["with_conditions"]["after"]["minutes"] == 10.0
    worse = checker.unseen_numbers(before, [_row(r["seed"], r["conditions"], 10.2) for r in before])
    assert not worse["minutes_ok"] and worse["tasks_ok"] and not worse["passed"]
    fewer = checker.unseen_numbers(
        before, [_row(r["seed"], r["conditions"], 10.0, 9) for r in before]
    )
    assert not fewer["tasks_ok"]
    with pytest.raises(ValueError, match="different seeds"):
        checker.unseen_numbers(before, [_row(1, False, 1.0)] * 4)


def _replays(after_minutes: dict[str, float]) -> Any:
    """Fake replays: the deployed tree loses 10 min; each fix tree as listed by tree name."""

    def job(tree: Path, kind: str, spec: Path, out: Path, extra: Any = ()) -> Any:
        broken = tree.name == "tree_deployed"
        if kind == "shift":
            minutes = 10.0 if broken else after_minutes[tree.name]
            return {
                "minutes": {"1": minutes},
                "tasks_done": 5,
                "tasks_released": 5,
                "digest": tree.name,
            }
        return [_row(10_000 + i, i % 2 == 1, 10.0 if broken else 9.0) for i in range(4)]

    return job


def test_the_checker_runs_every_check_and_reports_every_number(
    deployed: Path, tmp_path: Path
) -> None:
    attempt = tmp_path / "attempt_1"
    codebase.deployed_copy(attempt)
    shorten_timeout(attempt)
    incident = {"robot_ids": [1], "robots": [{"robot_id": 1, "minutes_lost": 10.0}]}
    common: dict[str, Any] = {
        "deployed": deployed, "incident": incident, "spec_path": tmp_path / "s.json",
        "profile": _profile(), "work": tmp_path / "work", "scenarios": 4,
    }  # fmt: skip
    ran = []

    def tests(tree: Path) -> dict[str, Any]:
        ran.append(tree.name)
        return PASSING_TESTS

    verdict = checker.check(1, attempt, job=_replays({"tree_fix_1": 1.0}), tests=tests, **common)
    assert verdict["passed"] and all(verdict["checks"].values()) and ran == ["tree_fix_1"]
    assert (
        verdict["failed_shift"]["excess_removed"] == 0.9
        and verdict["unseen_scenarios"]["scenarios"] == 4
    )
    slow = checker.check(1, attempt, job=_replays({"tree_fix_1": 8.0}), tests=tests, **common)
    assert not slow["passed"] and slow["tests"]["ran"] is False and ran == ["tree_fix_1"]
    (attempt / "README.md").write_text("changed")
    outside = checker.check(1, attempt, job=_replays({"tree_fix_1": 1.0}), tests=tests, **common)
    assert outside["outside_changes"] == ["README.md"] and not outside["passed"]
    (attempt / "README.md").unlink()
    failing = checker.check(
        1, attempt, job=_replays({"tree_fix_1": 1.0}),
        tests=lambda tree: {"ran": True, "exit_code": 1, "summary": "1 failed"}, **common,
    )  # fmt: skip
    assert (
        not failing["checks"]["existing_tests_pass"]
        and failing["checks"]["unseen_scenarios_no_worse"]
    )


class Env:
    """A tmp project area for the loop, with a fake watcher, fake replays and a spec."""

    def __init__(self, tmp_path: Path, shift: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.shift = tmp_path / "incident_99.parquet"
        self.shift.write_bytes(shift.read_bytes())
        profile = tmp_path / "profile.json"
        _profile().save(profile)
        (tmp_path / "specs").mkdir()
        (tmp_path / "specs" / "incident_99.json").write_text("{}")
        self.flagged = True
        self.fix_trees: dict[str, float] = {"tree_fix_1": 1.0, "tree_fix_2": 1.0}
        self.tests_ran = 0
        monkeypatch.setattr(watcher, "watch", self._watch)
        self.settings = run_one.Settings(
            tmp_path / "work", tmp_path / "specs", profile, "v2", tmp_path / "runs",
            None, self._job, self._tests, 4,
        )  # fmt: skip

    def _watch(self, shift: Path, profile: Profile, out: Path) -> dict[str, Any]:
        report = {**copy.deepcopy(INCIDENT), "flagged": self.flagged}
        out.mkdir(parents=True, exist_ok=True)
        (out / "incident.json").write_text(json.dumps(report))
        return report

    def _job(self, tree: Path, kind: str, spec: Path, out: Path, extra: Any = ()) -> Any:
        return _replays(self.fix_trees)(tree, kind, spec, out, extra)

    def _tests(self, tree: Path) -> dict[str, Any]:
        self.tests_ran += 1
        return PASSING_TESTS

    def run(self, runner: Any) -> dict[str, Any]:
        settings = run_one.Settings(**{**self.settings.__dict__, "tirion_runner": runner})
        return run_one.run(self.shift, settings)


@pytest.fixture
def env(tmp_path: Path, shift: Path, monkeypatch: pytest.MonkeyPatch) -> Env:
    return Env(tmp_path, shift, monkeypatch)


def test_a_good_fix_is_accepted_and_a_rerun_repeats_nothing(env: Env) -> None:
    runner = fake_tirion(CODE_BUG, shorten_timeout)
    summary = env.run(runner)
    assert summary["outcome"] == "fix accepted" and summary["cause"] == "code_bug"
    assert [s["step"] for s in summary["steps"]] == [
        "watcher",
        "analyst",
        "fixer_1",
        "checker_1",
    ]
    assert summary["model_cost_usd"] == pytest.approx(0.02)
    out = env.settings.runs / "incident_99"
    for name in ("incident.json", "analysis.json", "fix_1.json", "verdict_1.json", "verdict.json",
                 "summary.json", "state.json"):  # fmt: skip
        assert (out / name).is_file(), name
    calls = len(runner.calls)
    again = env.run(runner)
    assert len(runner.calls) == calls and env.tests_ran == 1
    assert all(step["skipped"] for step in again["steps"])


def test_a_second_attempt_sees_the_numbers_of_the_first(env: Env) -> None:
    env.fix_trees["tree_fix_1"] = 11.0
    summary = env.run(fake_tirion(CODE_BUG, shorten_timeout))
    assert summary["outcome"] == "fix accepted" and env.tests_ran == 1
    brief = (env.settings.work_root / "incident_99" / "attempt_2" / "incident.md").read_text()
    assert "did not pass" in brief and "excess_removed" in brief
    assert [s["step"] for s in summary["steps"]][-2:] == ["fixer_2", "checker_2"]


def test_two_failed_attempts_end_without_a_fix(env: Env) -> None:
    env.fix_trees.update({"tree_fix_1": 11.0, "tree_fix_2": 11.0})
    summary = env.run(fake_tirion(CODE_BUG, shorten_timeout))
    assert (
        summary["outcome"] == "no fix accepted"
        and summary["verdict"]["existing_tests_pass"] is False
    )


@pytest.mark.parametrize(
    ("edit", "code", "reason"),
    [
        (touch_simulator, 0, "outside robot_code"),
        (None, 0, "changed nothing"),
        (shorten_timeout, 2, "exited with 2"),
    ],
)
def test_unusable_attempts_are_recorded_and_never_checked(
    env: Env, edit: Any, code: int, reason: str
) -> None:
    summary = env.run(fake_tirion(CODE_BUG, edit, fixer_code=code, cost=None))
    assert summary["outcome"] == "no fix accepted" and reason in summary["verdict"]
    assert summary["model_cost_usd"] is None and env.tests_ran == 0
    assert [s["step"] for s in summary["steps"]].count("fixer_2") == 1


def test_nothing_is_fixed_for_worn_parts_or_unflagged_shifts(env: Env) -> None:
    worn = {**CODE_BUG, "cause": "worn_part", "evidence": {**CODE_BUG["evidence"], "file": None}}
    summary = env.run(fake_tirion(worn))
    assert summary["outcome"] == "no fix attempted (worn_part)"
    env.flagged = False
    env.settings = run_one.Settings(**{**env.settings.__dict__, "runs": env.settings.runs / "b"})
    assert env.run(fake_tirion(worn))["outcome"] == "not_flagged"


def test_the_command_line_prints_timing_and_cost(
    env: Env, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    summary = {
        "incident": "incident_99", "outcome": "fix accepted", "total_seconds": 12.5,
        "model_cost_usd": 0.0234,
        "steps": [{"step": "analyst", "seconds": 3.0, "skipped": False, "cost_usd": 0.01},
                  {"step": "watcher", "seconds": 0.0, "skipped": True, "cost_usd": None}],
    }  # fmt: skip
    monkeypatch.setattr(run_one, "run", lambda path, settings: summary)
    run_one.main([str(env.shift)])
    shown = capsys.readouterr().out
    assert "analyst" in shown and "$0.0100" in shown and "skipped (already done)" in shown
    assert "total 12.5 s; model cost $0.0234" in shown
    summary["model_cost_usd"] = None
    run_one.main([str(env.shift)])
    assert "not reported by tirion" in capsys.readouterr().out
