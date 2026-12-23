"""The small building blocks of the crew loop: CLI wrapper, code copies, specs, replays."""

import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from crew import checker, codebase, evidence, replay_job, spec
from crew.tirion_cli import (
    CliRun,
    provider_down,
    run_tirion,
    short_error,
    total_cost,
    usage,
)
from robot_code.controller import make_controller
from simulator.config import SimConfig
from simulator.engine import simulate
from simulator.telemetry import write_parquet

REPO = codebase.REPO


def _done(code: int, out: str = "{}") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess([], code, out, "err")


def test_exit_75_is_retried_once_and_no_more(tmp_path: Path) -> None:
    codes = iter([75, 0])
    first = run_tirion(["x"], tmp_path, 5, lambda *a, **k: _done(next(codes), '{"a": 1}'))
    assert (first.exit_code, first.attempts, first.result) == (0, 2, {"a": 1})
    calls = []

    def always_75(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(args)
        return _done(75)

    assert run_tirion(["x"], tmp_path, 5, always_75).exit_code == 75
    assert len(calls) == 2


def test_timeout_and_unreadable_output_are_reported(tmp_path: Path) -> None:
    def hangs(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired("tirion", 1, stderr="slow")

    assert run_tirion(["x"], tmp_path, 5, hangs).exit_code == 143
    assert run_tirion(["x"], tmp_path, 5, lambda *a, **k: _done(0, "not json")).result is None
    assert run_tirion(["x"], tmp_path, 5, lambda *a, **k: _done(0, "[1]")).result is None


# Exactly what tirion wrote on 2026-12-21, when the night's analyst calls started failing.
PLAN_GONE = (
    "tirion: session sess_f02ef9322cfa909b\n"
    "tirion: failed after 18s - no tool calls - session sess_f02ef9322cfa909b\n"
    "error: This Claude plan is unavailable. Check the session's provider and try again.\n"
)


def test_a_spent_plan_counts_as_the_provider_being_down() -> None:
    spent = CliRun(1, None, PLAN_GONE, 18.0, 1)
    assert provider_down(spent)
    assert provider_down(CliRun(75, None, "provider unreachable", 1.0, 2))
    for text in ("error: rate limit reached", "503 service unavailable", "model overloaded"):
        assert provider_down(CliRun(1, None, text, 1.0, 1)), text
    # A failure of the task itself is not the provider's: it must not be excused.
    assert not provider_down(
        CliRun(1, None, "error: cli: --output-schema is not supported", 1.0, 1)
    )
    assert not provider_down(CliRun(0, None, PLAN_GONE, 1.0, 1))
    assert short_error(PLAN_GONE, 40).endswith("provider and try again.")
    assert "\n" not in short_error(PLAN_GONE)


def test_usage_finds_cost_and_tokens_wherever_they_are() -> None:
    found = usage({"run": {"total_cost_usd": 0.5, "tokens": {"in": 3}}, "ok": True})
    assert found["cost_usd"] == 0.5 and found["reported"]["run.tokens.in"] == 3
    assert usage(None)["cost_usd"] is None
    session = usage({"usage": {"session": {"estimated_usd_micros": 555015}}})
    assert session["cost_usd"] == pytest.approx(0.555015)
    real = usage({"usage": {"turn": {"estimated_usd_micros": 258070, "input_tokens": 5}}})
    assert real["cost_usd"] == pytest.approx(0.25807) and real["cost_is_estimate"]
    runs = [{"cost_usd": 0.25}, {"cost_usd": None}, {"cost_usd": 0.5}]
    assert total_cost(runs) == 0.75 and total_cost([{"cost_usd": None}]) is None
    assert isinstance(CliRun(0, None, "", 0.0, 1), CliRun)


@pytest.mark.needs_git
def test_the_deployed_copy_has_no_git_history_and_changes_are_detected(tmp_path: Path) -> None:
    copy = codebase.deployed_copy(tmp_path / "copy")
    assert not (copy / ".git").exists()
    assert (copy / "simulator" / "interface.py").is_file()
    assert not (copy / "simulator" / "scenario.py").exists()
    reference = codebase.deployed_copy(tmp_path / "reference")
    (copy / "robot_code" / "drive.py").write_text("COMMAND_TIMEOUT_S = 2\n")
    (copy / codebase.BRIEF).write_text("brief")
    assert codebase.outside_changes(copy, reference) == []
    (copy / "simulator" / "interface.py").write_text("x = 1\n")
    (copy / "notes.txt").write_text("hello")
    assert codebase.outside_changes(copy, reference) == ["notes.txt", "simulator/interface.py"]
    assert "+COMMAND_TIMEOUT_S = 2" in codebase.diff(reference, copy)
    assert "### robot_code/drive.py" in codebase.source_text(reference)
    (copy / "robot_code" / "extra.py").write_text("y = 1\n")
    assert "+++ b/robot_code/extra.py" in codebase.diff(reference, copy)


def test_a_ref_this_clone_does_not_carry_is_reported_as_missing(tmp_path: Path) -> None:
    """A CI checkout has only the branch it asked for, never the unpublished release."""
    if (REPO / ".git").exists():
        # Not inside the Checker's tree: it is built with ``git archive`` and carries no history,
        # so asking it for HEAD there failed every real run's ``existing_tests_pass`` check.
        assert codebase.ref_exists("HEAD")
    assert not codebase.ref_exists("no-such-release")
    bare = tmp_path / "elsewhere"
    bare.mkdir()
    assert not codebase.ref_exists("HEAD", bare)  # not a repository at all


@pytest.mark.needs_git
def test_the_full_tree_has_the_deployed_code_and_the_current_crew_tools_but_no_history(
    tmp_path: Path,
) -> None:
    tree = codebase.full_tree(tmp_path / "tree")
    assert (tree / "crew" / "checker.py").is_file() and not (tree / ".git").exists()
    # The tools and the tests come from the working tree, so they always match each other.
    for folder in ("crew", "tests"):
        for path in sorted((REPO / folder).rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            mine = tree / path.relative_to(REPO)
            assert mine.is_file() and mine.read_bytes() == path.read_bytes(), mine
    # Only robot_code comes from the release on the fleet.
    deployed = codebase.deployed_copy(tmp_path / "deployed")
    assert (tree / "robot_code" / "drive.py").read_bytes() == (
        deployed / "robot_code" / "drive.py"
    ).read_bytes()
    assert (tree / "simulator" / "scenario.py").is_file()  # the replay needs the whole simulator


RAW = {
    "seed": 5,
    "zone": 1,
    "ticks": 120,
    "robot_count": 100,
    "scenario": {
        "busy": [[100, 500]],
        "closures": [{"start": 10, "end": 90, "zone": 1, "cells": [[4, 6], [5, 6]]}],
        "narrow_docks": [[1, 5]],
        "boot_groups": [[22, 23]],
        "weak_link": [22, 25],
        "heavy": [21],
    },
    "wear": [[25, "motor"], [3, "battery"]],
}


@pytest.fixture
def spec_path(tmp_path: Path) -> Path:
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(RAW))
    return path


def test_specs_rebuild_the_failed_shift_and_shifted_short_scenarios(spec_path: Path) -> None:
    loaded = spec.load_spec(spec_path)
    shift = spec.shift_config(loaded)
    assert shift.scenario.weak_link == frozenset({22, 25}) and shift.robot_count == 100
    assert shift.wear[0][0] == 25
    short = spec.unseen_config(loaded, 10_001, 60, with_conditions=True)
    assert short.robot_count == 20 and short.wear == ((5, shift.wear[0][1]),)
    assert short.scenario.weak_link == frozenset({2, 5}) and short.scenario.heavy == {1}
    assert short.scenario.busy == ((0, 60),) and short.scenario.boot_groups == ((2, 3),)
    assert short.scenario.narrow_docks == frozenset({(0, 5)})
    assert short.scenario.closures[0].zone == 0
    plain = spec.unseen_config(loaded, 10_002, 60, with_conditions=False)
    assert plain.scenario == spec.Scenario() and plain.wear == ()


def test_replays_are_exact_and_independent_of_the_worker_count(spec_path: Path) -> None:
    loaded = spec.load_spec(spec_path)
    one = replay_job.run_unseen(loaded, 4, 60, workers=1)
    two = replay_job.run_unseen(loaded, 4, 60, workers=2)
    assert one == two and [row["seed"] for row in one] == [10_000 + i for i in range(4)]
    assert [row["conditions"] for row in one] == [False, True, False, True]
    first = replay_job.run_shift(loaded)
    assert first == replay_job.run_shift(loaded) and "20" in first["minutes"]


def test_the_checker_runs_replays_as_a_subprocess_in_a_code_tree(
    spec_path: Path, tmp_path: Path
) -> None:
    out = tmp_path / "shift.json"
    data = checker.run_job(REPO, "shift", spec_path, out)
    assert data == replay_job.run_shift(spec.load_spec(spec_path))
    replay_job.main(["unseen", str(spec_path), str(out), "--count", "2", "--ticks", "30",
                     "--workers", "1"])  # fmt: skip
    assert len(json.loads(out.read_text())) == 2


def test_checker_version_1_settings_are_frozen_and_cannot_be_refrozen(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    record = json.loads(checker.FROZEN_PATH.read_text(encoding="utf-8"))
    assert record["checker_version"] == 1 and record["frozen_at_utc"].endswith("+00:00")
    assert record["settings"] == checker.settings()
    assert record["settings_sha256"] == checker.settings_hash()
    assert checker.verify_frozen() == record
    wanted = {"min_mean_removed": 0.7, "min_seed_removed": 0.5, "partial_remaining": 0.15}
    assert {k: v for k, v in record["settings"].items() if k in wanted} == wanted
    assert record["settings"]["extra_shift_seeds"] == [4001, 4002, 4003, 4004]

    path = tmp_path / "frozen.json"
    made = checker.freeze(path, datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC))
    assert made["frozen_at_utc"] == "2026-01-02T03:04:05+00:00"
    with pytest.raises(FileExistsError, match="already exists"):
        checker.freeze(path)
    path.write_text(json.dumps({**made, "settings_sha256": "0" * 64}))
    with pytest.raises(RuntimeError, match="settings changed"):
        checker.verify_frozen(path)
    with pytest.raises(RuntimeError, match="no frozen checker settings"):
        checker.verify_frozen(tmp_path / "none.json")
    checker.main(["freeze", str(tmp_path / "again.json")])
    checker.main(["verify", str(checker.FROZEN_PATH)])
    assert "checker version 1, frozen" in capsys.readouterr().out


def test_test_results_are_parsed(tmp_path: Path) -> None:
    (tmp_path / "test_a.py").write_text("def test_ok():\n    assert True\n")
    good = checker.run_tests(tmp_path)
    assert (good["exit_code"], good["passed"], good["failed"]) == (0, 1, 0)
    (tmp_path / "test_s.py").write_text(
        "import pytest\n\n@pytest.mark.skip\ndef test_s():\n    pass\n"
    )
    assert checker.run_tests(tmp_path)["skipped"] == 1
    (tmp_path / "test_s.py").unlink()
    (tmp_path / "test_b.py").write_text("def test_bad():\n    assert False\n")
    bad = checker.run_tests(tmp_path)
    assert bad["exit_code"] != 0 and bad["failed"] == 1


def test_error_episodes_are_counted_with_the_rows_that_lead_into_them() -> None:
    states = ["to_pick"] * 10 + ["fault"] * 4 + ["to_pick"] * 6 + ["fault"] * 2
    codes = ["NONE"] * 10 + ["E_BUMP"] * 4 + ["NONE"] * 6 + ["E_BUMP"] * 2
    frame = pd.DataFrame(
        {
            "time": range(22),
            "robot_id": 3,
            "task_state": states,
            "error_code": codes,
            "x": range(22),
            "y": 5,
            "heading": 1,
            "speed": 1.0,
        }
    )
    found = evidence._error_episodes(frame, 1)
    assert found["error_episodes"] == {
        "E_BUMP": {"episodes": 2, "median_seconds": 3, "max_seconds": 4}
    }
    first, second = found["lead_in_to_first_errors"]
    assert first["starts_at_s"] == 10 and len(first["rows_before"]) == evidence.LEAD_IN_ROWS
    assert first["rows_before"][-1] == "t=9 to_pick at (9,5) heading=1 speed=1 error=NONE"
    assert "fault" in first["first_row_with_error"]
    assert second["row_after_error_ends"] == []
    assert evidence._error_episodes(frame.assign(error_code="NONE"), 1)["error_episodes"] == {}
    before = found["what_precedes_each_error"]["E_BUMP"]
    assert before["state_in_the_row_before"] == {"to_pick": 2}
    drives = before["straight_drive_ending_at_the_row_before"]
    assert (drives["drives"], drives["max_s"], drives["median_s"]) == (2, 19, 14.0)


def test_straight_drives_restart_at_a_turn_a_stop_or_a_gap() -> None:
    frame = pd.DataFrame(
        {
            "time": [0, 1, 2, 3, 4, 5, 7, 8],
            "x": [0, 1, 2, 2, 2, 2, 3, 4],
            "y": [0, 0, 0, 1, 1, 1, 1, 1],
            "heading": [1, 1, 1, 2, 2, 2, 1, 1],
        }
    )
    lengths = evidence._run_lengths(frame)
    assert lengths.tolist() == [0, 1, 2, 1, 0, 0, 0, 1]
    assert evidence._straight_stops(lengths).tolist() == [2, 1, 1]
    assert evidence._spread(evidence._straight_stops(lengths))["max_s"] == 2
    assert evidence._spread(np.array([], dtype=int)) == {}


def test_the_evidence_digest_holds_facts_for_flagged_and_other_robots(tmp_path: Path) -> None:
    shift = tmp_path / "shift.parquet"
    write_parquet(simulate(SimConfig(1, 400, robot_count=20), make_controller), shift, 5)
    facts = evidence.digest(shift, [1, 2])
    assert facts["seconds_between_rows"] == 5 and facts["shift_seconds"] >= 400
    assert [r["robot_id"] for r in facts["flagged_robots"]] == [1, 2]
    assert facts["unflagged_robots_with_errors"]["of"] == 18
    assert facts["median_unflagged_robot_state_seconds"]
    assert all(len(r["longest_non_idle_stretches"]) <= 3 for r in facts["flagged_robots"])
