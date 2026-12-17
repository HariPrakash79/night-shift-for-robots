"""The Watcher, learned from short healthy runs of one zone."""

import json
from pathlib import Path

import numpy as np
import pytest

from crew import profile as profiles
from crew import watcher
from crew.features import METRICS, features, load
from robot_code.controller import make_controller
from simulator.config import SimConfig, WearKind
from simulator.engine import simulate
from simulator.telemetry import write_parquet

TICKS = 2 * 3600
ROBOT = 4


def _shift(path: Path, seed: int, wear: tuple = ()) -> Path:
    write_parquet(simulate(SimConfig(seed, TICKS, wear, 20), make_controller), path)
    return path


@pytest.fixture(scope="module")
def healthy(tmp_path_factory) -> Path:
    folder = tmp_path_factory.mktemp("healthy")
    for day in range(4):
        _shift(folder / f"day_{day}.parquet", 500 + day)
    return folder


@pytest.fixture(scope="module")
def profile_path(healthy: Path, tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("profile") / "profile.json"
    profiles.main([str(healthy), "--out", str(path), "--workers", "2"])
    return path


def test_features_cover_every_robot_hour_and_the_shift(healthy: Path) -> None:
    values = features(load(healthy / "day_0.parquet"))
    assert values.shape == (len(METRICS), 20, 3)
    tasks = values[list(METRICS).index("tasks_per_hour")]
    np.testing.assert_allclose(tasks[:, :2].sum(axis=1), tasks[:, 2] * 2)


def test_a_worn_motor_is_reported_with_facts_only(
    profile_path: Path, tmp_path: Path, capsys
) -> None:
    shift = _shift(tmp_path / "shift.parquet", 900, ((ROBOT, WearKind.MOTOR),))
    out = tmp_path / "out"
    watcher.main([str(shift), "--out", str(out), "--profile", str(profile_path)])
    assert "flagged=True" in capsys.readouterr().out
    report = json.loads((out / "incident.json").read_text())
    robot = next(r for r in report["robots"] if r["robot_id"] == ROBOT)
    current = next(o for o in robot["off"] if o["metric"] == "motor_current_moving_a")
    assert current["above_own_usual"] > 1
    assert robot["minutes_lost"] > 0
    assert report["time_window"] == {"start_s": 0, "end_s": TICKS}
    assert "cause" not in json.dumps(report)


def _synthetic() -> tuple[np.ndarray, profiles.Profile]:
    rng = np.random.default_rng(1)
    days = 10 + rng.normal(0, 0.5, (5, len(METRICS), 30, 3))
    return days[0], profiles.learn(days, window_s=3600)


def test_one_bad_robot_is_flagged_but_a_bad_day_is_a_fleet_finding() -> None:
    day, learned = _synthetic()
    quiet = watcher.judge(day, learned, 7200)
    assert not quiet["flagged"] and quiet["time_window"] is None

    one = day.copy()
    one[0, 7, 1] += 40  # minutes lost, second hour only
    report = watcher.judge(one, learned, 7200)
    assert report["robot_ids"] == [7] and not report["fleet"]
    assert report["time_window"] == {"start_s": 3600, "end_s": 7200}

    everyone = day.copy()
    everyone[0, :, :] += 40
    report = watcher.judge(everyone, learned, 7200)
    assert report["flagged"] and not report["robot_ids"]
    assert {finding["metric"] for finding in report["fleet"]} == {"minutes_lost"}


def test_fewer_tasks_is_worse_and_more_is_not() -> None:
    day, learned = _synthetic()
    index = list(METRICS).index("tasks_per_hour")
    faster, slower = day.copy(), day.copy()
    faster[index, 3, 2] += 40
    slower[index, 3, 2] -= 9
    assert not watcher.judge(faster, learned, 7200)["flagged"]
    assert watcher.judge(slower, learned, 7200)["robot_ids"] == [3]


def test_bad_input_is_rejected(profile_path: Path, healthy: Path, tmp_path: Path) -> None:
    day, learned = _synthetic()
    with pytest.raises(ValueError, match="does not match"):
        watcher.judge(day[:, :5], learned, 7200)
    with pytest.raises(ValueError, match="at least 3"):
        profiles.learn(np.zeros((2, len(METRICS), 3, 3)))
    with pytest.raises(SystemExit):
        watcher.main([str(healthy), "--out", str(tmp_path), "--profile", str(tmp_path / "no")])
    with pytest.raises(SystemExit):
        profiles.main([str(tmp_path)])


def test_the_crew_has_no_path_to_the_answers() -> None:
    crew = Path(__file__).resolve().parents[1] / "crew"
    for source in crew.glob("*.py"):
        text = source.read_text(encoding="utf-8")
        assert "night-shift-private" not in text and "answer_key" not in text
