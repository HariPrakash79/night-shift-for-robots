"""Sampled telemetry keeps quiet seconds sparse but never drops events."""

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from robot_code.controller import make_controller
from simulator import baseline, replay, run
from simulator.config import SimConfig
from simulator.engine import SimResult, simulate
from simulator.telemetry import digest, keep_mask, to_table, write_parquet


@pytest.fixture(scope="module")
def result() -> SimResult:
    return simulate(SimConfig(3, 1200, robot_count=20), make_controller)


def test_quiet_seconds_are_sampled_and_events_are_kept(result: SimResult) -> None:
    keep = keep_mask(result, 5)
    state, error = result.columns["task_state"], result.columns["error_code"]
    assert keep.sum() < 0.5 * keep.size
    assert keep[::5].all()
    assert keep[error != 0].all()
    changed = np.zeros_like(keep)
    changed[1:] = state[1:] != state[:-1]
    assert keep[changed].all()
    assert (changed & (np.arange(len(keep)) % 5 != 0)[:, None]).any()  # events between samples


def test_every_second_is_the_unsampled_table(result: SimResult) -> None:
    assert to_table(result, 5).num_rows < to_table(result, 1).num_rows
    with pytest.raises(ValueError, match="at least 1"):
        keep_mask(result, 0)


def test_sampling_does_not_change_the_simulation(tmp_path: Path, result: SimResult) -> None:
    rows = write_parquet(result, tmp_path / "a.parquet", 5)
    assert pq.read_metadata(tmp_path / "a.parquet").num_rows == rows
    assert digest(result) == digest(simulate(SimConfig(3, 1200, robot_count=20), make_controller))


def test_the_run_log_records_rows_and_size(tmp_path: Path) -> None:
    out = tmp_path / "s.parquet"
    args = ["--seed", "1", "--hours", "0.05", "--robots", "20", "--out", str(out)]
    run.main([*args, "--log", str(tmp_path / "log.jsonl")])
    record = json.loads((tmp_path / "log.jsonl").read_text())
    assert record["log_every"] == 5
    assert record["rows"] == pq.read_metadata(out).num_rows
    assert record["bytes"] == out.stat().st_size


def test_baseline_defaults_to_three_shifts_with_seeds_one_to_three(
    tmp_path: Path, monkeypatch
) -> None:
    seen = []

    def fake(config, path, log, progress=None, log_every=5):
        seen.append((config.seed, path.name, config.ticks, config.robot_count, log_every))
        return {
            "tasks_done": 0,
            "tasks_released": 0,
            "elapsed_s": 0,
            "rows": 0,
            "bytes": 0,
            "out": str(path),
        }

    monkeypatch.setattr(baseline, "run_to_file", fake)
    baseline.main(["--out", str(tmp_path)])
    assert seen == [(s, f"day_0{s}.parquet", 28800, 100, 5) for s in (1, 2, 3)]


def test_replays_keep_telemetry_in_memory(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    results = replay.run_batch([SimConfig(s, 60, robot_count=20) for s in range(3)], workers=1)
    assert all(isinstance(r, replay.ScenarioResult) and len(r.digest) == 64 for r in results)
    assert list(tmp_path.iterdir()) == []
