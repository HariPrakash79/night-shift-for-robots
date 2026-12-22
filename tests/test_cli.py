import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import pytest

from robot_code.controller import SOFTWARE_VERSION
from simulator import baseline, benchmark, run, summary
from simulator.config import ROBOT_COUNT, SimConfig, parse_wear
from simulator.replay import run_batch

COLUMNS = [
    "time",
    "robot_id",
    "x",
    "y",
    "heading",
    "speed",
    "battery_pct",
    "motor_current",
    "motor_temp",
    "task_id",
    "task_state",
    "error_code",
    "software_version",
    "mass_kg",
    "zone",
]


def test_run_writes_telemetry_and_log_without_wear(tmp_path: Path, capsys) -> None:
    out, log = tmp_path / "shift.parquet", tmp_path / "runs.jsonl"
    run.main(
        [
            "--seed",
            "1",
            "--hours",
            "0.1",
            "--out",
            str(out),
            "--log",
            str(log),
            "--wear",
            "2:motor",
            "--log-every",
            "1",
        ]
    )
    table = pq.read_table(out)
    assert table.column_names == COLUMNS
    assert table.num_rows == 360 * ROBOT_COUNT
    # Whatever release is deployed: a fix tree carries robot_code from the fleet's own branch.
    assert set(table["software_version"].to_pylist()) == {SOFTWARE_VERSION}
    assert "wear" not in log.read_text() and "motor" not in log.read_text()
    assert "tasks done" in capsys.readouterr().out


def test_run_supports_a_small_explicit_fleet(tmp_path: Path) -> None:
    out = tmp_path / "small.parquet"
    log = str(tmp_path / "log.jsonl")
    run.main(["--seed", "1", "--hours", "0.1", "--out", str(out), "--robots", "20", "--log", log])
    table = pq.read_table(out)
    assert 360 * 20 // 5 <= table.num_rows < 360 * 20  # sampled every 5 s plus events


def test_summary_reports_each_robot(tmp_path: Path, capsys) -> None:
    out = tmp_path / "shift.parquet"
    run.main(
        ["--seed", "1", "--hours", "1", "--out", str(out), "--log", str(tmp_path / "log.jsonl")]
    )
    capsys.readouterr()
    summary.main([str(out)])
    text = capsys.readouterr().out
    for heading in ("tasks_done", "minutes_lost", "battery_used_pct", "errors", "fleet:"):
        assert heading in text
    report = summary.summarize(pq.read_table(out).to_pandas())
    done = json.loads((tmp_path / "log.jsonl").read_text())["tasks_done"]
    assert len(report) == ROBOT_COUNT and report["tasks_done"].sum() == done


def test_summary_maths_on_known_telemetry() -> None:
    states = ["to_pick"] * 100 + ["charging"] * 60 + ["to_pick"] * 99 + ["done"]
    battery = [50.0] * 30 + [45.0] * 40 + [40.0] * 30 + [70.0] * 60 + [60.0] * 50 + [55.0] * 50
    codes = ["NONE"] * 200 + ["E_STUCK"] * 30 + ["NONE"] * 29 + ["E_STUCK"]
    frame = pd.DataFrame(
        {
            "time": range(260),
            "robot_id": 0,
            "x": 0,
            "y": 0,
            "task_id": [None] * 100 + [None] * 60 + [None] * 100,
            "task_state": states,
            "battery_pct": battery,
            "error_code": codes,
        }
    )
    row = summary.summarize(frame).iloc[0]
    assert (row["tasks_done"], row["minutes_lost"], row["errors"]) == (1, 1.0, 2)  # 60 s charging
    assert row["battery_used_pct"] == 15.0


def test_baseline_writes_one_file_per_day(tmp_path: Path) -> None:
    out = tmp_path / "baseline"
    baseline.main(
        ["--days", "2", "--hours", "0.05", "--out", str(out), "--log", str(tmp_path / "log.jsonl")]
    )
    files = sorted(out.iterdir())
    assert [f.name for f in files] == ["day_01.parquet", "day_02.parquet"]
    assert files[0].read_bytes() != files[1].read_bytes()


def test_benchmark_records_the_three_timings(tmp_path: Path) -> None:
    log = tmp_path / "bench.jsonl"
    benchmark.main(
        [
            "--hours",
            "0.05",
            "--minutes",
            "1",
            "--count",
            "3",
            "--workers",
            "2",
            "--robots",
            "20",
            "--log",
            str(log),
        ]
    )
    record = json.loads(log.read_text())
    assert {"shift_with_parquet_s", "scenario_s", "batch_s", "robot_count"} <= record.keys()
    assert record["robot_count"] == 20


@pytest.mark.parametrize(
    "kwargs",
    [
        {"seed": -1, "ticks": 1},
        {"seed": 1, "ticks": 0},
        {"seed": 1, "ticks": 1, "wear": ((100, "motor"),)},
        {"seed": 1, "ticks": 1, "robot_count": 101},
        {"seed": 1, "ticks": 1, "robot_count": 0},
    ],
)
def test_invalid_config_is_rejected(kwargs) -> None:
    with pytest.raises(ValueError):
        SimConfig(**kwargs)


@pytest.mark.parametrize("text", ["3", "x:motor", "3:wheels"])
def test_invalid_wear_is_rejected(text: str) -> None:
    with pytest.raises(ValueError):
        parse_wear(text)


def test_invalid_counts_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        run_batch([SimConfig(1, 1)], workers=0)
    with pytest.raises(SystemExit):
        baseline.main(["--days", "0", "--out", str(tmp_path)])
