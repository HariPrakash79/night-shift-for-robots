import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from robot_code.controller import make_controller
from simulator.config import SimConfig
from simulator.engine import simulate
from simulator.replay import run_batch
from simulator.telemetry import digest, to_table

ROOT = Path(__file__).resolve().parents[1]


def _run(seed: int, ticks: int = 900):
    return simulate(SimConfig(seed, ticks), make_controller)


def test_same_seed_gives_identical_output() -> None:
    first, second = _run(7), _run(7)
    assert to_table(first).equals(to_table(second))
    assert digest(first) == digest(second)


def test_different_seed_gives_different_output() -> None:
    assert digest(_run(7)) != digest(_run(8))


def test_short_run_is_a_prefix_of_a_long_run() -> None:
    short, long = _run(3, 300), _run(3, 900)
    for name, values in short.columns.items():
        np.testing.assert_array_equal(values, long.columns[name][:300])


def test_parquet_bytes_identical_across_processes(tmp_path: Path) -> None:
    outputs = []
    for hash_seed in ("1", "2"):
        out = tmp_path / f"{hash_seed}.parquet"
        command = [
            sys.executable,
            "-m",
            "simulator.run",
            "--seed",
            "5",
            "--hours",
            "0.25",
            "--out",
            str(out),
            "--log",
            str(tmp_path / "log.jsonl"),
        ]
        subprocess.run(
            command,
            cwd=ROOT,
            check=True,
            capture_output=True,
            env={**os.environ, "PYTHONHASHSEED": hash_seed},
        )
        outputs.append(out.read_bytes())
    assert outputs[0] == outputs[1]


def test_batch_order_and_results_do_not_depend_on_workers() -> None:
    configs = [SimConfig(seed, 120) for seed in range(6)]
    serial = run_batch(configs, workers=1)
    assert run_batch(configs, workers=3) == serial
    assert [result.seed for result in serial] == list(range(6))
