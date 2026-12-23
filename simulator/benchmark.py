"""CLI: time one full shift, one 10-minute scenario and a 300-scenario batch."""

import argparse
import platform
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path

from simulator import runlog
from simulator.config import ROBOT_COUNT, SHIFT_HOURS, SimConfig, hours_to_ticks
from simulator.replay import default_workers, run_batch, run_scenario
from simulator.run import run_to_file
from simulator.safepath import cli_path

BENCHMARK_LOG = Path("runs/benchmark.jsonl")


def benchmark(
    shift_hours: float, scenario_minutes: float, count: int, workers: int, robot_count: int
) -> dict[str, object]:
    """Return elapsed seconds for the three workloads."""
    scenario_ticks = hours_to_ticks(scenario_minutes / 60)
    with tempfile.TemporaryDirectory() as folder:
        started = time.perf_counter()
        run_to_file(
            SimConfig(1, hours_to_ticks(shift_hours), robot_count=robot_count),
            Path(folder) / "shift.parquet",
            Path(folder) / "log.jsonl",
        )
        shift_s = time.perf_counter() - started

    started = time.perf_counter()
    run_scenario(SimConfig(1, scenario_ticks, robot_count=robot_count))
    scenario_s = time.perf_counter() - started

    started = time.perf_counter()
    run_batch(
        [SimConfig(seed, scenario_ticks, robot_count=robot_count) for seed in range(count)],
        workers,
    )
    batch_s = time.perf_counter() - started

    return {
        "shift_hours": shift_hours,
        "shift_with_parquet_s": round(shift_s, 3),
        "scenario_minutes": scenario_minutes,
        "scenario_s": round(scenario_s, 3),
        "batch_count": count,
        "batch_s": round(batch_s, 3),
        "workers": workers,
        "robot_count": robot_count,
        "python": platform.python_version(),
    }


def main(argv: Sequence[str] | None = None) -> None:
    """Entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hours", type=float, default=SHIFT_HOURS)
    parser.add_argument("--minutes", type=float, default=10.0)
    parser.add_argument("--count", type=int, default=300)
    parser.add_argument("--workers", type=int, default=default_workers())
    parser.add_argument("--log", type=cli_path, default=BENCHMARK_LOG)
    parser.add_argument("--robots", type=int, default=ROBOT_COUNT)
    args = parser.parse_args(argv)
    record = benchmark(args.hours, args.minutes, args.count, args.workers, args.robots)
    runlog.append(args.log, record)
    for name, value in record.items():
        print(f"{name}: {value}")


if __name__ == "__main__":
    main()
