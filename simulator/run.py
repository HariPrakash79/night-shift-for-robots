"""CLI: simulate one shift and write its telemetry."""

import argparse
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import TextIO

from robot_code.controller import make_controller
from simulator import runlog
from simulator.config import ROBOT_COUNT, SHIFT_HOURS, SimConfig, hours_to_ticks, parse_wear
from simulator.parallel import run_zones
from simulator.progress import StalledRunError
from simulator.telemetry import digest, write_parquet


def run_to_file(
    config: SimConfig, out: Path, log: Path, progress: TextIO | None = None
) -> dict[str, object]:
    """Simulate, write Parquet, log and return the record."""
    started = time.perf_counter()  # measurement only; never an input to the simulation
    result = run_zones(config, make_controller, out=progress)
    write_parquet(result, out)
    record: dict[str, object] = {
        "out": str(out),
        "seed": config.seed,
        "ticks": config.ticks,
        "tasks_released": result.tasks_released,
        "tasks_done": result.tasks_done,
        "digest": digest(result),
        "elapsed_s": round(time.perf_counter() - started, 3),
    }
    runlog.append(log, record)
    return record


def main(argv: Sequence[str] | None = None) -> None:
    """Entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--hours", type=float, default=SHIFT_HOURS)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--wear",
        type=parse_wear,
        action="append",
        default=[],
        metavar="ROBOT:KIND",
        help="motor, battery or sensor; repeatable",
    )
    parser.add_argument("--log", type=Path, default=runlog.RUN_LOG)
    parser.add_argument("--robots", type=int, default=ROBOT_COUNT)
    args = parser.parse_args(argv)
    config = SimConfig(
        args.seed,
        hours_to_ticks(args.hours),
        tuple(args.wear),
        robot_count=args.robots,
    )
    try:
        record = run_to_file(config, args.out, args.log, progress=sys.stderr)
    except StalledRunError as error:
        sys.exit(f"\nstopped: {error}")
    print(
        f"wrote {record['out']}: {record['tasks_done']}/{record['tasks_released']} tasks done "
        f"in {record['elapsed_s']} s"
    )


if __name__ == "__main__":
    main()
