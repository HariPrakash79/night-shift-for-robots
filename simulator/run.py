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
from simulator.safepath import cli_path
from simulator.telemetry import DEFAULT_LOG_EVERY, digest, write_parquet


def run_to_file(
    config: SimConfig,
    out: Path,
    log: Path,
    progress: TextIO | None = None,
    log_every: int = DEFAULT_LOG_EVERY,
) -> dict[str, object]:
    """Simulate, write Parquet, log and return the record."""
    started = time.perf_counter()  # measurement only; never an input to the simulation
    result = run_zones(config, make_controller, out=progress)
    rows = write_parquet(result, out, log_every)
    record: dict[str, object] = {
        "out": str(out),
        "seed": config.seed,
        "ticks": config.ticks,
        "log_every": log_every,
        "rows": rows,
        "bytes": out.stat().st_size,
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
    parser.add_argument("--out", type=cli_path, required=True)
    parser.add_argument(
        "--wear",
        type=parse_wear,
        action="append",
        default=[],
        metavar="ROBOT:KIND",
        help="motor, battery or sensor; repeatable",
    )
    parser.add_argument("--log", type=cli_path, default=runlog.RUN_LOG)
    parser.add_argument("--robots", type=int, default=ROBOT_COUNT)
    parser.add_argument(
        "--log-every",
        type=int,
        default=DEFAULT_LOG_EVERY,
        help="write one telemetry row per robot every N seconds; errors and state changes "
        "are always written",
    )
    args = parser.parse_args(argv)
    config = SimConfig(
        args.seed,
        hours_to_ticks(args.hours),
        tuple(args.wear),
        robot_count=args.robots,
    )
    try:
        record = run_to_file(
            config, args.out, args.log, progress=sys.stderr, log_every=args.log_every
        )
    except StalledRunError as error:
        sys.exit(f"\nstopped: {error}")
    print(
        f"wrote {record['out']}: {record['tasks_done']}/{record['tasks_released']} tasks done "
        f"in {record['elapsed_s']} s, {record['rows']} rows, {record['bytes']} bytes"
    )


if __name__ == "__main__":
    main()
