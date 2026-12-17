"""CLI: write several healthy shifts to use as a reference baseline."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from simulator import runlog
from simulator.config import ROBOT_COUNT, SHIFT_HOURS, SimConfig, hours_to_ticks
from simulator.progress import StalledRunError
from simulator.run import run_to_file

BASE_SEED = 1000  # day N uses seed BASE_SEED + N


def main(argv: Sequence[str] | None = None) -> None:
    """Entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=int, default=5)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--hours", type=float, default=SHIFT_HOURS)
    parser.add_argument("--seed", type=int, default=BASE_SEED)
    parser.add_argument("--log", type=Path, default=runlog.RUN_LOG)
    parser.add_argument("--robots", type=int, default=ROBOT_COUNT)
    args = parser.parse_args(argv)
    if args.days < 1:
        parser.error("--days must be at least 1")
    for day in range(1, args.days + 1):
        config = SimConfig(
            args.seed + day,
            hours_to_ticks(args.hours),
            robot_count=args.robots,
        )
        path = args.out / f"day_{day:02d}.parquet"
        try:
            record = run_to_file(config, path, args.log, progress=sys.stderr)
        except StalledRunError as error:
            sys.exit(f"\nstopped: {error}")
        print(
            f"wrote {record['out']}: {record['tasks_done']}/{record['tasks_released']} tasks "
            f"done in {record['elapsed_s']} s"
        )


if __name__ == "__main__":
    main()
