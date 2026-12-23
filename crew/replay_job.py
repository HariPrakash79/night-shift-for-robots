"""Replay jobs. Run by the Checker inside a code tree, so ``robot_code`` is the one under test.

    python -m crew.replay_job shift SPEC OUT
    python -m crew.replay_job unseen SPEC OUT [--count 300] [--ticks 600] [--workers 3]

Telemetry stays in memory; only minutes lost, task counts and a digest are written.
"""

import argparse
import json
import multiprocessing
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np

from crew.spec import ReplaySpec, load_spec, shift_config, unseen_config
from robot_code.controller import make_controller
from simulator.config import ZONE_ROBOTS
from simulator.engine import SimResult, Simulation, simulate
from simulator.metrics import NEEDED_COLUMNS, minutes_lost
from simulator.safepath import cli_path
from simulator.telemetry import digest, to_table

FIRST_UNSEEN_SEED = 10_000  # above every seed used for baselines, holdouts and incidents


def zone_minutes(result: SimResult) -> np.ndarray:
    """Minutes lost per robot of a result, in the order of its robots."""
    frame = to_table(result).select(list(NEEDED_COLUMNS)).to_pandas()
    lost = minutes_lost(frame)
    return np.array([float(lost.get(robot, 0.0)) for robot in range(result.columns["x"].shape[1])])


def run_shift(spec: ReplaySpec) -> dict[str, Any]:
    """Replay the failed shift, simulating only its own zone (zones are independent)."""
    result = Simulation(shift_config(spec), make_controller, only_zone=spec.zone).run()
    first = ZONE_ROBOTS * spec.zone
    minutes = zone_minutes(result)
    return {
        "minutes": {str(first + i): round(float(m), 4) for i, m in enumerate(minutes)},
        "tasks_done": result.tasks_done,
        "tasks_released": result.tasks_released,
        "digest": digest(result),
    }


def _one(job: tuple[dict[str, Any], int, int, bool]) -> dict[str, Any]:
    raw, seed, ticks, conditions = job
    spec = ReplaySpec(**raw)
    result = simulate(unseen_config(spec, seed, ticks, conditions), make_controller)
    return {
        "seed": seed,
        "conditions": conditions,
        "minutes": round(float(zone_minutes(result).sum()), 4),
        "tasks_done": result.tasks_done,
        "tasks_released": result.tasks_released,
    }


def run_unseen(spec: ReplaySpec, count: int, ticks: int, workers: int) -> list[dict[str, Any]]:
    """Alternate healthy and incident-condition scenarios on seeds nobody has used."""
    raw = spec.__dict__
    jobs = [(raw, FIRST_UNSEEN_SEED + i, ticks, i % 2 == 1) for i in range(count)]
    if workers <= 1:
        return [_one(job) for job in jobs]
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=context) as pool:
        return list(pool.map(_one, jobs, chunksize=5))  # map keeps input order


def main(argv: Sequence[str] | None = None) -> None:
    """Entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["shift", "unseen"])
    parser.add_argument("spec", type=cli_path)
    parser.add_argument("out", type=cli_path)
    parser.add_argument("--count", type=int, default=300)
    parser.add_argument("--ticks", type=int, default=600)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args(argv)
    spec = load_spec(args.spec)
    if args.kind == "shift":
        data: Any = run_shift(spec)
    else:
        data = run_unseen(spec, args.count, args.ticks, args.workers)
    args.out.write_text(json.dumps(data) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
