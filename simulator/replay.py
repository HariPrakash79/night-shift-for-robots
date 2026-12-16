"""Run many short scenarios quickly.

Each scenario is a pure function of its SimConfig with no shared mutable state,
so scenarios can run in a small process pool. Only a compact result (counts and a
digest) crosses process boundaries: no telemetry is retained or written to disk.
"""

import multiprocessing
import os
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

from robot_code.controller import make_controller
from simulator.config import SimConfig
from simulator.engine import simulate
from simulator.telemetry import digest

MAX_WORKERS = 8


@dataclass(frozen=True)
class ScenarioResult:
    """Outcome of one scenario."""

    seed: int
    tasks_released: int
    tasks_done: int
    digest: str


def run_scenario(config: SimConfig) -> ScenarioResult:
    """Run one scenario in memory."""
    result = simulate(config, make_controller)
    return ScenarioResult(config.seed, result.tasks_released, result.tasks_done, digest(result))


def default_workers() -> int:
    """Bounded so memory use stays predictable on large machines."""
    return min(MAX_WORKERS, os.process_cpu_count() or 1)


def run_batch(configs: Sequence[SimConfig], workers: int | None = None) -> list[ScenarioResult]:
    """Run scenarios; results are always in input order, whatever finishes first."""
    workers = default_workers() if workers is None else workers
    if workers < 1:
        raise ValueError("workers must be at least 1")
    if workers == 1 or len(configs) < 2:
        return [run_scenario(config) for config in configs]
    # spawn: safe with the threads numpy and pyarrow start, and the same on every OS
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(min(workers, len(configs)), mp_context=context) as pool:
        return list(pool.map(run_scenario, configs, chunksize=4))
