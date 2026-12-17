"""Run each zone in its own process. Zones share nothing, so results match a serial run."""

import multiprocessing
import os
from concurrent.futures import FIRST_EXCEPTION, ProcessPoolExecutor, wait
from typing import Any, TextIO

import numpy as np

from simulator.config import ZONE_ROBOTS, SimConfig
from simulator.engine import SimResult, Simulation
from simulator.interface import ControllerFactory
from simulator.progress import STALL_TICKS, Board, Watch

POLL_S = 0.2
SERIAL_POLL_TICKS = 100

_shared: tuple[Board, Any] | None = None  # set once in each worker process


class _Cancelled(Exception):
    """The parent asked the workers to stop."""


def run_zones(
    config: SimConfig,
    factory: ControllerFactory,
    workers: int | None = None,
    stall_limit: int | None = STALL_TICKS,
    out: TextIO | None = None,
) -> SimResult:
    """Simulate with progress and a stall limit; ``factory`` must be picklable if parallel."""
    if workers is None:
        workers = min(config.zones, os.process_cpu_count() or 1)
    if workers > 1 and config.zones > 1 and not _zones_are_linked(config):
        return _run_parallel(config, factory, min(workers, config.zones), stall_limit, out)
    return _run_serial(config, factory, stall_limit, out)


def _zones_are_linked(config: SimConfig) -> bool:
    """A shared sensor bus across zones is the only way one zone can see another."""
    return any(
        len({robot // ZONE_ROBOTS for robot in group}) > 1 for group in config.scenario.boot_groups
    )


def _run_serial(
    config: SimConfig, factory: ControllerFactory, stall_limit: int | None, out: TextIO | None
) -> SimResult:
    board = Board.local(config.ticks, config.zones)
    watch = Watch(board, stall_limit, out)

    def report(zone: int, tick: int, moved: bool) -> None:
        board.report(zone, tick, moved)
        if zone == config.zones - 1 and (tick + 1) % SERIAL_POLL_TICKS == 0:
            watch.poll()

    result = Simulation(config, factory).run(report)
    watch.poll(final=True)
    return result


def _run_parallel(
    config: SimConfig,
    factory: ControllerFactory,
    workers: int,
    stall_limit: int | None,
    out: TextIO | None,
) -> SimResult:
    context = multiprocessing.get_context("spawn")
    moved = context.RawArray("B", config.ticks * config.zones)
    done = context.RawArray("q", config.zones)
    cancel = context.RawValue("B", 0)
    watch = Watch(Board(config.ticks, moved, done), stall_limit, out)
    with ProcessPoolExecutor(
        workers, context, _attach, (config.ticks, moved, done, cancel)
    ) as pool:
        futures = [pool.submit(_run_zone, config, factory, zone) for zone in range(config.zones)]
        try:
            pending = set(futures)
            while pending:
                finished, pending = wait(pending, POLL_S, FIRST_EXCEPTION)
                for future in finished:
                    future.result()  # surface a worker's failure straight away
                watch.poll()
            watch.poll(final=True)
        except BaseException:
            cancel.value = 1
            pool.shutdown(cancel_futures=True)
            raise
    return _merge([future.result() for future in futures])


def _attach(ticks: int, moved: Any, done: Any, cancel: Any) -> None:
    global _shared  # noqa: PLW0603 - per-process handle to the shared buffers
    _shared = (Board(ticks, moved, done), cancel)


def _run_zone(config: SimConfig, factory: ControllerFactory, zone: int) -> SimResult:
    assert _shared is not None
    board, cancel = _shared

    def report(index: int, tick: int, moved: bool) -> None:
        if cancel.value:
            raise _Cancelled
        board.report(index, tick, moved)

    return Simulation(config, factory, only_zone=zone).run(report)


def _merge(parts: list[SimResult]) -> SimResult:
    columns = {name: np.hstack([part.columns[name] for part in parts]) for name in parts[0].columns}
    return SimResult(
        columns,
        tuple(version for part in parts for version in part.software_versions),
        tuple(mass for part in parts for mass in part.masses_kg),
        sum(part.tasks_released for part in parts),
        sum(part.tasks_done for part in parts),
    )
