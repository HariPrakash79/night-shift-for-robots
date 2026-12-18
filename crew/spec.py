"""Replay specs: how to rebuild a flagged shift's world, kept outside the repository.

A spec holds the seed, the zone, the world conditions and any hardware wear, in plain
JSON. It says nothing about which software setting causes trouble.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from simulator.config import ZONE_ROBOTS, SimConfig, WearKind
from simulator.scenario import Closure, Scenario

ID_FIELDS = ("heavy", "fast_chargers", "weak_link", "odometry_offset")


@dataclass(frozen=True)
class ReplaySpec:
    """What is needed to replay one shift."""

    seed: int
    zone: int
    ticks: int
    robot_count: int
    scenario: dict[str, Any]
    wear: list[list[Any]]


def load_spec(path: Path) -> ReplaySpec:
    """Read a spec file."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    return ReplaySpec(
        raw["seed"],
        raw["zone"],
        raw["ticks"],
        raw.get("robot_count", 100),
        raw.get("scenario", {}),
        raw.get("wear", []),
    )


def _window(start: int, end: int, horizon: int | None) -> tuple[int, int]:
    """Keep a window as is, or, for a short replay, start it at once and keep its length."""
    return (start, end) if horizon is None else (0, min(end - start, horizon))


def scenario_from(raw: dict[str, Any], zone_shift: int = 0, horizon: int | None = None) -> Scenario:
    """Build a Scenario; ``zone_shift`` moves zone ``n`` to zone 0 (``n`` is that zone)."""
    first = ZONE_ROBOTS * zone_shift
    values: dict[str, Any] = {}
    if "busy" in raw:
        values["busy"] = tuple(_window(s, e, horizon) for s, e in raw["busy"])
    if "closures" in raw:
        values["closures"] = tuple(
            Closure(*_window(c["start"], c["end"], horizon), c["zone"] - zone_shift,
                    tuple(tuple(cell) for cell in c["cells"]))
            for c in raw["closures"]
        )  # fmt: skip
    if "narrow_docks" in raw:
        values["narrow_docks"] = frozenset((z - zone_shift, x) for z, x in raw["narrow_docks"])
    if "boot_groups" in raw:
        values["boot_groups"] = tuple(tuple(i - first for i in g) for g in raw["boot_groups"])
    for name in ID_FIELDS:
        if name in raw:
            values[name] = frozenset(i - first for i in raw[name])
    return Scenario(**values)


def shift_config(spec: ReplaySpec) -> SimConfig:
    """The failed shift exactly as it was."""
    return SimConfig(
        spec.seed,
        spec.ticks,
        tuple((robot, WearKind(kind)) for robot, kind in spec.wear),
        spec.robot_count,
        scenario_from(spec.scenario),
    )


def unseen_config(spec: ReplaySpec, seed: int, ticks: int, with_conditions: bool) -> SimConfig:
    """One zone, a short shift, a new seed; optionally with the incident's conditions."""
    if not with_conditions:
        return SimConfig(seed, ticks, (), ZONE_ROBOTS)
    first = ZONE_ROBOTS * spec.zone
    wear = tuple(
        (robot - first, WearKind(kind))
        for robot, kind in spec.wear
        if first <= robot < first + ZONE_ROBOTS
    )
    return SimConfig(seed, ticks, wear, ZONE_ROBOTS, scenario_from(spec.scenario, spec.zone, ticks))
