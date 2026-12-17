"""Simulation settings. Wear is simulator-only and is never passed to robot_code."""

from dataclasses import dataclass
from enum import StrEnum

from simulator.scenario import Scenario

ROBOT_COUNT = 100
MAX_ROBOT_COUNT = 100
ZONE_ROBOTS = 20  # each zone is its own floor with its own task queue
SHIFT_HOURS = 8.0


class WearKind(StrEnum):
    """Hardware degradation that can be injected into one robot."""

    MOTOR = "motor"
    BATTERY = "battery"
    SENSOR = "sensor"


@dataclass(frozen=True)
class SimConfig:
    """Everything that determines a run; equal configs give equal output."""

    seed: int
    ticks: int
    wear: tuple[tuple[int, WearKind], ...] = ()
    robot_count: int = ROBOT_COUNT
    scenario: Scenario = Scenario()

    def __post_init__(self) -> None:
        if self.seed < 0:
            raise ValueError("seed must be non-negative")
        if self.ticks <= 0:
            raise ValueError("duration must be at least one tick")
        if not 1 <= self.robot_count <= MAX_ROBOT_COUNT:
            raise ValueError(f"robot count must be in 1..{MAX_ROBOT_COUNT}")
        if any(not 0 <= robot < self.robot_count for robot, _ in self.wear):
            raise ValueError(f"wear robot id must be in 0..{self.robot_count - 1}")

    @property
    def zones(self) -> int:
        """Number of zones needed for the fleet."""
        return (self.robot_count + ZONE_ROBOTS - 1) // ZONE_ROBOTS

    def has_wear(self, robot_id: int, kind: WearKind) -> bool:
        """True if ``kind`` is enabled for this robot."""
        return (robot_id, kind) in self.wear


def parse_wear(text: str) -> tuple[int, WearKind]:
    """Parse a ``ROBOT:KIND`` command-line value such as ``3:motor``."""
    robot, separator, kind = text.partition(":")
    if not separator:
        raise ValueError("wear must look like ROBOT:KIND")
    return int(robot), WearKind(kind)


def hours_to_ticks(hours: float) -> int:
    """One tick is one simulated second."""
    return round(hours * 3600)
