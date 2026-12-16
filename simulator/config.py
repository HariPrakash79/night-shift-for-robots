"""Simulation settings. Wear is simulator-only and is never passed to robot_code."""

from dataclasses import dataclass
from enum import StrEnum

ROBOT_COUNT = 20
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

    def __post_init__(self) -> None:
        if self.seed < 0:
            raise ValueError("seed must be non-negative")
        if self.ticks <= 0:
            raise ValueError("duration must be at least one tick")
        if any(not 0 <= robot < ROBOT_COUNT for robot, _ in self.wear):
            raise ValueError(f"wear robot id must be in 0..{ROBOT_COUNT - 1}")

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
