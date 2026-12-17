"""Conditions of a shift: things about the world, not about the robot software.

Everything is off by default. Conditions are simulator-side and are never passed
to robot_code directly; a robot only notices them through its sensors.
"""

from dataclasses import dataclass

from simulator.interface import Cell

NOMINAL_MASS_KG = 30.0
HEAVY_MASS_KG = 60.0


@dataclass(frozen=True)
class Closure:
    """Cells of one zone that cannot be entered between two ticks."""

    start: int
    end: int
    zone: int
    cells: tuple[Cell, ...]


@dataclass(frozen=True)
class Scenario:
    """Robot ids are fleet-wide."""

    busy: tuple[tuple[int, int], ...] = ()  # (start, end): more orders, traffic at half speed
    closures: tuple[Closure, ...] = ()
    heavy: frozenset[int] = frozenset()  # robots carrying a heavier frame
    fast_chargers: frozenset[int] = frozenset()  # voltage reads high just after plugging in
    narrow_docks: frozenset[tuple[int, int]] = frozenset()  # (zone, dock x): reverse slowly
    weak_link: frozenset[int] = frozenset()  # robots that sometimes lose their commands
    boot_groups: tuple[tuple[int, ...], ...] = ()  # robots powered on at the same instant
    odometry_offset: frozenset[int] = frozenset()  # position estimate slightly off

    def is_busy(self, time: int) -> bool:
        """True during a busy period."""
        return any(start <= time < end for start, end in self.busy)

    def closed_cells(self, time: int, zone: int) -> frozenset[Cell]:
        """Cells closed in ``zone`` at ``time``."""
        return frozenset(
            cell
            for closure in self.closures
            if closure.zone == zone and closure.start <= time < closure.end
            for cell in closure.cells
        )

    def mass_kg(self, robot_id: int) -> float:
        """Mass of one robot."""
        return HEAVY_MASS_KG if robot_id in self.heavy else NOMINAL_MASS_KG
