"""Deciding that a goal has been reached."""

import math

from simulator.interface import Cell, Observation

ARRIVAL_TOLERANCE = 0.5


def has_arrived(observation: Observation, goal: Cell) -> bool:
    """True when the measured position is within tolerance of the goal."""
    return math.dist(observation.odometry, goal) < ARRIVAL_TOLERANCE
