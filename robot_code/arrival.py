"""Deciding that a goal has been reached."""

from simulator.interface import Cell, Observation


def has_arrived(observation: Observation, goal: Cell) -> bool:
    """True when the measured position is the goal."""
    return observation.odometry == goal
