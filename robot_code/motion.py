"""Differential drive wheel speeds."""

WHEEL_BASE_M = 0.4
CREEP_SPEED = 0.1
REVERSE_SPEED = 0.2
TURN_RATE = 1.0


def wheel_speeds(linear: float, angular: float) -> tuple[float, float]:
    """Return (left, right); the turn is gentler at creeping speed."""
    if abs(linear) < CREEP_SPEED:
        angular *= abs(linear) / CREEP_SPEED
    half = angular * WHEEL_BASE_M / 2
    return (linear - half, linear + half)


def reverse_out(turn: int, speed_limit: float) -> tuple[float, float]:
    """Wheel speeds for backing out while swinging towards ``turn``."""
    return wheel_speeds(-min(REVERSE_SPEED, speed_limit), turn * TURN_RATE)
