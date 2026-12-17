"""Which way the robot is facing."""

from simulator.interface import Observation


def current_heading(observation: Observation) -> int:
    """Read the IMU from the sensor bus."""
    _, heading = observation.imu[0]
    return heading
