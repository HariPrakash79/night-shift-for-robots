"""Which way the robot is facing."""

from simulator.interface import Observation


def current_heading(observation: Observation) -> int:
    """Read this robot's own IMU from the sensor bus."""
    return next(heading for robot, heading in observation.imu if robot == observation.robot_id)
