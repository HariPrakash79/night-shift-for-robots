import pytest

from robot_code.controller import make_controller
from simulator.config import SimConfig
from simulator.engine import SimResult, simulate

HOUR = 3600


@pytest.fixture(scope="session")
def healthy_shift() -> SimResult:
    return simulate(SimConfig(seed=1, ticks=8 * HOUR), make_controller)


@pytest.fixture(scope="session")
def healthy_two_hours() -> SimResult:
    return simulate(SimConfig(seed=1, ticks=2 * HOUR), make_controller)
