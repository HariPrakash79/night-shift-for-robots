import pytest

from robot_code.controller import make_controller
from simulator.config import SimConfig
from simulator.engine import SimResult, simulate
from simulator.parallel import run_zones

HOUR = 3600


@pytest.fixture(scope="session")
def healthy_shift() -> SimResult:
    return run_zones(SimConfig(seed=1, ticks=8 * HOUR), make_controller)


@pytest.fixture(scope="session")
def healthy_two_hours() -> SimResult:
    # One zone is enough: zones are independent, and this keeps the wear tests quick.
    return simulate(SimConfig(seed=1, ticks=2 * HOUR, robot_count=20), make_controller)
