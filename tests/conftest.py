from pathlib import Path

import pytest

from robot_code.controller import make_controller
from simulator.config import SimConfig
from simulator.engine import SimResult, simulate
from simulator.parallel import run_zones

HOUR = 3600
ROOT = Path(__file__).resolve().parents[1]


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Code copies carry no .git folder, so tests that read Git history cannot run there."""
    if (ROOT / ".git").exists():
        return
    skip = pytest.mark.skip(reason="needs the Git repository, which code copies do not carry")
    for item in items:
        if "needs_git" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def healthy_shift() -> SimResult:
    return run_zones(SimConfig(seed=1, ticks=8 * HOUR), make_controller)


@pytest.fixture(scope="session")
def healthy_two_hours() -> SimResult:
    # One zone is enough: zones are independent, and this keeps the wear tests quick.
    return simulate(SimConfig(seed=1, ticks=2 * HOUR, robot_count=20), make_controller)
