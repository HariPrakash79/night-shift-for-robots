from pathlib import Path

import pytest

from crew import codebase
from robot_code.controller import make_controller
from simulator.config import SimConfig
from simulator.engine import SimResult, simulate
from simulator.parallel import run_zones

HOUR = 3600
ROOT = Path(__file__).resolve().parents[1]


def _no_deployed_code() -> str | None:
    """Why the deployed release cannot be copied here, or None when it can."""
    if not (ROOT / ".git").exists():
        return "needs the Git repository, which code copies do not carry"
    if not codebase.ref_exists():
        return (
            f"needs the deployed release {codebase.CODE_REF!r}, which this clone does not carry: "
            "it is kept local, so a CI checkout only has the branch it asked for"
        )
    return None


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Skip the tests that copy the deployed release where it cannot be reached."""
    reason = _no_deployed_code()
    if reason is None:
        return
    skip = pytest.mark.skip(reason=reason)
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
