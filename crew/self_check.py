"""The one command the Fixer may run to see whether its change helps.

The Fixer's folder holds a small ``check_fix`` wrapper that runs this module against a settings
file outside its workspace. Everything that would give the answer away -- the seed, the zone, the
conditions, the affected robots -- stays in that file, which the Fixer cannot read. The only
thing printed is one line: ``excess removed: 83%``.

It replays the incident's own shift once, so it is quick; the Checker still decides with several.
"""

import argparse
import json
import secrets
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:  # the wrapper runs this file by path, from the Fixer's folder
    sys.path.insert(0, str(REPO))

from crew import checker, codebase  # noqa: E402
from crew.profile import Profile  # noqa: E402
from crew.watcher import LOST  # noqa: E402
from simulator.safepath import cli_path  # noqa: E402

WRAPPER = codebase.SELF_CHECK
TOKEN_DIR = "self_check"
SPEC_BESIDE = "spec.json"
PROFILE_BESIDE = "profile.json"


def write_token(work: Path, incident: dict, spec_path: Path, profile: Path) -> Path:
    """Record what a self-check needs, under an unguessable name, and return the token's path.

    Only the robot ids go into the token. The spec and the profile are copied beside it, so every
    path the self-check later opens is derived from the token's own location, which arrives as a
    checked command-line argument, and never from the contents of a file.
    """
    folder = work / TOKEN_DIR
    folder.mkdir(parents=True, exist_ok=True)
    stem = secrets.token_hex(8)
    token = folder / f"{stem}.json"
    token.write_text(
        json.dumps({"robots": [int(r) for r in incident["robot_ids"]]}), encoding="utf-8"
    )
    token.chmod(0o600)
    for name, source in ((SPEC_BESIDE, spec_path), (PROFILE_BESIDE, profile)):
        beside = folder / f"{stem}.{name}"
        shutil.copyfile(source, beside)
        beside.chmod(0o600)
    return token


def install_wrapper(folder: Path, token: Path) -> Path:
    """Put the ``check_fix`` command in the Fixer's folder."""
    path = folder / WRAPPER
    path.write_text(
        "#!/bin/sh\n"
        "# Replays the shift with your change and prints how much of the lost time it removes.\n"
        f'exec "{sys.executable}" -B "{Path(__file__).resolve()}" "{token}"\n',
        encoding="utf-8",
    )
    path.chmod(0o755)
    return path


def measure(
    token: Path,
    folder: Path,
    job: checker.Job = checker.run_job,
    ref: str = codebase.CODE_REF,
) -> float:
    """Fraction of the excess minutes lost that the code in ``folder`` removes.

    ``ref`` is the release on the fleet, taken from a constant rather than from the token: a
    self-check is a convenience measurement, and the Checker decides with the real one.
    """
    work = token.parent
    robots = [int(r) for r in json.loads(token.read_text(encoding="utf-8"))["robots"]]
    before_tree = work.parent / "tree_deployed"
    if not before_tree.exists():
        codebase.full_tree(before_tree, ref)
    after_tree = codebase.full_tree(work / "tree_candidate", ref)
    shutil.rmtree(after_tree / "robot_code")
    shutil.copytree(
        folder / "robot_code",
        after_tree / "robot_code",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    profile = Profile.read(work / f"{token.stem}.{PROFILE_BESIDE}")
    usual = {r: float(profile.own[LOST, r, -1]) for r in robots}
    spec = work / f"{token.stem}.{SPEC_BESIDE}"
    before = job(before_tree, "shift", spec, work / "before.json", ())
    after = job(after_tree, "shift", spec, work / "after.json", ())
    mine = [r for r in robots if str(r) in before["minutes"]]
    excess_before = checker.excess(before["minutes"], mine, usual)
    if excess_before <= 0:
        return 0.0
    return 1 - checker.excess(after["minutes"], mine, usual) / excess_before


def main(argv: Sequence[str] | None = None, job: checker.Job = checker.run_job) -> None:
    """Entry point: print one line and nothing else."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("token", type=cli_path)
    parser.add_argument("--folder", type=cli_path, default=Path.cwd())
    args = parser.parse_args(argv)
    share = measure(args.token, args.folder, job)
    print(f"excess removed: {max(0.0, share) * 100:.0f}%")


if __name__ == "__main__":
    main()
