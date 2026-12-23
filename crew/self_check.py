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
from crew.profile import PROFILE_PATH, Profile  # noqa: E402
from crew.watcher import LOST  # noqa: E402
from simulator.safepath import cli_path  # noqa: E402

WRAPPER = codebase.SELF_CHECK
TOKEN_DIR = "self_check"


def write_token(work: Path, incident: dict, spec_path: Path, ref: str, profile: Path) -> Path:
    """Record what a self-check needs, under an unguessable name, and return its path."""
    path = work / TOKEN_DIR / f"{secrets.token_hex(8)}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "robots": [int(r) for r in incident["robot_ids"]],
                "spec": str(spec_path),
                "work": str(work),
                "profile": str(profile),
                "ref": ref,
            }
        ),
        encoding="utf-8",
    )
    path.chmod(0o600)
    return path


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


def measure(settings: dict, folder: Path, job: checker.Job = checker.run_job) -> float:
    """Fraction of the excess minutes lost that the code in ``folder`` removes."""
    work = Path(settings["work"]) / TOKEN_DIR
    before_tree = Path(settings["work"]) / "tree_deployed"
    if not before_tree.exists():
        codebase.full_tree(before_tree, settings["ref"])
    after_tree = codebase.full_tree(work / "tree_candidate", settings["ref"])
    shutil.rmtree(after_tree / "robot_code")
    shutil.copytree(
        folder / "robot_code",
        after_tree / "robot_code",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    profile = Profile.read(Path(settings["profile"]))
    robots = settings["robots"]
    usual = {r: float(profile.own[LOST, r, -1]) for r in robots}
    spec = Path(settings["spec"])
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
    settings = json.loads(args.token.read_text(encoding="utf-8"))
    settings.setdefault("profile", str(PROFILE_PATH))
    share = measure(settings, args.folder, job)
    print(f"excess removed: {max(0.0, share) * 100:.0f}%")


if __name__ == "__main__":
    main()
