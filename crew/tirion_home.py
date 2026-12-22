"""A Tirion home of its own for the night's nested ``tirion`` runs.

    python -m crew.tirion_home check

The home lives in ~/.nightshift/tirion_home, outside the repository, and holds only the model
settings the loop needs: no connections, no servers, no trace uploads, and an access level that
never asks.
Sign-in for the ``claude_code`` provider is not stored here, so no credential is copied.
"""

import argparse
import json
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from crew.tirion_cli import run_tirion

# Not in the repository: that drive ignores chmod, and tirion refuses a home that others can write.
HOME = Path.home() / ".nightshift" / "tirion_home"
SETTINGS = """\
schema_version = 1

[permissions]
access = "workspace"

[traces]
uploads_enabled = false

[provider_profiles.claude-plan]
default_build_base_model = "claude-sonnet-5-5"
service = "claude_code"

[model_profiles.night-mid-tier]
base_model = "claude-sonnet-5-5"
provider_profile = "claude-plan"
reasoning_effort = "medium"

[roles]
build = "night-mid-tier"
ask = "night-mid-tier"
plan = "night-mid-tier"
orchestrate = "night-mid-tier"
freehand = "night-mid-tier"
selection_version = 1
"""
MID_TIER_MODEL = "claude-sonnet-5-5"  # the Analyst and the Fixer; the Checker uses no model
SMOKE_PROMPT = (
    "Create a file named hello.txt in the current folder containing the single word ok. "
    "Then reply with the word done."
)
SMOKE_TIMEOUT_S = 120


def settings_file(home: Path) -> Path:
    """Where the home's settings live."""
    return home / "config" / "user-settings.toml"


def ensure(home: Path = HOME, force: bool = False) -> Path:
    """Create the home and its settings if they are missing.

    An existing file is left alone unless ``force``, so a hand edit survives a night run.
    """
    path = settings_file(home)
    path.parent.mkdir(parents=True, exist_ok=True)
    home.chmod(0o700)
    if force or not path.exists():
        path.write_text(SETTINGS, encoding="utf-8")
        path.chmod(0o600)
    return home


def smoke(home: Path = HOME, runner: Any = None) -> dict[str, Any]:
    """A short real run shaped like a Fixer call: write one file, with approvals failing."""
    ensure(home)
    folder = home.parent / "smoke"
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    args = [
        "--prompt", SMOKE_PROMPT,
        "--cd", str(folder),
        "--access", "workspace",
        "--timeout", str(SMOKE_TIMEOUT_S),
        "--prompt-permission-mode", "fail-on-ask",
        "--format", "result-json",
        "--no-memory-auto-save",
        "--no-subagents",
    ]  # fmt: skip
    run = run_tirion(args, folder, SMOKE_TIMEOUT_S, runner, extra_env={"TIRION_HOME": str(home)})
    permissions = (run.result or {}).get("permissions", {})
    wrote = (folder / "hello.txt").is_file()
    return {
        "exit_code": run.exit_code,
        "wrote_the_file": wrote,
        "permissions": permissions,
        "seconds": round(run.seconds, 1),
        "no_card": run.exit_code == 0 and wrote and not permissions.get("denied"),
        "stderr": run.stderr[-300:],
    }


def main(argv: Sequence[str] | None = None) -> None:
    """Entry point."""
    parser = argparse.ArgumentParser(description="Set up or test the night's Tirion home.")
    parser.add_argument("action", choices=["setup", "check"])
    parser.add_argument("--home", type=Path, default=HOME)
    parser.add_argument("--force", action="store_true", help="rewrite the settings file")
    args = parser.parse_args(argv)
    if args.action == "setup":
        print(f"tirion home ready at {ensure(args.home, args.force)}")
        return
    result = smoke(args.home)
    print(json.dumps(result, indent=2))
    if not result["no_card"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
