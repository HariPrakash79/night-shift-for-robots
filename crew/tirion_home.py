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
from simulator.safepath import cli_path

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

[model_profiles.night-analyst]
base_model = "claude-haiku-5-5"
provider_profile = "claude-plan"
reasoning_effort = "medium"

[model_profiles.night-fixer]
base_model = "claude-sonnet-5-5"
provider_profile = "claude-plan"
reasoning_effort = "high"

[roles]
ask = "night-analyst"
build = "night-fixer"
plan = "night-analyst"
orchestrate = "night-analyst"
freehand = "night-analyst"
selection_version = 1
"""
# The Analyst runs with --mode ask and the Fixer in build mode, so each role's profile picks its
# model. The Checker uses no model at all.
ANALYST_MODEL = "claude-haiku-5-5"  # the smallest family the plan offers
FIXER_MODEL = "claude-sonnet-5-5"  # mid-tier, at high effort: its one-minute turns were too thin
ROLE_MODELS = {"analyst": ANALYST_MODEL, "fixer": FIXER_MODEL}
FIXER_SMOKE_PROMPT = (
    "Create a file named hello.txt in the current folder containing the single word ok. "
    "Then reply with the word done."
)
ANALYST_SMOKE_PROMPT = (
    'Reply with one JSON object and nothing else: {"cause": "code_bug"}. Do not use any tool.'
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


def _smoke_args(role: str, folder: Path, reply: Path) -> list[str]:
    """The same flags that role's real call uses, so the smoke run picks the same model."""
    common = [
        "--cd", str(folder),
        "--timeout", str(SMOKE_TIMEOUT_S),
        "--prompt-permission-mode", "fail-on-ask",
        "--format", "result-json",
        "--no-memory-auto-save",
        "--no-subagents",
    ]  # fmt: skip
    if role == "analyst":
        return [
            "--prompt", ANALYST_SMOKE_PROMPT,
            "--mode", "ask",
            "--deny-tool", "*",
            "--max-model-requests", "1",
            "--output-last-message", str(reply),
            "--ephemeral",
            *common,
        ]  # fmt: skip
    return ["--prompt", FIXER_SMOKE_PROMPT, "--mode", "build", "--access", "workspace", *common]


def smoke(home: Path = HOME, runner: Any = None, role: str = "fixer") -> dict[str, Any]:
    """A short real run shaped like that role's own call, with approvals set to fail."""
    ensure(home)
    folder = home.parent / f"smoke_{role}"
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    reply = folder / "reply.txt"
    args = _smoke_args(role, folder, reply)
    run = run_tirion(args, folder, SMOKE_TIMEOUT_S, runner, extra_env={"TIRION_HOME": str(home)})
    permissions = (run.result or {}).get("permissions", {})
    if role == "analyst":
        did_the_work = reply.is_file() and bool(reply.read_text(encoding="utf-8").strip())
    else:
        did_the_work = (folder / "hello.txt").is_file()
    # The result's configured_model is the provider profile's default, not the model this role
    # used, so take the model from tirion's own summary line instead.
    wanted = ROLE_MODELS[role]
    ran_the_right_model = wanted in run.stderr
    return {
        "role": role,
        "configured_default": (run.result or {}).get("configured_model"),
        "expected_model": wanted,
        "model_matches": ran_the_right_model if run.stderr.strip() else None,
        "exit_code": run.exit_code,
        "did_the_work": did_the_work,
        "permissions": permissions,
        "seconds": round(run.seconds, 1),
        "no_card": run.exit_code == 0 and did_the_work and not permissions.get("denied"),
        "stderr": run.stderr[-300:],
    }


def main(argv: Sequence[str] | None = None) -> None:
    """Entry point."""
    parser = argparse.ArgumentParser(description="Set up or test the night's Tirion home.")
    parser.add_argument("action", choices=["setup", "check"])
    parser.add_argument("--home", type=cli_path, default=HOME)
    parser.add_argument("--force", action="store_true", help="rewrite the settings file")
    parser.add_argument("--role", choices=["analyst", "fixer", "all"], default="all")
    args = parser.parse_args(argv)
    if args.action == "setup":
        print(f"tirion home ready at {ensure(args.home, args.force)}")
        return
    roles = list(ROLE_MODELS) if args.role == "all" else [args.role]
    results = [smoke(args.home, role=role) for role in roles]
    print(json.dumps(results, indent=2))
    if any(not r["no_card"] or r.get("model_matches") is False for r in results):
        sys.exit(1)


if __name__ == "__main__":
    main()
