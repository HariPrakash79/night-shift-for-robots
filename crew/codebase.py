"""Copies of the deployed code, and a check that nobody touched anything else.

The deployed code is taken from a Git ref with ``git archive``, which carries no history,
so the copies handed to the model-driven steps contain no ``.git`` folder.
"""

import difflib
import hashlib
import io
import shutil
import subprocess
import tarfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CODE_REF = "v2"  # the release currently on the fleet
SUPPORT_FILES = ("simulator/__init__.py", "simulator/interface.py")
IGNORED_PARTS = {"__pycache__", ".tirion", ".pytest_cache"}
BRIEF = "incident.md"
SELF_CHECK = "check_fix"  # the one command the Fixer may run in its folder


def ref_exists(ref: str = CODE_REF, repo: Path = REPO) -> bool:
    """True if ``ref`` resolves in ``repo``.

    The release on the fleet is kept local, so a fresh clone (a CI checkout, say) has only the
    branch it asked for. Archiving a ref it does not carry fails, which is worth knowing before
    trying rather than after.
    """
    done = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"],
        capture_output=True,
        check=False,
    )
    return done.returncode == 0


def archive(ref: str, paths: list[str], dest: Path, repo: Path = REPO) -> None:
    """Extract ``paths`` as they are at ``ref`` into ``dest`` (created, no Git metadata)."""
    data = subprocess.run(
        ["git", "-C", str(repo), "archive", ref, *paths], check=True, capture_output=True
    ).stdout
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        tar.extractall(dest, filter="data")


def deployed_copy(dest: Path, ref: str = CODE_REF, repo: Path = REPO) -> Path:
    """robot_code as deployed, plus the one interface file it imports."""
    if dest.exists():
        shutil.rmtree(dest)
    archive(ref, ["robot_code", *SUPPORT_FILES], dest, repo)
    return dest


def full_tree(dest: Path, ref: str = CODE_REF, repo: Path = REPO) -> Path:
    """A project to replay in and run the tests against: this branch, with ``ref``'s robot_code.

    Only ``robot_code`` comes from ``ref``, the release on the fleet. The simulator, the crew's
    own tools and the tests come from this branch, and the folders being edited are overlaid from
    the working tree, so the tests always match the code they were written for. A tree mixing
    this branch's tools with another branch's tests fails tests for no fault of the robot code.
    """
    if dest.exists():
        shutil.rmtree(dest)
    archive("HEAD", ["."], dest, repo)
    shutil.rmtree(dest / "robot_code")
    archive(ref, ["robot_code"], dest, repo)
    for folder in ("crew", "tests"):
        shutil.copytree(
            repo / folder,
            dest / folder,
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns("__pycache__"),
        )
    return dest


def files(root: Path) -> list[Path]:
    """Relative paths of every file below ``root``, in a stable order."""
    return sorted(
        path.relative_to(root)
        for path in root.rglob("*")
        if path.is_file() and not IGNORED_PARTS & set(path.relative_to(root).parts)
    )


def manifest(root: Path) -> dict[str, str]:
    """Relative path -> SHA-256 of its content."""
    return {
        path.as_posix(): hashlib.sha256((root / path).read_bytes()).hexdigest()
        for path in files(root)
    }


def outside_changes(work: Path, reference: Path) -> list[str]:
    """Paths outside ``robot_code/`` that differ from ``reference`` (the brief is allowed)."""
    before, after = manifest(reference), manifest(work)
    changed = []
    for name in sorted(before.keys() | after.keys()):
        if name.startswith("robot_code/") or name in (BRIEF, SELF_CHECK):
            continue
        if before.get(name) != after.get(name):
            changed.append(name)
    return changed


def diff(before: Path, after: Path) -> str:
    """Unified diff of robot_code between two copies."""
    old, new = manifest(before), manifest(after)
    chunks = []
    for name in sorted(old.keys() | new.keys()):
        if not name.startswith("robot_code/") or old.get(name) == new.get(name):
            continue
        a = (before / name).read_text().splitlines(True) if name in old else []
        b = (after / name).read_text().splitlines(True) if name in new else []
        chunks.extend(difflib.unified_diff(a, b, f"a/{name}", f"b/{name}"))
    return "".join(chunks)


def contract_text(root: Path) -> str:
    """The interface file robot_code is written against."""
    return (root / "simulator" / "interface.py").read_text(encoding="utf-8")


def source_text(root: Path) -> str:
    """Every robot_code source file, with its path, as one block of text."""
    parts = []
    for path in sorted((root / "robot_code").rglob("*.py")):
        if IGNORED_PARTS & set(path.parts):
            continue
        parts.append(f"### {path.relative_to(root).as_posix()}\n{path.read_text()}")
    return "\n".join(parts)
