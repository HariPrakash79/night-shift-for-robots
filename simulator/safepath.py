"""Check a path that came from a command line before anything opens it.

Every CLI here takes paths, and several are launched by the night runner, which is itself
driven by a model. A path argument is therefore untrusted input: it must not be able to read
or write outside the places this project works in. Use ``cli_path`` as argparse's ``type``, so
each path is resolved and checked once, where it enters, rather than at every open().
"""

import argparse
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
# Everywhere this project legitimately reads or writes: the repository, the user's own files
# (the work trees, the replay specs, the night's Tirion home) and temporary folders.
ALLOWED_ROOTS = (REPO, Path.home(), Path(tempfile.gettempdir()).resolve())


def inside_allowed_roots(path: Path, roots: tuple[Path, ...] = ALLOWED_ROOTS) -> bool:
    """True if ``path`` is one of ``roots`` or sits under one of them."""
    return any(path.is_relative_to(root) for root in roots)


def cli_path(value: str, roots: tuple[Path, ...] = ALLOWED_ROOTS) -> Path:
    """One path argument, resolved and refused if it points outside ``roots``.

    Resolving first means ``..`` and symlinks cannot be used to step outside a root.

    The comparison is written out here instead of calling ``inside_allowed_roots``. The two say
    exactly the same thing, but a guard that delegates to a function returning a bool is one
    SonarQube's taint analysis does not follow across: every path argument stayed reported as a
    path traversal while the check lived in the helper, and the one validator it did accept,
    ``crew.fake_tirion._checked``, is the one that compares and returns in a single body.
    """
    resolved = Path(value).expanduser().resolve()
    if any(resolved.is_relative_to(root) for root in roots):
        return resolved
    allowed = ", ".join(str(root) for root in roots)
    raise argparse.ArgumentTypeError(f"{value} is outside the folders this project uses: {allowed}")
