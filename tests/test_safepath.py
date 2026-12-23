"""Path arguments from a command line are resolved and kept inside the project's folders.

Containment is checked against temporary roots made here, not against this machine's layout:
on a CI runner the repository itself sits under the home folder, so a path built by stepping
out of the repository can still land inside an allowed root.
"""

import argparse
from pathlib import Path

import pytest

from simulator.safepath import ALLOWED_ROOTS, REPO, cli_path, inside_allowed_roots


@pytest.fixture
def roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """Two known roots, standing in for the repository and the home folder.

    ``roots`` is passed to each call as well: the functions bind ``ALLOWED_ROOTS`` as a default
    argument, so patching the module attribute alone would leave the real roots in use and the
    assertions would prove nothing.
    """
    repo, home = tmp_path / "repo", tmp_path / "home"
    for root in (repo, home):
        root.mkdir()
    fake = (repo, home)
    monkeypatch.setattr("simulator.safepath.ALLOWED_ROOTS", fake)
    return fake


def test_a_path_inside_a_root_is_accepted_and_resolved(roots: tuple[Path, Path]) -> None:
    repo, home = roots
    assert cli_path(str(repo / "data" / "out.parquet"), roots) == repo / "data" / "out.parquet"
    assert cli_path(str(home / "night-shift-work"), roots) == home / "night-shift-work"
    assert cli_path(str(repo), roots) == repo  # a root itself
    # A step back that lands inside a root again is fine.
    assert cli_path(str(repo / "a" / ".." / "b"), roots) == repo / "b"


def test_a_sibling_whose_name_merely_starts_with_a_root_is_refused(
    roots: tuple[Path, Path],
) -> None:
    repo, _ = roots
    sibling = Path(f"{repo}-elsewhere")
    sibling.mkdir()
    assert not inside_allowed_roots(sibling, roots)  # containment, not a string prefix
    assert not inside_allowed_roots(sibling / "secret.txt", roots)
    with pytest.raises(argparse.ArgumentTypeError, match="outside the folders"):
        cli_path(str(sibling / "secret.txt"), roots)


def test_a_path_that_climbs_out_of_a_root_is_refused(roots: tuple[Path, Path]) -> None:
    repo, _ = roots
    escape = repo / ".." / ".." / "escaped.txt"
    assert not inside_allowed_roots(escape.resolve(), roots)
    with pytest.raises(argparse.ArgumentTypeError, match="outside the folders"):
        cli_path(str(escape), roots)


@pytest.mark.parametrize("outside", ["/etc/passwd", "/"])
def test_system_paths_are_refused(outside: str, roots: tuple[Path, Path]) -> None:
    assert not inside_allowed_roots(Path(outside), roots)
    with pytest.raises(argparse.ArgumentTypeError, match="outside the folders"):
        cli_path(outside, roots)


def test_an_argparse_parser_refuses_a_bad_path_without_raising_through(
    roots: tuple[Path, Path],
) -> None:
    repo, _ = roots
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=lambda value: cli_path(value, roots))
    assert parser.parse_args(["--out", str(repo / "x.parquet")]).out == repo / "x.parquet"
    with pytest.raises(SystemExit):
        parser.parse_args(["--out", "/etc/passwd"])


def test_the_real_roots_cover_this_project_wherever_it_is_checked_out() -> None:
    """No claim about where the repository sits: only that it and the home folder are allowed."""
    assert REPO in ALLOWED_ROOTS and Path.home() in ALLOWED_ROOTS
    assert all(root.is_absolute() for root in ALLOWED_ROOTS)
    assert inside_allowed_roots(REPO) and inside_allowed_roots(REPO / "crew" / "night.py")
    # Relative paths resolve against the working directory, which is the repository.
    assert cli_path("data/shift.parquet") == REPO / "data" / "shift.parquet"
    assert cli_path("~") == Path.home()
