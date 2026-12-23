"""Path arguments from a command line are resolved and kept inside the project's folders."""

import argparse
from pathlib import Path

import pytest

from simulator.safepath import ALLOWED_ROOTS, REPO, cli_path, inside_allowed_roots


def test_a_path_inside_the_projects_folders_is_accepted_and_resolved(tmp_path: Path) -> None:
    assert cli_path(str(tmp_path / "out.parquet")) == tmp_path / "out.parquet"
    assert cli_path("data/shift.parquet") == REPO / "data" / "shift.parquet"
    # A relative step back that still lands inside a root is fine.
    assert cli_path(str(tmp_path / "a" / ".." / "b")) == tmp_path / "b"
    assert cli_path("~").is_absolute()


def test_a_path_outside_them_is_refused(tmp_path: Path) -> None:
    for outside in ("/etc/passwd", "/", str(REPO / ".." / ".." / ".." / "etc" / "shadow")):
        with pytest.raises(argparse.ArgumentTypeError, match="outside the folders"):
            cli_path(outside)


def test_the_roots_are_the_repository_the_home_folder_and_the_temporary_one() -> None:
    assert REPO in ALLOWED_ROOTS and Path.home() in ALLOWED_ROOTS
    assert all(root.is_absolute() for root in ALLOWED_ROOTS)
    assert inside_allowed_roots(REPO) and inside_allowed_roots(REPO / "crew" / "night.py")
    assert not inside_allowed_roots(Path("/etc/passwd"))
    # The check is about containment, not string prefixes.
    assert not inside_allowed_roots(Path(f"{REPO}-elsewhere"))


def test_an_argparse_parser_refuses_a_bad_path_without_raising_through() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=cli_path)
    assert parser.parse_args(["--out", "data/x.parquet"]).out == REPO / "data" / "x.parquet"
    with pytest.raises(SystemExit):
        parser.parse_args(["--out", "/etc/passwd"])
