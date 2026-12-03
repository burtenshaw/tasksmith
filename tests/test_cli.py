import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

import tasksmith
from tasksmith.cli import main

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


def test_version_matches_pyproject():
    with PYPROJECT.open("rb") as f:
        expected = tomllib.load(f)["project"]["version"]
    assert tasksmith.__version__ == expected


def test_version_flag(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert capsys.readouterr().out.strip() == f"tasksmith {tasksmith.__version__}"


def test_no_arguments_prints_help(capsys):
    assert main([]) == 0
    assert "usage: tasksmith" in capsys.readouterr().out


def test_module_entry_point():
    result = subprocess.run(
        [sys.executable, "-m", "tasksmith", "--version"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == f"tasksmith {tasksmith.__version__}"
