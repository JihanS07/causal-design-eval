import importlib
import importlib.metadata
import tomllib
from pathlib import Path

import pytest
from packaging.version import Version

ROOT = Path(__file__).resolve().parents[1]


def _split_pin(line):
    # "numpy==2.5.5" -> ("numpy", "2.5.5"); version is "" if not pinned with ==
    name, _, version = line.partition("==")
    return name.strip(), version.strip()


def _direct_lines():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    return project["dependencies"] + project["optional-dependencies"]["dev"]


def _lock_lines():
    lines = (ROOT / "requirements-lock.txt").read_text().splitlines()
    return [line for line in lines if line.strip() and not line.startswith("#")]


DIRECT = [_split_pin(line) for line in _direct_lines()]
LOCK = [_split_pin(line) for line in _lock_lines()]


@pytest.mark.parametrize("line", _direct_lines())
def test_direct_dependency_is_pinned_exactly(line):
    assert line.count("==") == 1, line


@pytest.mark.parametrize("name,version", DIRECT)
def test_direct_pin_imports_and_matches(name, version):
    importlib.import_module(name)
    assert importlib.metadata.version(name) == version


@pytest.mark.parametrize("name,version", DIRECT)
def test_direct_pin_is_in_lock_file(name, version):
    assert (name, version) in LOCK


@pytest.mark.parametrize("name,version", LOCK)
def test_installed_matches_lock_file(name, version):
    assert importlib.metadata.version(name) == version


@pytest.mark.parametrize("name,version", LOCK)
def test_lock_file_has_no_prereleases(name, version):
    assert not Version(version).is_prerelease, f"{name}=={version}"


def test_package_imports():
    importlib.import_module("causal_design_eval")
