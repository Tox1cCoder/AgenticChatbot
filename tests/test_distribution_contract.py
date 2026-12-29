"""The wheel and the frozen environments must be able to run the application.

Both failures these pin were invisible from the checkout: an editable install puts
every top-level package on the path, and a developer's environment had already moved
past the frozen pytest plugin.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_FROZEN_FILES = ("requirements.txt", "environment.yml")


def _pyproject() -> dict:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def _pins(name: str) -> dict[str, str]:
    """Every ``name==version`` pin in a frozen file, pip or Conda pip section."""
    text = (ROOT / name).read_text(encoding="utf-8")
    return {
        package.lower(): version
        for package, version in re.findall(
            r"^\s*(?:-\s+)?([A-Za-z0-9_.\-]+)==([^\s;]+)", text, flags=re.MULTILINE
        )
    }


def test_wheel_ships_every_runtime_package():
    packages = _pyproject()["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"]

    assert {"app", "client_backend", "shared"} <= set(packages)


def test_frozen_files_pin_the_pytest_asyncio_that_has_the_loop_factory_hook():
    pins = {name: _pins(name).get("pytest-asyncio") for name in _FROZEN_FILES}

    assert pins == dict.fromkeys(_FROZEN_FILES, "1.4.0")


def test_frozen_files_agree_on_the_framework_versions_the_design_was_checked_against():
    expected = {
        "fastapi": "0.139.2",
        "langchain": "1.5.2",
        "langgraph": "1.2.25",
        "langgraph-checkpoint-postgres": "3.2.1",
    }

    for name in _FROZEN_FILES:
        pins = _pins(name)
        assert {package: pins.get(package) for package in expected} == expected, name
