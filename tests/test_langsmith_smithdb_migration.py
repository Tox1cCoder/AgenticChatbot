"""Guard production LangSmith calls against deprecated SDK methods and endpoints."""

from __future__ import annotations

import ast
import inspect
import io
import re
import tokenize
from importlib.metadata import version
from pathlib import Path
from typing import Any

import pytest
from langsmith import AsyncClient, Client
from langsmith._internal._beta_decorator import deprecated
from packaging.specifiers import SpecifierSet
from packaging.version import Version

ROOT = Path(__file__).resolve().parents[1]
SMITHDB_FLOOR = Version("0.10.15")
#: Raw v1 paths, for anyone who hand-rolls a request instead of using the SDK.
#: Deliberately anchored to ``/api/v1/``: the replacement for the first of these
#: is ``/api/v2/runs/query``, so an unanchored ``/runs/query`` would ban the fix
#: along with the defect.
LEGACY_ENDPOINT_LITERALS = (
    "/api/v1/runs/query",
    "/api/v1/runs/",
    "/api/v1/public/runs",
    "/api/v1/annotation-queues/",
)
#: ``POST /api/v1/datasets/{dataset_id}/runs``, the legacy experiment-run write.
LEGACY_DATASET_RUNS_PATH = re.compile(r"/api/v1/datasets/[^\s\"']*?/runs")
PRODUCTION_ROOTS = ("app", "scripts")
CLIENT_CLASSES = (Client, AsyncClient)
DECLARATION_FILES = ("pyproject.toml", "environment.yml", "requirements.txt")
PRE_SMITHDB_RELEASES = ("0.3.45", "0.8.11", "0.9.8", "0.10.9", "0.10.14")
_SPECIFIER = re.compile(r"langsmith\s*((?:[<>=!~]=?[^,\s\"']+)(?:\s*,\s*[<>=!~]=?[^,\s\"']+)*)")


def _declared_specifier(filename: str) -> str:
    matches = _SPECIFIER.findall((ROOT / filename).read_text(encoding="utf-8"))
    assert len(matches) == 1, f"{filename} must declare langsmith exactly once, found {matches}"
    return matches[0]


def test_installed_langsmith_matches_project_requirement():
    permitted = SpecifierSet(_declared_specifier("pyproject.toml"))
    assert permitted.contains(version("langsmith"))


@pytest.mark.parametrize("filename", DECLARATION_FILES)
def test_declared_langsmith_versions_allow_smithdb_frozen_pin(filename: str):
    permitted = SpecifierSet(_declared_specifier(filename))
    frozen_version = Version(_declared_specifier("requirements.txt").removeprefix("=="))

    assert not [release for release in PRE_SMITHDB_RELEASES if permitted.contains(release)]
    assert frozen_version >= SMITHDB_FLOOR
    assert permitted.contains(frozen_version)


def _executable_source(source: str) -> str:
    """Blank comments and docstrings, preserving every other character position.

    Prose that names a deprecated method is documentation, not a call site --
    this module's own docstring explains the endpoints it replaces. Ordinary
    string literals stay intact so a hardcoded ``/api/v1/runs/query`` URL is
    still caught.
    """
    offsets = [0]
    for line in source.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line))
    characters = list(source)

    def blank(start: tuple[int, int], end: tuple[int, int]) -> None:
        first = offsets[start[0] - 1] + start[1]
        last = min(offsets[end[0] - 1] + end[1], len(characters))
        for index in range(first, last):
            if characters[index] != "\n":
                characters[index] = " "

    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type == tokenize.COMMENT:
            blank(token.start, token.end)

    documented = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, documented) or not node.body:
            continue
        first = node.body[0]
        if (
            isinstance(first, ast.Expr)
            and isinstance(first.value, ast.Constant)
            and isinstance(first.value.value, str)
            and first.end_lineno is not None
            and first.end_col_offset is not None
        ):
            blank((first.lineno, first.col_offset), (first.end_lineno, first.end_col_offset))

    return "".join(characters)


def _deprecation_code_marks() -> tuple[Any, Any]:
    """The code objects langsmith's own ``deprecated`` decorator produces.

    Every decoration shares one code object, so identity against a probe is an
    exact test for "the installed SDK marks this method deprecated" -- with no
    hand-maintained list to fall behind the next SDK bump. That matters here:
    the four markers this replaced named three of the seventeen methods the
    installed SDK actually marks.
    """

    def _probe() -> None: ...

    async def _aprobe() -> None: ...

    return deprecated("probe")(_probe).__code__, deprecated("probe")(_aprobe).__code__


def _deprecated_client_methods() -> dict[str, str]:
    """Every deprecated client method, mapped to the SDK's own guidance."""
    sync_mark, async_mark = _deprecation_code_marks()
    found: dict[str, str] = {}
    for client_class in CLIENT_CLASSES:
        for name in dir(client_class):
            if name.startswith("_"):
                continue
            attribute = getattr(client_class, name, None)
            if getattr(attribute, "__code__", None) not in (sync_mark, async_mark):
                continue
            found[name] = next(
                (
                    cell.cell_contents
                    for cell in (attribute.__closure__ or ())
                    if isinstance(cell.cell_contents, str)
                ),
                "deprecated by the installed SDK",
            )
    return found


def _methods_reaching_v1_behind_a_suppressed_warning() -> dict[str, str]:
    """Supported methods that call a deprecated one with the warning silenced.

    These are the dangerous ones. They are not themselves deprecated and they
    emit nothing at runtime, so the only way to know is to read the SDK --
    which is exactly how ``get_test_results()``, the call this migration
    started from, looked clean while reaching ``POST /api/v1/runs/query``.
    """
    found: dict[str, str] = {}
    for client_class in CLIENT_CLASSES:
        for name in dir(client_class):
            if name.startswith("_"):
                continue
            attribute = getattr(client_class, name, None)
            if not callable(attribute):
                continue
            try:
                source = inspect.getsource(attribute)
            except (OSError, TypeError):
                continue
            if "suppress_deprecation_warning" in source:
                found[name] = (
                    "reaches a v1 endpoint behind a suppressed deprecation "
                    "warning; call the v2 resource directly"
                )
    return found


def banned_client_methods() -> dict[str, str]:
    return {
        **_deprecated_client_methods(),
        **_methods_reaching_v1_behind_a_suppressed_warning(),
    }


def test_the_ban_list_is_derived_from_the_installed_sdk():
    """Guard the guard: an empty or stale inventory would pass everything."""
    deprecated_methods = _deprecated_client_methods()

    assert {"list_runs", "read_run", "get_experiment_results"} <= set(deprecated_methods)
    assert all("2027" in message for message in deprecated_methods.values())
    assert "get_test_results" in _methods_reaching_v1_behind_a_suppressed_warning()


def test_production_python_calls_no_deprecated_or_v1_falling_back_client_method():
    """Ban by method name, accepting that a name can belong to something else.

    ``.evaluate_run(`` is also the LangSmith *evaluator* protocol method, so a
    custom evaluator would trip this. That is the right way round to be wrong:
    a false positive is one loud line naming the SDK's own guidance, and the
    developer can see in a second that it is not a client call. A miss is what
    this whole migration is cleaning up.
    """
    banned = banned_client_methods()
    offenders: list[str] = []
    for root in PRODUCTION_ROOTS:
        for path in sorted((ROOT / root).rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            code = _executable_source(path.read_text(encoding="utf-8"))
            offenders.extend(
                f"{path.relative_to(ROOT).as_posix()}: .{name}() -- {banned[name]}"
                for name in sorted(banned)
                if f".{name}(" in code
            )

    assert offenders == []


def test_production_python_contains_no_legacy_langsmith_endpoint():
    offenders: list[str] = []
    for root in PRODUCTION_ROOTS:
        for path in sorted((ROOT / root).rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            code = _executable_source(path.read_text(encoding="utf-8"))
            offenders.extend(
                f"{path.relative_to(ROOT).as_posix()}: {literal}"
                for literal in LEGACY_ENDPOINT_LITERALS
                if literal in code
            )
            if LEGACY_DATASET_RUNS_PATH.search(code):
                offenders.append(f"{path.relative_to(ROOT).as_posix()}: legacy experiment-run path")

    assert offenders == []


def test_the_inventory_still_detects_a_real_call_site():
    """Guard the guard: blanking documentation must not blind the scan."""
    code = _executable_source(
        '"""Mentions .list_runs( and /api/v1/runs/query in prose."""\n'
        "# and .get_test_results( in a comment\n"
        "def read(client):\n"
        '    """Docstring naming .get_experiment_results( too."""\n'
        "    client.list_runs(project_name='p')\n"
        '    return client.session.post("https://host/api/v1/runs/query")\n'
    )

    assert [name for name in banned_client_methods() if f".{name}(" in code] == ["list_runs"]
    # The retrieve prefix is contained in the query path, so one hardcoded URL
    # trips both. Overlap costs a duplicated offender line and nothing else.
    assert {literal for literal in LEGACY_ENDPOINT_LITERALS if literal in code} == {
        "/api/v1/runs/query",
        "/api/v1/runs/",
    }


def test_the_v2_replacement_path_is_not_itself_banned():
    """``/api/v2/runs/query`` is the fix; an unanchored literal would ban it."""
    code = 'REPLACEMENT = "https://host/api/v2/runs/query"'

    assert [literal for literal in LEGACY_ENDPOINT_LITERALS if literal in code] == []
