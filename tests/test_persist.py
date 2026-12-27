"""Regression tests for nmesh.persist — unreadable state files warn once."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

from nmesh import persist
from nmesh.artifacts import load_cache as load_artifact_cache


@pytest.mark.parametrize(
    ("value", "minimum", "expected"),
    [
        (True, 0, False),
        (False, 0, False),
        (1.0, 1, False),
        ("1", 1, False),
        (None, 0, False),
        (0, 1, False),
        (1, 1, True),
        (5, 0, True),
        (-1, 0, False),
    ],
)
def test_int_at_least(value: object, minimum: int, expected: bool) -> None:
    assert persist.int_at_least(value, minimum) is expected


def test_unreadable_file_warns_once(tmp_path: Path, capsys) -> None:
    persist._warned.clear()
    bad = tmp_path / "broken.json"
    bad.write_text("{not json", encoding="utf-8")

    assert persist.read_json_file(bad) is None
    assert "broken.json" in capsys.readouterr().err
    persist.read_json_file(bad)
    assert capsys.readouterr().err == ""


def test_missing_file_is_silent(tmp_path: Path, capsys) -> None:
    persist._warned.clear()
    assert persist.read_json_file(tmp_path / "absent.json") is None
    assert capsys.readouterr().err == ""


def test_read_results_cache_corrupt_file_warns(tmp_path: Path, capsys) -> None:
    persist._warned.clear()
    bad = tmp_path / "results-cache.json"
    bad.write_text("{not json", encoding="utf-8")

    assert persist.read_results_cache(bad, lambda value: value) == {}
    assert "results-cache.json" in capsys.readouterr().err


def test_read_results_cache_missing_file_is_silent(tmp_path: Path, capsys) -> None:
    persist._warned.clear()
    assert persist.read_results_cache(
        tmp_path / "absent-results-cache.json", lambda value: value
    ) == {}
    assert capsys.readouterr().err == ""


def test_read_results_cache_parse_overflow_warns(tmp_path: Path, capsys) -> None:
    # A parse callback that overflows on a hand-edited huge integer must
    # degrade to the warned empty cache, not crash the load.
    persist._warned.clear()
    target = tmp_path / "overflow-cache.json"
    target.write_text(
        json.dumps({"results": {"k": 10**400}}), encoding="utf-8"
    )

    def parse(value: object) -> object:
        raise OverflowError("int too large to convert to float")

    assert persist.read_results_cache(target, parse) == {}
    assert "overflow-cache.json" in capsys.readouterr().err


def test_loaders_surface_the_warning(tmp_path: Path, capsys) -> None:
    # A corrupt artifacts.json used to be silently discarded — every recorded
    # GGUF then failed the recorded-size integrity check and was re-downloaded.
    persist._warned.clear()
    bad = tmp_path / "artifacts.json"
    bad.write_text("not json at all", encoding="utf-8")
    assert load_artifact_cache(bad) == {}
    assert "artifacts.json" in capsys.readouterr().err


def test_unreadable_directory_path_warns(tmp_path: Path, capsys) -> None:
    persist._warned.clear()
    assert persist.read_json_file(tmp_path) is None
    assert capsys.readouterr().err != ""


def test_deeply_nested_file_warns_instead_of_recursing(tmp_path: Path, capsys) -> None:
    # json.loads raises RecursionError (a RuntimeError, not ValueError) on
    # nesting past the interpreter limit — it used to escape the catch and
    # crash the caller with a traceback instead of warning once.
    persist._warned.clear()
    bad = tmp_path / "deep.json"
    depth = sys.getrecursionlimit() * 100
    bad.write_text("[" * depth + "]" * depth, encoding="utf-8")
    assert persist.read_json_file(bad) is None
    assert "deep.json" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (True, False),
        (False, False),
        (0, True),
        (1.5, True),
        (-2.0, True),
        (float("nan"), False),
        (float("inf"), False),
        (float("-inf"), False),
        (10**400, False),
        (-(10**400), False),
        ("1", False),
        (None, False),
    ],
)
def test_finite_number(value: object, expected: bool) -> None:
    assert persist.finite_number(value) is expected


@dataclass(frozen=True)
class _Row:
    value: int


def test_write_results_cache_writes_results_atomically(tmp_path):
    target = tmp_path / "nested" / "cache.json"
    persist.write_results_cache(target, {"a": _Row(1), "b": _Row(2)})
    assert json.loads(target.read_text(encoding="utf-8")) == {
        "results": {"a": {"value": 1}, "b": {"value": 2}}
    }
    assert [p.name for p in target.parent.iterdir()] == ["cache.json"]


def test_write_results_cache_removes_staging_file_on_failure(tmp_path, monkeypatch):
    target = tmp_path / "cache.json"

    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr("nmesh.persist.os.replace", fail)
    with pytest.raises(OSError):
        persist.write_results_cache(target, {"a": _Row(1)})
    assert list(tmp_path.iterdir()) == []
