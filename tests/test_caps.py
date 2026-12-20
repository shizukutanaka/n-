from __future__ import annotations

import json
import os
import subprocess

from nmesh.probe.caps import llamacpp_caps, parse_help

HELP_EXCERPT = """\
-ngl,  --gpu-layers, --n-gpu-layers N    GPU layers
--spec-type none,draft-simple,ngram-simple
                                        prose mentioning --parallel must be ignored
--pooling [on|off|auto]                  pooling
"""


def test_parse_help_keeps_aliases_and_drops_values_and_continuations() -> None:
    flags, version = parse_help(HELP_EXCERPT)
    assert flags == frozenset({"-ngl", "--gpu-layers", "--n-gpu-layers",
                               "--spec-type", "--pooling"})
    assert version is None


def test_caps_cache_hits_and_invalidates_on_size_and_mtime(tmp_path, monkeypatch) -> None:
    binary = tmp_path / "llama-server"
    binary.write_bytes(b"one")
    cache = tmp_path / "caps.json"
    calls: list[list[str]] = []

    def run(command, **kwargs):
        calls.append(command)
        if "--list-devices" in command:
            return subprocess.CompletedProcess(command, 0, "Available devices:\n  (none)\n", "")
        return subprocess.CompletedProcess(command, 0, "-np, --parallel N  slots\nversion 1\n", "")

    monkeypatch.setattr("nmesh.probe.caps.subprocess.run", run)
    first = llamacpp_caps(str(binary), cache)
    second = llamacpp_caps(str(binary), cache)
    assert first == second
    assert len(calls) == 3
    assert first.gpu_devices == ()
    binary.write_bytes(b"two-two")
    llamacpp_caps(str(binary), cache)
    assert len(calls) == 6
    os.utime(binary, ns=(binary.stat().st_atime_ns, binary.stat().st_mtime_ns + 10_000_000))
    llamacpp_caps(str(binary), cache)
    assert len(calls) == 9
    assert cache.exists()


def test_malformed_caps_cache_entry_is_reprobed(tmp_path, monkeypatch) -> None:
    binary = tmp_path / "llama-server"
    binary.write_bytes(b"one")
    cache = tmp_path / "caps.json"
    stat = binary.stat()
    key = f"{binary.resolve()}|{stat.st_size}|{stat.st_mtime_ns}"
    cache.write_text(json.dumps({"entries": {key: {
        "binary": str(binary),
        "version": "cached",
        "flags": "--parallel",
        "gpu_devices": 0,
    }}}), encoding="utf-8")
    calls: list[list[str]] = []

    def run(command, **kwargs):
        calls.append(command)
        if "--list-devices" in command:
            return subprocess.CompletedProcess(command, 0, "Available devices:\n  gpu0\n", "")
        return subprocess.CompletedProcess(command, 0, "--parallel N  slots\n", "")

    monkeypatch.setattr("nmesh.probe.caps.subprocess.run", run)
    caps = llamacpp_caps(str(binary), cache)
    assert caps is not None
    assert caps.flags == frozenset({"--parallel"})
    assert caps.gpu_devices == ("gpu0",)
    assert calls


def test_caps_missing_binary_is_unknown(tmp_path) -> None:
    assert llamacpp_caps(str(tmp_path / "missing"), tmp_path / "caps.json") is None


def test_caps_probe_tolerates_undecodable_output(tmp_path, monkeypatch) -> None:
    import subprocess

    binary = tmp_path / "llama-server"
    binary.write_text("", encoding="utf-8")

    def run(*args, **kwargs):
        raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid")

    monkeypatch.setattr(subprocess, "run", run)
    assert llamacpp_caps(str(binary), tmp_path / "caps.json") is None
