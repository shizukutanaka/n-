from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from nmesh.paths import nmesh_home


@dataclass(frozen=True)
class BackendCaps:
    binary: str
    version: str | None
    flags: frozenset[str]
    gpu_devices: tuple[str, ...] | None = None


def parse_help(text: str) -> tuple[frozenset[str], str | None]:
    flags: set[str] = set()
    version: str | None = None
    for line in text.splitlines():
        if not line or line[0].isspace():
            continue
        if "argument has been removed" in line.lower():
            continue
        parts = line.split()
        if not parts or not parts[0].startswith("-"):
            continue
        for index, token in enumerate(parts):
            if not token.startswith("-") or (index > 0 and not parts[index - 1].endswith(",")):
                break
            flag = token.rstrip(",")
            if flag != "-----":
                flags.add(flag)
    for line in text.splitlines():
        match = re.search(r"\bversion\b\s*[:=]?\s*(\S+)", line, re.IGNORECASE)
        if match and not line.lstrip().startswith("-"):
            version = line.strip()
            break
    return frozenset(flags), version


def parse_devices(text: str) -> tuple[str, ...] | None:
    """Parse llama.cpp's --list-devices output.

    None means the output did not identify the device-list protocol; an empty
    tuple is an explicit report that the binary has no GPU devices.
    """
    lines = text.splitlines()
    marker = next(
        (index for index, line in enumerate(lines)
         if line.strip().lower().startswith("available devices")),
        None,
    )
    if marker is None:
        return None
    devices = tuple(
        line.strip()
        for line in lines[marker + 1:]
        if line.strip() and line.strip().lower() not in {"(none)", "none"}
    )
    return devices


def _resolve_binary(binary: str) -> Path | None:
    candidate = Path(binary)
    if candidate.exists():
        return candidate.resolve()
    located = shutil.which(binary)
    return Path(located).resolve() if located else None


def _cache_key(path: Path) -> str:
    stat = path.stat()
    return f"{path}|{stat.st_size}|{stat.st_mtime_ns}"


def _write_cache(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(temporary, path)
    except OSError:
        try:
            temporary.unlink()
        except OSError:
            pass
        raise


def _invoke(binary: Path, flag: str) -> subprocess.CompletedProcess[str] | None:
    """Run ``binary flag`` for its text output; a binary that cannot be
    started, times out, or prints undecodable bytes yields ``None``."""
    try:
        return subprocess.run(
            [str(binary), flag],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError, UnicodeDecodeError):
        return None


def llamacpp_caps(
    binary: str = "llama-server", cache_path: Path | None = None
) -> BackendCaps | None:
    resolved = _resolve_binary(binary)
    if resolved is None:
        return None
    try:
        key = _cache_key(resolved)
    except OSError:
        return None
    target = cache_path or (nmesh_home() / "caps.json")
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
        cached = payload.get("entries", {}).get(key)
        if isinstance(cached, dict):
            binary_value = cached["binary"]
            version_value = cached.get("version")
            flags_value = cached.get("flags")
            devices_value = cached.get("gpu_devices")
            if not isinstance(binary_value, str):
                raise TypeError("cached caps binary must be a string")
            if version_value is not None and not isinstance(version_value, str):
                raise TypeError("cached caps version must be a string or null")
            if not isinstance(flags_value, list) or not all(
                isinstance(flag, str) for flag in flags_value
            ):
                raise TypeError("cached caps flags must be a list of strings")
            if devices_value is not None and (
                not isinstance(devices_value, list)
                or not all(isinstance(device, str) for device in devices_value)
            ):
                raise TypeError("cached caps gpu_devices must be a list or null")
            return BackendCaps(
                binary_value,
                version_value,
                frozenset(flags_value),
                tuple(devices_value) if devices_value is not None else None,
            )
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
        pass
    result = _invoke(resolved, "--help")
    if result is None:
        return None
    flags, help_version = parse_help(
        (result.stdout or "") + "\n" + (result.stderr or "")
    )
    if not flags:
        return None
    version: str | None = help_version
    gpu_devices: tuple[str, ...] | None = None
    version_result = _invoke(resolved, "--version")
    if version_result is not None:
        version_text = (version_result.stdout or version_result.stderr or "").strip()
        if version_text:
            version = version_text.splitlines()[0]
    devices_result = _invoke(resolved, "--list-devices")
    if devices_result is not None and devices_result.returncode == 0:
        gpu_devices = parse_devices(
            (devices_result.stdout or "") + "\n" + (devices_result.stderr or "")
        )
    caps = BackendCaps(str(resolved), version, flags, gpu_devices)
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            payload = {}
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        payload = {}
    entries = payload.setdefault("entries", {})
    if isinstance(entries, dict):
        entries[key] = {
            "binary": caps.binary,
            "version": caps.version,
            "flags": sorted(caps.flags),
            "gpu_devices": list(caps.gpu_devices) if caps.gpu_devices is not None else None,
        }
        try:
            _write_cache(target, payload)
        except OSError:
            pass
    return caps
