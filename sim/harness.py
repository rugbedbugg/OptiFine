"""Shared runner, hashing, tool-discovery, and provenance utilities for sim/."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Iterable, Sequence

ROOT = Path(__file__).resolve().parents[1]
TIMEOUT_SECONDS = 120
AVRORA_VERSION_RE = re.compile(r"^Avrora \[[^\]]+\].*$", re.MULTILINE)
ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


class ToolDiscoveryError(RuntimeError):
    """A required local tool cannot be located safely."""


class ProvenanceError(ValueError):
    """A retained observation cannot be proved to match its recorded inputs."""


@dataclass(frozen=True)
class ToolPaths:
    compiler: Path
    avr_gcc: Path
    java: Path
    avrora_jar: Path


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def path_for_manifest(path: Path) -> str:
    """Repo-relative when the path lies inside the repository. The unresolved
    absolute path is tried first, so a symlink inside the repository (say
    tools/avrora.jar pointing elsewhere) is recorded by its repository name
    rather than by its target."""
    for candidate in (Path(os.path.abspath(path)), path.resolve()):
        try:
            return candidate.relative_to(ROOT).as_posix()
        except ValueError:
            continue
    return str(path.resolve())


def rel(path: Path) -> str:
    """Repo-relative for paths in the repository, else the absolute path."""
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path.resolve())


def relative(command: Sequence[str]) -> list[str]:
    """A command as recorded: paths inside the repository made repo-relative,
    so a manifest names no machine-specific directory."""
    out = []
    for token in command:
        path = Path(token)
        recorded = path_for_manifest(path) if path.is_absolute() else token
        out.append(recorded if not Path(recorded).is_absolute() else token)
    return out


def tool_arg(path: Path) -> str:
    """A tool path as it appears in a recorded command: repo-relative when the
    tool lives inside the repository (e.g. under tools/)."""
    return relative([str(path)])[0]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def run(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True, **kw)


def first_line(cmd: list[str]) -> str:
    try:
        r = subprocess.run(cmd, text=True, capture_output=True)
        out = (r.stdout or r.stderr).strip().splitlines()
        return out[0] if out else ""
    except OSError as error:
        return f"unavailable: {error}"


def execute(command: Sequence[str]) -> dict[str, Any]:
    """Run an argument array with the fixed experiment timeout, never a shell."""
    try:
        completed = subprocess.run(
            list(command),
            check=False,
            capture_output=True,
            text=True,
            timeout=TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired as error:
        stdout = error.stdout or ""
        stderr = error.stderr or ""
        if isinstance(stdout, bytes):
            stdout = stdout.decode(errors="replace")
        if isinstance(stderr, bytes):
            stderr = stderr.decode(errors="replace")
        return {"returncode": None, "stdout": stdout, "stderr": stderr, "timed_out": True}
    return {
        "returncode": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
        "timed_out": False,
    }


def git_state() -> dict[str, Any]:
    """The source commit a capture ran from, and whether the compiler, model
    or cost-table sources differed from it."""
    head = execute(["git", "-C", str(ROOT), "rev-parse", "HEAD"])["stdout"].strip()
    dirty = execute(["git", "-C", str(ROOT), "status", "--porcelain", "--", "compiler", "models",
                     "cost_table.toml"])["stdout"].strip()
    return {"commit": head, "source_dirty": bool(dirty)}


def write_json(path: Path, content: Any) -> None:
    def serializable(value: Any) -> Any:
        if isinstance(value, dict):
            return {
                key: serializable(item)
                for key, item in value.items()
                if not key.startswith("_")
            }
        if isinstance(value, list):
            return [serializable(item) for item in value]
        return value

    path.write_text(json.dumps(serializable(content), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def strict_json_equal(left: Any, right: Any) -> bool:
    if type(left) is not type(right):
        return False
    if isinstance(left, list):
        return len(left) == len(right) and all(
            strict_json_equal(left_item, right_item)
            for left_item, right_item in zip(left, right)
        )
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            strict_json_equal(left[key], right[key]) for key in left
        )
    return left == right


def _required_path(label: str, requested: str | None, candidates: Iterable[Path]) -> Path:
    choices = [Path(requested)] if requested else list(candidates)
    for candidate in choices:
        if candidate.is_file():
            return Path(os.path.abspath(candidate))
    formatted = ", ".join(str(choice) for choice in choices)
    raise ToolDiscoveryError(f"could not locate {label}; checked: {formatted}")


def compiler_candidates() -> tuple[Path, ...]:
    """Return supported single- and multi-config CMake compiler locations,
    for both the MSVC (`optifine.exe`) and Unix (`optifine`) build layouts."""
    build_dirs = (
        ROOT / "build",
        ROOT / "build" / "Debug",
        ROOT / "build" / "Release",
        ROOT / "build" / "RelWithDebInfo",
        ROOT / "build" / "compiler",
        ROOT / "compiler" / "build",
        ROOT / "compiler" / "build_linux",
        ROOT / "compiler" / "build_linux" / "Debug",
    )
    exe_names = ("optifine.exe", "optifine")
    return tuple(d / name for d in build_dirs for name in exe_names)


def resolve_tools(args: argparse.Namespace) -> ToolPaths:
    # Every candidate list is an explicit CLI argument (checked by
    # _required_path) or environment override first, then a copy under
    # tools/ (what tools/setup_linux.sh installs), then the PATH.
    avr_gcc_candidates = [Path(os.environ["AVR_GCC"])] if "AVR_GCC" in os.environ else []
    avr_gcc_candidates += [ROOT / "tools" / "avr-gcc" / "bin" / "avr-gcc",
                            ROOT / "tools" / "avr-gcc" / "bin" / "avr-gcc.exe"]
    if found := shutil.which("avr-gcc"):
        avr_gcc_candidates.append(Path(found))

    # JDK 8 specifically -- Avrora 1.7.115 references the removed
    # java.lang.Compiler class and crashes with NoClassDefFoundError on
    # JDK 9+ (see sim/run_avrora.sh), so a bundled/known-JDK-8 path must be
    # tried before a bare `java` on PATH, which is very likely a newer JDK.
    java_candidates = [Path(os.environ["JAVA8_BIN"])] if "JAVA8_BIN" in os.environ else []
    java_candidates += sorted(ROOT.glob("tools/jdk8*/bin/java"))
    java_candidates += sorted(ROOT.glob("tools/jdk8*/bin/java.exe"))
    if found := shutil.which("java"):
        java_candidates.append(Path(found))

    avrora_candidates = [Path(os.environ["AVRORA_JAR"])] if "AVRORA_JAR" in os.environ else []
    avrora_candidates.append(ROOT / "tools" / "avrora.jar")

    return ToolPaths(
        compiler=_required_path("OptiFine compiler", args.compiler, compiler_candidates()),
        avr_gcc=_required_path("avr-gcc", args.avr_gcc, avr_gcc_candidates),
        java=_required_path("JDK 8 java", args.java, java_candidates),
        avrora_jar=_required_path("avrora.jar", args.avrora_jar, avrora_candidates),
    )


def tool_record(path: Path, version_command: Sequence[str]) -> dict[str, Any]:
    version = execute(version_command)
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "version_command": list(version_command),
        "version_returncode": version["returncode"],
        "version_stdout": version["stdout"],
        "version_stderr": version["stderr"],
        "version_timed_out": version["timed_out"],
    }


def avrora_version(output: str) -> str | None:
    """Return Avrora's banner after removing its terminal color escapes."""
    match = AVRORA_VERSION_RE.search(ANSI_ESCAPE_RE.sub("", output))
    return None if match is None else match.group(0)


def tool_versions_for(tools: ToolPaths) -> dict[str, Any]:
    """Tool identities as recorded: repo-relative paths where the tool lives in
    the repository, the SHA-256 of each binary, and its version output."""
    records = {
        "compiler": {
            "path": str(tools.compiler),
            "sha256": sha256_file(tools.compiler),
            "version": "identified by executable SHA-256; compiler has no version CLI",
        },
        "avr_gcc": tool_record(tools.avr_gcc, [str(tools.avr_gcc), "--version"]),
        "java": tool_record(tools.java, [str(tools.java), "-version"]),
        "avrora": {"path": str(tools.avrora_jar), "sha256": sha256_file(tools.avrora_jar)},
    }
    for record in records.values():
        record["path"] = tool_arg(Path(record["path"]))
        if "version_command" in record:
            record["version_command"] = relative(record["version_command"])
    return records


def manifest_record_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def same_path(left: str, right: str) -> bool:
    return os.path.normcase(str(Path(left).resolve())) == os.path.normcase(str(Path(right).resolve()))


def _looks_like_path(token: str) -> bool:
    return "/" in token or "\\" in token


def command_identity(command: Sequence[str]) -> list[str]:
    """A command reduced to what is portable across machines.

    A recorded command names files as the recording machine saw them
    (repo-relative, or absolute for tools outside the repository), while the
    expected command is rebuilt here from absolute paths. What carries
    identity is the *shape*: which flags, in which order, naming which files.
    Path-valued arguments therefore compare by basename, for either separator
    style. Flags and literal values (counts, policies, prescalers) still
    compare verbatim -- nothing about the experiment's identity is relaxed,
    only the machine it happened to run on.
    """
    reduced: list[str] = []
    for token in command:
        if _looks_like_path(token):
            reduced.append(PureWindowsPath(token).name if "\\" in token else PurePosixPath(token).name)
        else:
            reduced.append(token)
    return reduced


def require_command_identity(recorded: Any, expected: Sequence[str], label: str) -> None:
    if not isinstance(recorded, list) or command_identity(recorded) != command_identity(expected):
        raise ProvenanceError(f"retained {label} command differs from observation identity")


def describe_tool_environment(manifest: dict[str, Any]) -> list[tuple[str, str]]:
    """Report, per tool, whether this machine holds the byte-identical binary.

    Deliberately a report rather than a gate.  ``reproduce-retained`` reads
    retained assembly and Avrora output and recomputes hashes over them; it
    never invokes the compiler, the assembler or the simulator, so requiring
    those binaries to be byte-identical would refuse a perfectly sound
    reproduction for a reason that has no bearing on it -- and would pin the
    canonical result to a single machine.  ``run-new`` and ``supplemental`` do
    run the tools, and record the hashes of whichever ones they actually used.
    """
    rows: list[tuple[str, str]] = []
    for label, record in sorted(manifest.get("tools", {}).items()):
        path = manifest_record_path(record["path"])
        if not path.is_file():
            rows.append((label, "not present on this machine"))
        elif sha256_file(path) != record.get("sha256"):
            rows.append((label, "present but differs from the recorded binary"))
        else:
            rows.append((label, "byte-identical to the recorded binary"))
    return rows
