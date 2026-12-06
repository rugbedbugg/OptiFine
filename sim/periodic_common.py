"""Shared periodic-experiment primitives used by run_periodic_ml and run_periodic_dsp."""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from typing import Any

from compare_periodic import CSV_COLUMNS, TERMINAL_EVIDENCE
from harness import (
    ROOT,
    ProvenanceError,
    ToolPaths,
    avrora_version,
    execute,
    path_for_manifest,
    sha256_text,
    tool_arg,
)
from parse_report import EnergyReport, parse_avrora_energy_output

PRIMARY_COUNT = 4
SUPPLEMENTAL_COUNT = 5
DIVISORS = (8, 32, 128, 1024)
POLICIES = ("active", "powersave")
BODY_BEGIN = "; BODY BEGIN"
BODY_END = "; BODY END"
PREDICTED_INFERENCE_CYCLES_RE = re.compile(
    r"periodic per-inference predicted compute cost: (\d+) cycles"
)
TIMER0_PERIOD_CYCLES_PER_DIVISOR = 256


class BodyMismatchError(ValueError):
    """A matched pair's compute bodies are not byte-for-byte identical."""


@dataclass(frozen=True)
class RunSpec:
    divisor: int
    compute_path: str
    policy: str
    inference_count: int = PRIMARY_COUNT

    @property
    def stem(self) -> str:
        suffix = "" if self.inference_count == PRIMARY_COUNT else f"_n{self.inference_count}"
        return f"p{self.divisor}_{self.compute_path}_{self.policy}{suffix}"


def body_sha256(assembly: str) -> str:
    """Hash exactly the assembly text strictly between the established markers."""
    begin = assembly.find(BODY_BEGIN)
    end = assembly.find(BODY_END)
    if begin < 0 or end < 0 or end <= begin:
        raise ValueError("assembly is missing ordered BODY markers")
    body_start = begin + len(BODY_BEGIN)
    if body_start < len(assembly) and assembly[body_start:body_start + 2] == "\r\n":
        body_start += 2
    elif body_start < len(assembly) and assembly[body_start] == "\n":
        body_start += 1
    return sha256_text(assembly[body_start:end])


def normalized_count_assembly(assembly: str, inference_count: int) -> str:
    """Replace exactly the requested count literal, and nothing else."""
    count_instruction = re.compile(
        rf"(?m)^(\s*cpi\s+r16,\s*){re.escape(str(inference_count))}(\s*)$"
    )
    matches = list(count_instruction.finditer(assembly))
    if len(matches) != 1:
        raise ProvenanceError(
            f"assembly must contain exactly one cpi r16, {inference_count} count literal"
        )
    return count_instruction.sub(lambda match: f"{match.group(1)}<COUNT>{match.group(2)}", assembly)


def normalized_count_assembly_sha256(assembly: str, inference_count: int) -> str:
    return sha256_text(normalized_count_assembly(assembly, inference_count))


def require_count_normalized_assembly_identity(count_n_assembly: str, count_n: int,
                                               count_n1_assembly: str, count_n1: int) -> str:
    """Require N/N+1 programs to differ only in their requested count literal."""
    count_n_hash = normalized_count_assembly_sha256(count_n_assembly, count_n)
    count_n1_hash = normalized_count_assembly_sha256(count_n1_assembly, count_n1)
    if count_n_hash != count_n1_hash:
        raise ProvenanceError(
            "normalized full assembly hashes differ outside the requested count literal"
        )
    return count_n_hash


def require_matched_body_hashes(active_assembly: str, powersave_assembly: str) -> str:
    active_hash = body_sha256(active_assembly)
    powersave_hash = body_sha256(powersave_assembly)
    if active_hash != powersave_hash:
        raise BodyMismatchError(
            f"matched classifier body hashes differ: active={active_hash} powersave={powersave_hash}"
        )
    return active_hash


def static_deadline_evidence(spec: RunSpec, compiler_stderr: str) -> dict[str, Any]:
    """Return compiler-side schedulability evidence, never terminal runtime state."""
    predicted_match = PREDICTED_INFERENCE_CYCLES_RE.search(compiler_stderr)
    if predicted_match is None:
        raise ValueError("compiler stderr lacks periodic per-inference cycle metadata")
    predicted_inference_cycles = int(predicted_match.group(1))
    timer_period_cycles = TIMER0_PERIOD_CYCLES_PER_DIVISOR * spec.divisor
    return {
        "source": "static compiler schedule analysis; not Avrora SRAM readback",
        "predicted_body_cycles": predicted_inference_cycles,
        "timer_period_cycles": timer_period_cycles,
        "rejected": predicted_inference_cycles >= timer_period_cycles,
    }


def compiler_metadata(spec: RunSpec, assembly: str, output: list[int],
                      compiler_stderr: str) -> tuple[dict[str, Any], dict[str, Any]]:
    body_hash = body_sha256(assembly)
    count_instruction = f"cpi r16, {spec.inference_count}"
    metadata_markers = {
        "completed_count": "; META completed_count_addr=",
        "overrun": "; META overrun_addr=",
        "output": "; META output_addr=",
    }
    checks = {
        "count_limit_instruction_present": count_instruction in assembly,
        "terminal_metadata_markers_present": {
            key: marker in assembly for key, marker in metadata_markers.items()
        },
    }
    if not checks["count_limit_instruction_present"] or not all(
        checks["terminal_metadata_markers_present"].values()
    ):
        raise ValueError("compiler output lacks periodic terminal metadata")
    static_evidence = static_deadline_evidence(spec, compiler_stderr)
    metadata = {
        "policy": spec.policy,
        "prescaler": spec.divisor,
        "compute_path": spec.compute_path,
        "inference_count": spec.inference_count,
        "body_sha256": body_hash,
        # These are compiler/run declarations derived from the emitted count
        # stop condition, not an observation of terminal SRAM. Static
        # infeasibility is kept in static_deadline_evidence() instead.
        "completed_count": spec.inference_count,
        "overrun": False,
        "output": output,
        "terminal_evidence": TERMINAL_EVIDENCE,
    }
    evidence = {
        "source": TERMINAL_EVIDENCE,
        "completed_count": f"--periodic-count {spec.inference_count} plus emitted {count_instruction}; not an Avrora SRAM readback",
        "overrun": "compiler/run terminal metadata declaration; static deadline classification is recorded separately; no simulator memory readback",
        "output": "models/tiny_classifier_golden_output.txt for the model/input supplied to the compiler",
        "predicted_inference_cycles": static_evidence["predicted_body_cycles"],
        "timer_period_cycles": static_evidence["timer_period_cycles"],
        "structural_checks": checks,
    }
    return metadata, evidence


def report_dict(report: EnergyReport) -> dict[str, Any]:
    return {
        "total_cycles": report.total_cycles,
        "total_nj": report.total_nj,
        "component_nj": report.component_nj,
        "cpu_states": {
            state: {"nj": energy, "cycles": cycles}
            for state, (energy, cycles) in report.cpu_states.items()
        },
    }


def state_cycles(report: EnergyReport | None, state: str) -> int | None:
    if report is None:
        return None
    for name, (_, cycles) in report.cpu_states.items():
        if name.replace("-", " ").casefold() == state.casefold():
            return cycles
    return 0


def render_primary_tables(pairs: list[dict[str, Any]]) -> tuple[str, str]:
    columns = ("compute_path",) + CSV_COLUMNS + ("status", "rejection_reason")
    csv_output = StringIO()
    writer = csv.writer(csv_output, lineterminator="\n")
    writer.writerow(columns)
    markdown_rows: list[list[object]] = []
    for pair in pairs:
        row = pair.get("comparison")
        values: list[object] = [pair["compute_path"]]
        if row is None:
            values.extend([pair["divisor"]] + [""] * (len(CSV_COLUMNS) - 1))
        else:
            values.extend(row.values())
        values.extend([pair["status"], pair.get("rejection_reason", "")])
        writer.writerow(values)
        markdown_rows.append(values)
    header = "| " + " | ".join(columns) + " |\n"
    divider = "| " + " | ".join("---" for _ in columns) + " |\n"
    body = "".join("| " + " | ".join(str(value) for value in row) + " |\n" for row in markdown_rows)
    return csv_output.getvalue(), header + divider + body


def write_primary_tables(output_dir: Path, pairs: list[dict[str, Any]]) -> dict[str, str]:
    csv_text, markdown_text = render_primary_tables(pairs)
    primary_csv = output_dir / "primary.csv"
    primary_md = output_dir / "primary.md"
    primary_csv.write_text(csv_text, encoding="utf-8")
    primary_md.write_text(markdown_text, encoding="utf-8")
    return {"primary_csv": path_for_manifest(primary_csv), "primary_markdown": path_for_manifest(primary_md)}


def render_two_by_two_tables(entries: list[dict[str, Any]]) -> tuple[str, str]:
    columns = (
        "prescaler", "compute_path", "policy", "count", "total_nj", "total_cycles",
        "active_cycles", "power_save_cycles", "status", "rejection_reason",
    )
    rows: list[list[object]] = []
    for entry in entries:
        report = entry.get("_report")
        rows.append([
            entry["divisor"], entry["compute_path"], entry["policy"], entry["expected_count"],
            None if report is None else report.total_nj,
            None if report is None else report.total_cycles,
            state_cycles(report, "Active"), state_cycles(report, "Power Save"),
            entry["status"], entry.get("rejection_reason", "") if entry["status"] == "rejected" else "",
        ])
    csv_output = StringIO()
    writer = csv.writer(csv_output, lineterminator="\n")
    writer.writerow(columns)
    writer.writerows(rows)
    markdown = "| " + " | ".join(columns) + " |\n"
    markdown += "| " + " | ".join("---" for _ in columns) + " |\n"
    markdown += "".join("| " + " | ".join(str(value) for value in row) + " |\n" for row in rows)
    return csv_output.getvalue(), markdown


def write_two_by_two_tables(output_dir: Path, entries: list[dict[str, Any]]) -> dict[str, str]:
    csv_text, markdown_text = render_two_by_two_tables(entries)
    table_csv = output_dir / "two_by_two.csv"
    table_md = output_dir / "two_by_two.md"
    table_csv.write_text(csv_text, encoding="utf-8")
    table_md.write_text(markdown_text, encoding="utf-8")
    return {"two_by_two_csv": path_for_manifest(table_csv), "two_by_two_markdown": path_for_manifest(table_md)}


def run_avrora(entry: dict[str, Any], output_dir: Path, tools: ToolPaths,
               manifest_tools: dict[str, Any]) -> None:
    """Assemble and simulate one compiled run, from the repository root and on
    repo-relative paths, so Avrora's own "Loading ..." line names no local
    directory. Records the hashes the reproduction later checks."""
    if entry["status"] != "compiled":
        return
    assembly = path_for_manifest(output_dir / f"{entry['id']}.S")
    elf = path_for_manifest(output_dir / f"{entry['id']}.elf")
    avrora_output = output_dir / f"{entry['id']}.avrora.txt"
    assemble_cmd = [tool_arg(tools.avr_gcc), "-mmcu=atmega128", "-nostartfiles", "-o", elf, assembly]
    entry["command"]["avr_gcc"] = assemble_cmd
    assembly_result = execute(assemble_cmd)
    entry["avr_gcc_returncode"] = assembly_result["returncode"]
    entry["avr_gcc_stderr"] = assembly_result["stderr"]
    if assembly_result["returncode"] != 0 or assembly_result["timed_out"]:
        entry["status"] = "rejected"
        entry["rejection_reason"] = "avr-gcc assembly failed"
        return
    avrora_cmd = [tool_arg(tools.java), "-jar", tool_arg(tools.avrora_jar), "-monitors=energy",
                  "-mcu=atmega128", elf]
    entry["command"]["avrora"] = avrora_cmd
    avrora_result = execute(avrora_cmd)
    avrora_output.write_text(avrora_result["stdout"], encoding="utf-8")
    entry["avrora_returncode"] = avrora_result["returncode"]
    entry["avrora_stderr"] = avrora_result["stderr"]
    if version := avrora_version(avrora_result["stdout"]):
        manifest_tools["avrora"]["version"] = version
    if avrora_result["returncode"] != 0 or avrora_result["timed_out"]:
        entry["status"] = "rejected"
        entry["rejection_reason"] = "Avrora did not terminate successfully"
        return
    try:
        report = parse_avrora_energy_output(avrora_result["stdout"])
    except ValueError as error:
        entry["status"] = "rejected"
        entry["rejection_reason"] = f"could not parse Avrora report: {error}"
        return
    assembly_text = (ROOT / assembly).read_text(encoding="utf-8")
    entry["artifact_provenance"] = {
        "full_assembly_sha256": sha256_text(assembly_text),
        "count_normalized_assembly_sha256": normalized_count_assembly_sha256(
            assembly_text, entry["expected_count"]),
        "avrora_output_sha256": sha256_text(avrora_output.read_text(encoding="utf-8")),
    }
    entry["parsed_report"] = report_dict(report)
    entry["_report"] = report
    entry["status"] = "reported"
