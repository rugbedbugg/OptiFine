"""Periodic power-aware scheduling of the ML classifier: busy-wait versus Power-save.

Sweeps the four Timer0 prescalers x the naive/optimized compute paths x the
two wait policies, at inference counts 4 and 5, and compares each matched
busy-wait/Power-save pair by its steady-state increment ``E(5) - E(4)``
(``compare_periodic.compare_steady_state_reports``).

The runner treats Avrora as an energy-report source only. The compiler
invocation and the golden output file provide the output/count/overrun
metadata; no simulated SRAM is read back.

Modes:
  reproduce-retained  (default) revalidate ``sim/fixtures/periodic_ml`` from its
                      raw files. Starts no tool, writes no file.
  run-new             run the 32-run sweep with the current toolchain into a
                      fresh ``--output-dir``; refuses one that holds a manifest.

Avrora 1.7.115 needs JDK 8; ``tools/setup_linux.sh`` installs one under
``tools/``, where it is found automatically.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Iterable, Sequence

from compare_periodic import (
    CSV_COLUMNS,
    TERMINAL_EVIDENCE,
    ComparisonError,
    compare_steady_state_reports,
)
from harness import (
    ROOT,
    TIMEOUT_SECONDS,
    ProvenanceError,
    ToolDiscoveryError,
    ToolPaths,
    describe_tool_environment,
    execute,
    git_state,
    manifest_record_path,
    path_for_manifest,
    require_command_identity,
    resolve_tools,
    same_path,
    sha256_file,
    sha256_text,
    strict_json_equal,
    tool_arg,
    tool_versions_for,
    utc_now,
    write_json,
)
from parse_report import EnergyReport, parse_avrora_energy_output
from periodic_common import (
    DIVISORS,
    POLICIES,
    PRIMARY_COUNT,
    SUPPLEMENTAL_COUNT,
    RunSpec,
    body_sha256,
    compiler_metadata,
    normalized_count_assembly_sha256,
    render_primary_tables,
    render_two_by_two_tables,
    report_dict,
    require_count_normalized_assembly_identity,
    run_avrora,
    static_deadline_evidence,
    write_primary_tables,
    write_two_by_two_tables,
)

EXPECTED_OUTPUT = [0, -3, 18, 27]
COMPUTE_PATHS = ("naive", "optimized")
SCHEMA = "periodic-ml-steady-state-v1"
CANONICAL = ROOT / "sim" / "fixtures" / "periodic_ml"
MODEL = "models/tiny_classifier.onnx"
GOLDEN_INPUT = "models/tiny_classifier_golden_input.txt"
GOLDEN_OUTPUT = "models/tiny_classifier_golden_output.txt"
COST_TABLE = "cost_table.toml"


def build_specs(divisors: Iterable[int], compute_paths: Iterable[str],
                inference_count: int = PRIMARY_COUNT) -> list[RunSpec]:
    return [
        RunSpec(divisor, compute_path, policy, inference_count)
        for divisor in divisors
        for compute_path in compute_paths
        for policy in POLICIES
    ]


def compiler_command(spec: RunSpec, compiler: str, model: Path, cost_table: Path,
                     golden_input: Path, assembly: Path) -> list[str]:
    command = [
        compiler,
        str(model),
        "--cost-table", str(cost_table),
        "--out", str(assembly),
        "--input", str(golden_input),
        "--periodic-count", str(spec.inference_count),
        "--wait-policy", spec.policy,
        "--timer-prescaler", str(spec.divisor),
    ]
    if spec.compute_path == "optimized":
        command.append("--optimized")
    return command


def expected_output_from_fixture(path: Path) -> list[int]:
    values = [
        int(token)
        for line in path.read_text(encoding="utf-8").splitlines()
        if not line.lstrip().startswith("#")
        for token in line.split()
    ]
    if values != EXPECTED_OUTPUT:
        raise ValueError(f"golden output fixture must be {EXPECTED_OUTPUT}, got {values}")
    return values


def input_records(model: Path, golden_input: Path, golden_output: Path,
                  cost_table: Path) -> dict[str, dict[str, str]]:
    return {
        "model": {"path": path_for_manifest(model), "sha256": sha256_file(model)},
        "input": {"path": path_for_manifest(golden_input), "sha256": sha256_file(golden_input)},
        "golden_output": {"path": path_for_manifest(golden_output), "sha256": sha256_file(golden_output)},
        "cost_table": {"path": path_for_manifest(cost_table), "sha256": sha256_file(cost_table)},
    }


def input_hashes(inputs: dict[str, dict[str, str]]) -> dict[str, str]:
    return {label: record["sha256"] for label, record in inputs.items()}


def _require_recorded_tool_identity(recorded: dict[str, Any], expected: dict[str, Any], label: str) -> None:
    if not isinstance(recorded, dict) or "path" not in recorded or "sha256" not in recorded:
        raise ProvenanceError(f"retained {label} tool identity is incomplete")
    if not same_path(recorded["path"], expected["path"]):
        raise ProvenanceError(f"retained {label} tool path differs")
    if recorded["sha256"] != expected["sha256"]:
        raise ProvenanceError(f"retained {label} tool hash differs")


def validate_recorded_provenance(spec: RunSpec, entry: dict[str, Any],
                                 inputs: dict[str, dict[str, str]],
                                 tools: dict[str, Any], target: str,
                                 expected_output: list[int] | None = None) -> None:
    """Validate retained declared provenance without rewriting any field."""
    if target != "atmega128":
        raise ProvenanceError("retained target must be atmega128")
    expected_output = EXPECTED_OUTPUT if expected_output is None else expected_output
    for field, expected in (
        ("id", spec.stem), ("run_set", "primary" if spec.inference_count == PRIMARY_COUNT else "supplemental"),
        ("divisor", spec.divisor), ("prescaler", spec.divisor),
        ("compute_path", spec.compute_path), ("policy", spec.policy),
        ("expected_count", spec.inference_count),
    ):
        if entry.get(field) != expected:
            raise ProvenanceError(f"retained {field} differs from requested observation identity")
    recorded_hashes = entry.get("input_hashes")
    if not isinstance(recorded_hashes, dict):
        raise ProvenanceError("retained input hashes are missing")
    for label, record in inputs.items():
        if recorded_hashes.get(label) != record["sha256"]:
            raise ProvenanceError(f"retained {label} hash differs")
    recorded_tools = entry.get("tool_versions")
    if not isinstance(recorded_tools, dict):
        raise ProvenanceError("retained tool identities are missing")
    for label in ("compiler", "avr_gcc", "java", "avrora"):
        _require_recorded_tool_identity(recorded_tools.get(label), tools[label], label)
    metadata = entry.get("metadata")
    if not isinstance(metadata, dict):
        raise ProvenanceError("retained metadata is missing")
    for field, expected in (
        ("policy", spec.policy), ("prescaler", spec.divisor),
        ("compute_path", spec.compute_path), ("inference_count", spec.inference_count),
        ("completed_count", spec.inference_count), ("overrun", False),
        ("output", expected_output), ("terminal_evidence", TERMINAL_EVIDENCE),
    ):
        if not strict_json_equal(metadata.get(field), expected):
            raise ProvenanceError(f"retained metadata {field} differs")
    if entry.get("body_sha256") != metadata.get("body_sha256"):
        raise ProvenanceError("retained BODY hash fields differ")
    paths = entry.get("paths")
    commands = entry.get("command")
    if not isinstance(paths, dict) or not isinstance(commands, dict):
        raise ProvenanceError("retained paths or command records are missing")
    compiler_expected = compiler_command(
        spec,
        tools["compiler"]["path"],
        manifest_record_path(inputs["model"]["path"]),
        manifest_record_path(inputs["cost_table"]["path"]),
        manifest_record_path(inputs["input"]["path"]),
        manifest_record_path(paths["assembly"]),
    )
    require_command_identity(commands.get("compiler"), compiler_expected, "compiler")
    assembler_expected = [
        tools["avr_gcc"]["path"], "-mmcu=atmega128", "-nostartfiles", "-o",
        str(manifest_record_path(paths["elf"])), str(manifest_record_path(paths["assembly"])),
    ]
    require_command_identity(commands.get("avr_gcc"), assembler_expected, "avr-gcc")
    avrora_expected = [
        tools["java"]["path"], "-jar", tools["avrora"]["path"], "-monitors=energy",
        "-mcu=atmega128", str(manifest_record_path(paths["elf"])),
    ]
    require_command_identity(commands.get("avrora"), avrora_expected, "Avrora")


def observation_artifact_paths(output_dir: Path, entry: dict[str, Any]) -> tuple[Path, Path]:
    paths = entry["paths"]
    assembly = output_dir / Path(paths["assembly"]).name
    avrora_output = output_dir / Path(paths["avrora_output"]).name
    if not assembly.is_file() or not avrora_output.is_file():
        raise ProvenanceError(f"retained raw artifacts are missing for {entry['id']}")
    return assembly, avrora_output


def validate_observation_artifacts(spec: RunSpec, entry: dict[str, Any], output_dir: Path) -> tuple[str, EnergyReport]:
    """Validate raw assembly/report hashes and parsed fields against the manifest."""
    assembly_path, avrora_path = observation_artifact_paths(output_dir, entry)
    assembly = assembly_path.read_text(encoding="utf-8")
    raw_report = avrora_path.read_text(encoding="utf-8")
    artifact = entry.get("artifact_provenance")
    if not isinstance(artifact, dict):
        raise ProvenanceError("retained artifact provenance is missing")
    expected = {
        "full_assembly_sha256": sha256_text(assembly),
        "count_normalized_assembly_sha256": normalized_count_assembly_sha256(assembly, spec.inference_count),
        "avrora_output_sha256": sha256_text(raw_report),
    }
    for field, value in expected.items():
        if artifact.get(field) != value:
            raise ProvenanceError(f"retained {field} differs from raw artifact")
    if entry["body_sha256"] != body_sha256(assembly):
        raise ProvenanceError("retained BODY hash differs from raw assembly")
    report = parse_avrora_energy_output(raw_report)
    if not strict_json_equal(entry.get("parsed_report"), report_dict(report)):
        raise ProvenanceError("retained parsed report differs from raw Avrora output")
    return assembly, report


def validate_recorded_inputs(manifest: dict[str, Any]) -> None:
    """Check the target and every recorded experimental input, starting no tool.

    These are the files a reproduction actually consumes -- the model, the
    golden input and output, the cost table -- so a mismatch here means the
    experiment's *data* changed underneath the retained artifacts and nothing
    downstream can be trusted.  This gate is mandatory in every mode.
    """
    if manifest.get("target") != "atmega128":
        raise ProvenanceError("manifest target must be atmega128")
    for label, record in manifest.get("inputs", {}).items():
        path = manifest_record_path(record["path"])
        if not path.is_file() or sha256_file(path) != record.get("sha256"):
            raise ProvenanceError(f"recorded {label} hash does not match current file")


def compile_entry(spec: RunSpec, output_dir: Path, tools: ToolPaths, model: Path,
                  cost_table: Path, golden_input: Path, output: list[int],
                  tool_versions: dict[str, Any], hashes: dict[str, str],
                  run_set: str) -> dict[str, Any]:
    """Compile one run. Every recorded path is repo-relative (the caller runs
    from the repository root), so the manifest names no local directory."""
    assembly = output_dir / f"{spec.stem}.S"
    elf = output_dir / f"{spec.stem}.elf"
    avrora_output = output_dir / f"{spec.stem}.avrora.txt"
    compiler_cmd = compiler_command(
        spec, tool_arg(tools.compiler), Path(path_for_manifest(model)), Path(path_for_manifest(cost_table)),
        Path(path_for_manifest(golden_input)), Path(path_for_manifest(assembly)),
    )
    entry: dict[str, Any] = {
        "id": spec.stem,
        "run_set": run_set,
        "timestamp": utc_now(),
        "divisor": spec.divisor,
        "prescaler": spec.divisor,
        "compute_path": spec.compute_path,
        "policy": spec.policy,
        "expected_count": spec.inference_count,
        "paths": {
            "assembly": path_for_manifest(assembly),
            "elf": path_for_manifest(elf),
            "avrora_output": path_for_manifest(avrora_output),
        },
        "command": {"compiler": compiler_cmd},
        "compiler_stderr": "",
        "input_hashes": hashes,
        "tool_versions": tool_versions,
        "status": "pending",
    }
    compiler_result = execute(compiler_cmd)
    entry["compiler_returncode"] = compiler_result["returncode"]
    entry["compiler_stderr"] = compiler_result["stderr"]
    if compiler_result["returncode"] != 0 or compiler_result["timed_out"] or not assembly.is_file():
        entry["status"] = "rejected"
        entry["rejection_reason"] = "compiler did not produce assembly"
        return entry
    assembly_text = assembly.read_text(encoding="utf-8")
    try:
        metadata, evidence = compiler_metadata(spec, assembly_text, output, compiler_result["stderr"])
    except ValueError as error:
        entry["status"] = "rejected"
        entry["rejection_reason"] = str(error)
        return entry
    entry.update({
        "body_sha256": metadata["body_sha256"],
        "metadata": metadata,
        "metadata_evidence": evidence,
        "static_deadline_evidence": static_deadline_evidence(spec, compiler_result["stderr"]),
        "status": "compiled",
        "_assembly": assembly_text,
    })
    return entry


def _entry_map(entries: Iterable[dict[str, Any]]) -> dict[tuple[int, str, str, int], dict[str, Any]]:
    return {
        (entry["divisor"], entry["compute_path"], entry["policy"], entry["expected_count"]): entry
        for entry in entries
    }


def mark_rejected(entries: Iterable[dict[str, Any]], reason: str) -> None:
    for entry in entries:
        entry["status"] = "rejected"
        entry["rejection_reason"] = reason


def rehydrate_recorded_observation(spec: RunSpec, entry: dict[str, Any], output_dir: Path,
                                   manifest: dict[str, Any]) -> dict[str, Any]:
    """Validate and rehydrate one stored observation without replacing provenance."""
    validate_recorded_provenance(
        spec, entry, manifest["inputs"], manifest["tools"], manifest["target"],
        manifest["expected_output"],
    )
    assembly, report = validate_observation_artifacts(spec, entry, output_dir)
    entry["_assembly"] = assembly
    entry["_report"] = report
    entry["status"] = "reported"
    entry.pop("rejection_reason", None)
    return entry


def evaluate_steady_state_pairs(manifest: dict[str, Any], entries: list[dict[str, Any]],
                                divisors: Iterable[int], compute_paths: Iterable[str]) -> None:
    """Perform all four-observation identity checks before energy calculations."""
    observations = _entry_map(entries)
    pairs: list[dict[str, Any]] = []
    for divisor in divisors:
        for compute_path in compute_paths:
            active_n = observations[(divisor, compute_path, "active", PRIMARY_COUNT)]
            active_n1 = observations[(divisor, compute_path, "active", SUPPLEMENTAL_COUNT)]
            powersave_n = observations[(divisor, compute_path, "powersave", PRIMARY_COUNT)]
            powersave_n1 = observations[(divisor, compute_path, "powersave", SUPPLEMENTAL_COUNT)]
            matched = [active_n, active_n1, powersave_n, powersave_n1]
            pair: dict[str, Any] = {
                "divisor": divisor,
                "compute_path": compute_path,
                "counts": [PRIMARY_COUNT, SUPPLEMENTAL_COUNT],
                "status": "rejected",
            }
            try:
                pair["active_count_normalized_assembly_sha256"] = require_count_normalized_assembly_identity(
                    active_n["_assembly"], PRIMARY_COUNT, active_n1["_assembly"], SUPPLEMENTAL_COUNT
                )
                pair["powersave_count_normalized_assembly_sha256"] = require_count_normalized_assembly_identity(
                    powersave_n["_assembly"], PRIMARY_COUNT, powersave_n1["_assembly"], SUPPLEMENTAL_COUNT
                )
                for field in ("input_hashes", "tool_versions"):
                    if any(not strict_json_equal(entry[field], matched[0][field]) for entry in matched[1:]):
                        raise ProvenanceError(f"four observations have unequal {field}")
                body_hashes = {entry["body_sha256"] for entry in matched}
                if len(body_hashes) != 1:
                    raise ProvenanceError("four matched active/Power-save N/N+1 BODY hashes differ")
                pair["body_sha256"] = body_hashes.pop()
            except ProvenanceError as error:
                pair["rejection_reason"] = str(error)
                mark_rejected(matched, pair["rejection_reason"])
                pairs.append(pair)
                continue
            if divisor == 8:
                assessment = active_n["static_deadline_evidence"]
                if not assessment["rejected"]:
                    raise ProvenanceError("p8 must retain its static deadline rejection")
                reason = (
                    f"static deadline rejection: compiler predicted BODY cycles "
                    f"{assessment['predicted_body_cycles']} exceed the 2048-cycle Timer0 overflow interval; "
                    "no Avrora SRAM readback is claimed"
                )
                pair["status"] = "rejected"
                pair["rejection_reason"] = reason
                pair["static_deadline_evidence"] = assessment
                mark_rejected(matched, reason)
                pairs.append(pair)
                continue
            try:
                comparison = compare_steady_state_reports(
                    active_n["_report"], active_n["metadata"],
                    active_n1["_report"], active_n1["metadata"],
                    powersave_n["_report"], powersave_n["metadata"],
                    powersave_n1["_report"], powersave_n1["metadata"],
                )
            except ComparisonError as error:
                pair["rejection_reason"] = str(error)
                mark_rejected(matched, str(error))
            else:
                pair["status"] = "accepted"
                pair["comparison"] = comparison
                pair["comparison_method"] = "steady-state N+1 minus N deltas"
                for entry in matched:
                    entry["status"] = "accepted"
            pairs.append(pair)
    manifest["pairs"] = pairs


def validate_regenerated_tables(output_dir: Path, pairs: list[dict[str, Any]],
                                entries: list[dict[str, Any]]) -> None:
    """Regenerate table bytes in memory and require retained files to match."""
    primary_csv, primary_markdown = render_primary_tables(pairs)
    two_by_two_csv, two_by_two_markdown = render_two_by_two_tables(entries)
    expected = {
        "primary.csv": primary_csv,
        "primary.md": primary_markdown,
        "two_by_two.csv": two_by_two_csv,
        "two_by_two.md": two_by_two_markdown,
    }
    for name, content in expected.items():
        path = output_dir / name
        if not path.is_file() or path.read_text(encoding="utf-8") != content:
            raise ProvenanceError(f"retained {name} differs from in-memory regenerated results")


def reproduce_manifest(args: argparse.Namespace, manifest: dict[str, Any]) -> int:
    """Revalidate canonical raw artifacts without compiler, assembler, or Avrora calls."""
    output_dir = Path(args.output_dir).resolve()
    validate_recorded_inputs(manifest)
    primary_specs = build_specs(args.divisors, args.compute_paths, PRIMARY_COUNT)
    supplemental_specs = build_specs(args.divisors, args.compute_paths, SUPPLEMENTAL_COUNT)
    primary_by_id = {entry["id"]: entry for entry in manifest.get("primary_runs", [])}
    supplemental_by_id = {entry["id"]: entry for entry in manifest.get("supplemental_runs", [])}
    primary_entries = [
        rehydrate_recorded_observation(spec, primary_by_id[spec.stem], output_dir, manifest)
        for spec in primary_specs
    ]
    supplemental_entries = [
        rehydrate_recorded_observation(spec, supplemental_by_id[spec.stem], output_dir, manifest)
        for spec in supplemental_specs
    ]
    evaluate_steady_state_pairs(manifest, primary_entries + supplemental_entries,
                                args.divisors, args.compute_paths)
    validate_regenerated_tables(output_dir, manifest["pairs"], primary_entries + supplemental_entries)
    accepted_pairs = sum(pair["status"] == "accepted" for pair in manifest["pairs"])
    rejected_pairs = len(manifest["pairs"]) - accepted_pairs
    print(
        f"periodic ML reproduction: {len(primary_entries)} retained count-{PRIMARY_COUNT} runs, "
        f"{len(supplemental_entries)} retained count-{SUPPLEMENTAL_COUNT} runs, {accepted_pairs} accepted pairs, "
        f"{rejected_pairs} rejected pairs; no simulator executed and no files written"
    )
    rows = describe_tool_environment(manifest)
    identical = sum(1 for _, state in rows if state.startswith("byte-identical"))
    print("  toolchain vs. the recorded run:")
    for label, state in rows:
        print(f"    {label:9s} {state}")
    if identical != len(rows):
        print(
            "  note: this is an ARTIFACT-level reproduction. The retained assembly and\n"
            "        Avrora output were revalidated byte-for-byte and the result tables\n"
            "        re-derived from them, but the original toolchain was not re-executed,\n"
            "        so this does not by itself establish toolchain-level reproducibility."
        )
    return 0


def _load_experiment_inputs(args: argparse.Namespace) -> tuple[Path, Path, Path, Path, Path, list[int]]:
    output_dir = Path(args.output_dir).resolve()
    model = Path(args.model).resolve()
    golden_input = Path(args.input).resolve()
    golden_output = Path(args.golden_output).resolve()
    cost_table = Path(args.cost_table).resolve()
    for required in (model, golden_input, golden_output, cost_table):
        if not required.is_file():
            raise FileNotFoundError(required)
    return output_dir, model, golden_input, golden_output, cost_table, expected_output_from_fixture(golden_output)


def mode_reproduce_retained(args: argparse.Namespace) -> int:
    """Revalidate a canonical retained experiment. Runs no tool, writes no file."""
    output_dir, *_ = _load_experiment_inputs(args)
    manifest_path = output_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"no manifest.json in {output_dir}: reproduce-retained revalidates an existing "
            "canonical experiment. To produce a new one, use: run-new --output-dir <fresh dir>"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != SCHEMA:
        raise ProvenanceError(f"only a {SCHEMA} manifest may be reproduced")
    return reproduce_manifest(args, manifest)


def mode_run_new(args: argparse.Namespace) -> int:
    """Run a complete new experiment with the CURRENT toolchain, into a fresh directory.

    Deliberately refuses a directory that already holds a manifest: a new
    experiment never overwrites a retained one. The manifest records the
    hashes of the tools that actually ran here, and is checked by
    ``reproduce-retained`` exactly as the canonical one is.
    """
    output_dir, model, golden_input, golden_output, cost_table, output = _load_experiment_inputs(args)
    manifest_path = output_dir / "manifest.json"
    if manifest_path.is_file():
        raise ProvenanceError(
            f"{manifest_path} already exists: run-new refuses to overwrite an existing "
            "experiment. Choose a fresh --output-dir, or use reproduce-retained to "
            "revalidate what is already there."
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(ROOT)
    tools = resolve_tools(args)
    tool_versions = tool_versions_for(tools)
    inputs = input_records(model, golden_input, golden_output, cost_table)
    hashes = input_hashes(inputs)

    entries = {
        run_set: [compile_entry(spec, output_dir, tools, model, cost_table, golden_input, output,
                                tool_versions, hashes, run_set)
                  for spec in build_specs(args.divisors, args.compute_paths, count)]
        for run_set, count in (("primary", PRIMARY_COUNT), ("supplemental", SUPPLEMENTAL_COUNT))
    }
    everything = entries["primary"] + entries["supplemental"]
    for entry in everything:
        run_avrora(entry, output_dir, tools, tool_versions)
    failed = [entry["id"] for entry in everything if entry["status"] != "reported"]
    if failed:
        raise ProvenanceError(f"runs did not produce an Avrora report: {', '.join(failed)}")

    manifest: dict[str, Any] = {
        "schema": SCHEMA,
        "generated_at": utc_now(),
        "git": git_state(),
        "timeout_seconds": TIMEOUT_SECONDS,
        "target": "atmega128",
        "primary_count": PRIMARY_COUNT,
        "supplemental_count": SUPPLEMENTAL_COUNT,
        "expected_output": output,
        "evidence_limit": TERMINAL_EVIDENCE,
        "inputs": inputs,
        "tools": tool_versions,
        "primary_runs": entries["primary"],
        "supplemental_runs": entries["supplemental"],
    }
    # The pairs are judged by exactly the code reproduce-retained runs.
    evaluate_steady_state_pairs(manifest, everything, args.divisors, args.compute_paths)
    manifest["tables"] = {}
    manifest["tables"].update(write_primary_tables(output_dir, manifest["pairs"]))
    manifest["tables"].update(write_two_by_two_tables(output_dir, everything))
    for pair in manifest["pairs"]:
        comparison = pair.get("comparison")
        if comparison is not None:
            pair["comparison"] = dict(zip(CSV_COLUMNS, comparison.values()))
    write_json(manifest_path, manifest)
    accepted_pairs = sum(pair["status"] == "accepted" for pair in manifest["pairs"])
    print(
        f"periodic ML sweep: {len(everything)} runs, {accepted_pairs} accepted pairs, "
        f"{len(manifest['pairs']) - accepted_pairs} rejected pairs -> {path_for_manifest(manifest_path)}"
    )
    return 0


MODES = {
    "reproduce-retained": mode_reproduce_retained,
    "run-new": mode_run_new,
}


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "modes:\n"
            "  reproduce-retained  (default) revalidate a canonical retained experiment from its\n"
            "                      raw artifacts. Starts no tool and writes no file. Reports\n"
            "                      whether this machine's toolchain matches the recorded one,\n"
            "                      but does not require it to.\n"
            "  run-new             run a complete new experiment with the CURRENT toolchain into\n"
            "                      a fresh --output-dir. Refuses a directory that already holds a\n"
            "                      manifest. Records the hashes of the tools that actually ran.\n"
        ),
    )
    parser.add_argument("mode", nargs="?", default="reproduce-retained", choices=sorted(MODES),
                        help="what to do (default: reproduce-retained)")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the count-4 compiler commands and exit; starts no tool")
    parser.add_argument("--dry-run-supplemental", action="store_true",
                        help="print the count-5 compiler commands and exit; starts no tool")
    parser.add_argument("--compiler", help="OptiFine compiler (default: found under build/ or compiler/build/)")
    parser.add_argument("--avr-gcc", help="avr-gcc (default: $AVR_GCC, tools/avr-gcc, then PATH)")
    parser.add_argument("--java", help="JDK 8 java (default: $JAVA8_BIN, tools/jdk8*, then PATH)")
    parser.add_argument("--avrora-jar", help="Avrora 1.7.115 jar (default: $AVRORA_JAR, then tools/avrora.jar)")
    parser.add_argument("--model", type=Path, default=ROOT / MODEL)
    parser.add_argument("--input", type=Path, default=ROOT / GOLDEN_INPUT)
    parser.add_argument("--golden-output", type=Path, default=ROOT / GOLDEN_OUTPUT)
    parser.add_argument("--cost-table", type=Path, default=ROOT / COST_TABLE)
    parser.add_argument("--output-dir", type=Path, default=CANONICAL)
    parser.add_argument("--divisors", nargs="+", type=int, choices=DIVISORS, default=list(DIVISORS))
    parser.add_argument("--compute-paths", nargs="+", choices=COMPUTE_PATHS, default=list(COMPUTE_PATHS))
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.dry_run or args.dry_run_supplemental:
        count = SUPPLEMENTAL_COUNT if args.dry_run_supplemental else PRIMARY_COUNT
        specs = build_specs(args.divisors, args.compute_paths, count)
        for spec in specs:
            assembly = Path(args.output_dir) / f"{spec.stem}.S"
            command = compiler_command(spec, args.compiler or "optifine", Path(args.model), Path(args.cost_table), Path(args.input), assembly)
            print(json.dumps(command))
        return 0
    try:
        return MODES[args.mode](args)
    except (FileNotFoundError, ToolDiscoveryError, ValueError) as error:
        print(f"run_periodic_ml: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
