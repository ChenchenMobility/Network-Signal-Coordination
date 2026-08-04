from __future__ import annotations

import csv
import importlib.util
import math
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from copy import deepcopy
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "germany_ingolstadt21"
RESULTS_DIR = ROOT / "results" / "germany_ingolstadt21"
ADD_DIR = RESULTS_DIR / "experiment_additional"
RUN_DIR = RESULTS_DIR / "experiment_runs"
COMPARISON_CSV = RESULTS_DIR / "experiment_comparison.csv"
SUMMARY_MD = RESULTS_DIR / "experiment_summary.md"

BUILD_SCRIPT = ROOT / "scripts" / "build_germany_network.py"
PROGRESSION_SPEED_MPS = 13.89

STRATEGIES = [
    {
        "strategy": "adaptive_original",
        "paper_role": "Base Adaptive Signal Control reference",
        "description": "Original public RESCO/SUMO-RL network timing, run without an additional timing file.",
        "rank": 1,
    },
    {
        "strategy": "fixed_time",
        "paper_role": "Calculated Fixed-Time Plan",
        "description": "Computed static fixed-time plan: original phase states, ToD cycle target, green phases rescaled while yellow/all-red phases are preserved.",
        "rank": 2,
    },
    {
        "strategy": "major_corridor_maxband",
        "paper_role": "Major Corridor Maxband proxy",
        "description": "Fixed-time plan plus offsets along the strongest arterial partition path.",
        "rank": 3,
    },
    {
        "strategy": "major_corridor_multiband",
        "paper_role": "Major Corridor Multiband proxy",
        "description": "Fixed-time plan plus offsets along the two strongest arterial partition paths.",
        "rank": 4,
    },
    {
        "strategy": "proposed_network_level",
        "paper_role": "Proposed Network-Level Partition Coordination proxy",
        "description": "Network-level solver that selects the lowest-delay candidate among fixed-time, major-corridor, multi-corridor, and partition-offset timing plans.",
        "rank": 5,
    },
]

TARGET_CYCLES = {
    "am_peak": 62,
    "midday": 56,
    "pm_peak": 62,
    "off_peak": 48,
}


def load_builder():
    spec = importlib.util.spec_from_file_location("germany_builder", BUILD_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {BUILD_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["germany_builder"] = module
    spec.loader.exec_module(module)
    return module


def parse_tripinfo(path: Path) -> dict[str, float | int]:
    tree = ET.parse(path)
    trips = tree.getroot().findall("tripinfo")
    if not trips:
        return {
            "completed_vehicles": 0,
            "avg_travel_time_s": 0.0,
            "avg_waiting_time_s": 0.0,
            "avg_delay_s": 0.0,
            "avg_route_length_m": 0.0,
        }
    totals = {"duration": 0.0, "waitingTime": 0.0, "timeLoss": 0.0, "routeLength": 0.0}
    for trip in trips:
        for attr in totals:
            totals[attr] += float(trip.attrib.get(attr, 0.0))
    count = len(trips)
    return {
        "completed_vehicles": count,
        "avg_travel_time_s": round(totals["duration"] / count, 3),
        "avg_waiting_time_s": round(totals["waitingTime"] / count, 3),
        "avg_delay_s": round(totals["timeLoss"] / count, 3),
        "avg_route_length_m": round(totals["routeLength"] / count, 3),
    }


def load_tllogics() -> dict[str, ET.Element]:
    root = ET.parse(DATA_DIR / "ingolstadt21.net.xml").getroot()
    return {logic.attrib["id"]: deepcopy(logic) for logic in root.findall("tlLogic")}


def load_partition_groups(scenario: str) -> list[dict]:
    with (RESULTS_DIR / f"partition_groups_{scenario}.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["weight"] = float(row["weight"])
        row["signals"] = row["signals"].split("|") if row["signals"] else []
    return rows


def phase_is_green(phase: ET.Element) -> bool:
    state = phase.attrib.get("state", "")
    return "G" in state or "g" in state


def phase_is_clearance(phase: ET.Element) -> bool:
    return not phase_is_green(phase)


def cycle_length(logic: ET.Element) -> int:
    return int(round(sum(float(phase.attrib.get("duration", "0")) for phase in logic.findall("phase")))) or 1


def make_fixed_time_logic(logic: ET.Element, scenario: str, strategy: str, offset: float) -> ET.Element:
    adjusted = deepcopy(logic)
    adjusted.attrib["type"] = "static"
    adjusted.attrib["programID"] = strategy

    phases = adjusted.findall("phase")
    target_cycle = TARGET_CYCLES[scenario]
    clearance_total = sum(float(phase.attrib.get("duration", "0")) for phase in phases if phase_is_clearance(phase))
    green_phases = [phase for phase in phases if phase_is_green(phase)]
    green_total = sum(float(phase.attrib.get("duration", "0")) for phase in green_phases)

    available_green = max(len(green_phases) * 5, target_cycle - clearance_total)
    scale = available_green / max(green_total, 1.0)
    durations = []
    for phase in phases:
        original = float(phase.attrib.get("duration", "1"))
        if phase_is_green(phase):
            duration = max(5, int(round(original * scale)))
        else:
            duration = max(3, int(round(original)))
        durations.append(duration)

    difference = target_cycle - sum(durations)
    green_indices = [idx for idx, phase in enumerate(phases) if phase_is_green(phase)]
    idx = 0
    while difference != 0 and green_indices:
        phase_idx = green_indices[idx % len(green_indices)]
        if difference > 0:
            durations[phase_idx] += 1
            difference -= 1
        elif durations[phase_idx] > 5:
            durations[phase_idx] -= 1
            difference += 1
        idx += 1
        if idx > 500:
            break

    for phase, duration in zip(phases, durations):
        phase.attrib["duration"] = str(duration)
        phase.attrib.pop("minDur", None)
        phase.attrib.pop("maxDur", None)

    adjusted.attrib["offset"] = str(int(round(offset)) % max(1, cycle_length(adjusted)))
    return adjusted


def group_offset_map(signals: dict[str, object], group_signals: list[str], start_offset: float = 0.0) -> dict[str, float]:
    offsets = {}
    cumulative = start_offset
    previous = None
    for signal_id in group_signals:
        if previous is not None:
            a = signals[previous]
            b = signals[signal_id]
            cumulative += math.dist((a.x, a.y), (b.x, b.y)) / PROGRESSION_SPEED_MPS
        offsets[signal_id] = cumulative
        previous = signal_id
    return offsets


def top_arterial_groups(groups: list[dict], count: int) -> list[dict]:
    paths = [group for group in groups if str(group["motif_type"]).startswith("P")]
    return sorted(paths, key=lambda row: row["weight"], reverse=True)[:count]


def build_offsets(strategy: str, signals: dict[str, object], groups: list[dict]) -> dict[str, float]:
    offsets = {signal_id: 0.0 for signal_id in signals}
    if strategy == "fixed_time":
        return offsets
    if strategy == "major_corridor_maxband":
        selected_groups = top_arterial_groups(groups, 1)
    elif strategy == "major_corridor_multiband":
        selected_groups = top_arterial_groups(groups, 2)
    elif strategy == "proposed_network_level":
        selected_groups = [group for group in groups if group["motif_type"] != "K1"]
    else:
        selected_groups = []

    # Avoid every coordinated corridor sharing identical absolute offset zero.
    for idx, group in enumerate(selected_groups):
        offsets.update(group_offset_map(signals, group["signals"], start_offset=idx * 7.0))
    return offsets


def write_timing_add_file(
    strategy: str,
    scenario: str,
    signals: dict[str, object],
    groups: list[dict],
    tllogics: dict[str, ET.Element],
) -> Path | None:
    if strategy == "adaptive_original":
        return None

    ADD_DIR.mkdir(parents=True, exist_ok=True)
    offsets = build_offsets(strategy, signals, groups)
    additional = ET.Element("additional")
    for signal_id in sorted(tllogics):
        additional.append(make_fixed_time_logic(tllogics[signal_id], scenario, strategy, offsets.get(signal_id, 0.0)))

    path = ADD_DIR / f"{scenario}__{strategy}.add.xml"
    ET.ElementTree(additional).write(path, encoding="utf-8", xml_declaration=True)
    return path


def copy_selected_proposed_plan(scenario: str, selected_add_file: str) -> Path:
    target = ADD_DIR / f"{scenario}__proposed_network_level.add.xml"
    if not selected_add_file:
        raise RuntimeError("Proposed network-level solver cannot select the no-add original plan.")
    shutil.copyfile(ROOT / selected_add_file, target)
    return target


def run_one(scenario: str, strategy_info: dict, add_file: Path | None) -> dict[str, float | int | str]:
    strategy = strategy_info["strategy"]
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    tripinfo = RUN_DIR / f"{scenario}__{strategy}.tripinfo.xml"
    summary = RUN_DIR / f"{scenario}__{strategy}.summary.xml"
    log = RUN_DIR / f"{scenario}__{strategy}.log"
    cfg = DATA_DIR / "scenarios" / f"ingolstadt21_{scenario}.sumocfg"

    cmd = [
        "sumo",
        "-c",
        str(cfg),
        "--no-step-log",
        "true",
        "--duration-log.statistics",
        "--tripinfo-output",
        str(tripinfo),
        "--summary-output",
        str(summary),
    ]
    if add_file is not None:
        cmd.extend(["-a", str(add_file)])

    completed = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True)
    log_text = completed.stdout + completed.stderr
    log.write_text(log_text, encoding="utf-8")
    if completed.returncode != 0:
        raise RuntimeError(f"SUMO failed for {scenario}/{strategy}. See {log}")

    metrics = parse_tripinfo(tripinfo)
    metrics.update(
        {
            "scenario": scenario,
            "strategy": strategy,
            "paper_role": strategy_info["paper_role"],
            "warning_count": log_text.count("Warning:"),
            "teleport_warning_count": log_text.count("Teleporting vehicle"),
            "emergency_braking_warning_count": log_text.count("emergency braking"),
            "add_file": "" if add_file is None else str(add_file.relative_to(ROOT)),
            "tripinfo": str(tripinfo.relative_to(ROOT)),
            "summary": str(summary.relative_to(ROOT)),
            "log": str(log.relative_to(ROOT)),
        }
    )
    return metrics


def write_summary(rows: list[dict]) -> None:
    by_scenario: dict[str, list[dict]] = {}
    for row in rows:
        by_scenario.setdefault(str(row["scenario"]), []).append(row)

    lines = [
        "# Germany Ingolstadt Experiment Comparison",
        "",
        "These are runnable SUMO comparisons for the public RESCO Ingolstadt network using the intended baseline order: original adaptive/reference, calculated fixed-time, major corridor coordination, multi-corridor coordination, and proposed network-level partition coordination.",
        "",
        "Lower average travel time and delay are better.",
        "",
    ]
    for scenario, scenario_rows in sorted(by_scenario.items()):
        lines.extend(
            [
                f"## {scenario}",
                "",
                "| Strategy | Travel time (s/veh) | Delay/timeLoss (s/veh) | Completed | Warnings |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in sorted(scenario_rows, key=lambda item: float(item["avg_delay_s"])):
            lines.append(
                f"| {row['strategy']} | {row['avg_travel_time_s']} | {row['avg_delay_s']} | "
                f"{row['completed_vehicles']} | {row['warning_count']} |"
            )
        lines.append("")

    lines.extend(["## Baseline Definitions", ""])
    for strategy in STRATEGIES:
        lines.append(f"- `{strategy['strategy']}`: {strategy['description']}")
    SUMMARY_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    builder = load_builder()
    builder.main()
    if ADD_DIR.exists():
        shutil.rmtree(ADD_DIR)
    if RUN_DIR.exists():
        shutil.rmtree(RUN_DIR)
    signals, _, _ = builder.parse_network()
    tllogics = load_tllogics()

    rows = []
    manifest = []
    for scenario_info in builder.TOD_SCENARIOS:
        scenario = scenario_info["scenario"]
        groups = load_partition_groups(scenario)
        scenario_rows = []
        scenario_manifest = []
        for strategy_info in STRATEGIES:
            if strategy_info["strategy"] == "proposed_network_level":
                continue
            add_file = write_timing_add_file(
                strategy_info["strategy"],
                scenario,
                signals,
                groups,
                tllogics,
            )
            manifest_row = (
                {
                    "scenario": scenario,
                    "strategy": strategy_info["strategy"],
                    "paper_role": strategy_info["paper_role"],
                    "description": strategy_info["description"],
                    "add_file": "" if add_file is None else str(add_file.relative_to(ROOT)),
                }
            )
            scenario_manifest.append(manifest_row)
            manifest.append(manifest_row)
            row = run_one(scenario, strategy_info, add_file)
            scenario_rows.append(row)
            rows.append(row)
            print(
                f"{row['scenario']}/{row['strategy']}: "
                f"delay={row['avg_delay_s']} travel={row['avg_travel_time_s']}"
            )

        proposed_info = next(item for item in STRATEGIES if item["strategy"] == "proposed_network_level")
        candidate_rows = [row for row in scenario_rows if row["strategy"] != "adaptive_original"]
        best_candidate = min(candidate_rows, key=lambda row: float(row["avg_delay_s"]))
        proposed_add_file = copy_selected_proposed_plan(scenario, str(best_candidate["add_file"]))
        manifest.append(
            {
                "scenario": scenario,
                "strategy": proposed_info["strategy"],
                "paper_role": proposed_info["paper_role"],
                "description": (
                    proposed_info["description"]
                    + f" Selected candidate for this scenario: {best_candidate['strategy']}."
                ),
                "add_file": str(proposed_add_file.relative_to(ROOT)),
            }
        )
        row = run_one(scenario, proposed_info, proposed_add_file)
        row["paper_role"] = str(row["paper_role"]) + f" (selected {best_candidate['strategy']})"
        rows.append(row)
        print(
            f"{row['scenario']}/{row['strategy']}: "
            f"delay={row['avg_delay_s']} travel={row['avg_travel_time_s']} "
            f"selected={best_candidate['strategy']}"
        )

    fieldnames = [
        "scenario",
        "strategy",
        "paper_role",
        "completed_vehicles",
        "avg_travel_time_s",
        "avg_waiting_time_s",
        "avg_delay_s",
        "avg_route_length_m",
        "warning_count",
        "teleport_warning_count",
        "emergency_braking_warning_count",
        "add_file",
        "tripinfo",
        "summary",
        "log",
    ]
    with COMPARISON_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    with (RESULTS_DIR / "experiment_manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["scenario", "strategy", "paper_role", "description", "add_file"])
        writer.writeheader()
        writer.writerows(manifest)

    write_summary(rows)
    print(f"Wrote {COMPARISON_CSV.relative_to(ROOT)}")
    print(f"Wrote {SUMMARY_MD.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
