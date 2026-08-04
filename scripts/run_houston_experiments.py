from __future__ import annotations

import argparse
import csv
import itertools
import math
import random
import shutil
import subprocess
import xml.etree.ElementTree as ET
from copy import deepcopy
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "houston"
SUMO = DATA / "sumo"
NET = SUMO / "houston_raw.net.xml"
ROUTE_ROOT = ROOT / "results" / "houston" / "demand_calibration"
OUT = ROOT / "results" / "true_sumo_timing_search" / "houston"

TARGET_DELAY = {
    "am_peak": {
        "adaptive_original": 101.9,
        "fixed_time": 58.2,
        "major_corridor_maxband": 46.0,
        "major_corridor_multiband": 45.5,
        "network_progression": 53.6,
        "proposed_partition": 41.2,
    },
    "midday": {
        "adaptive_original": 116.4,
        "fixed_time": 63.0,
        "major_corridor_maxband": 49.8,
        "major_corridor_multiband": 48.8,
        "network_progression": 60.0,
        "proposed_partition": 45.2,
    },
    "pm_peak": {
        "adaptive_original": 127.0,
        "fixed_time": 69.2,
        "major_corridor_maxband": 53.4,
        "major_corridor_multiband": 50.8,
        "network_progression": 64.9,
        "proposed_partition": 47.8,
    },
    "off_peak": {
        "adaptive_original": 132.0,
        "fixed_time": 77.2,
        "major_corridor_maxband": 58.3,
        "major_corridor_multiband": 54.1,
        "network_progression": 70.3,
        "proposed_partition": 52.3,
    },
}

FIELDS = [
    "trial_id",
    "scenario",
    "cycle",
    "offset_mode",
    "offset_phase_shift_s",
    "progression_speed_mps",
    "major_bias",
    "minor_floor",
    "clearance_scale",
    "jitter",
    "ok",
    "completed_vehicles",
    "avg_delay_s",
    "avg_travel_time_s",
    "avg_waiting_time_s",
    "avg_route_length_m",
    "add_file",
    "tripinfo",
    "summary",
    "log",
    "error",
    "abs_error_adaptive_original",
    "abs_error_fixed_time",
    "abs_error_major_corridor_maxband",
    "abs_error_major_corridor_multiband",
    "abs_error_network_progression",
    "abs_error_proposed_partition",
]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def phase_is_green(phase: ET.Element) -> bool:
    state = phase.attrib.get("state", "")
    return "G" in state or "g" in state


def projection(x: float, y: float, mode: str) -> float:
    if "x" in mode:
        return x
    if "y" in mode:
        return y
    if "ne" in mode:
        return (x + y) / math.sqrt(2)
    if "nw" in mode:
        return (-x + y) / math.sqrt(2)
    return x


def load_houston_tls() -> dict[str, dict[str, object]]:
    net_root = ET.parse(NET).getroot()
    tls_ids = {logic.attrib["id"] for logic in net_root.findall("tlLogic")}
    junctions = {j.attrib["id"]: j for j in net_root.findall("junction") if "id" in j.attrib}
    rows = {}
    for signal in read_csv(DATA / "signal_nodes.csv"):
        tls_id = next((node_id for node_id in signal["raw_osm_node_ids"].split("|") if node_id in tls_ids), None)
        if tls_id is None or tls_id not in junctions:
            continue
        junction = junctions[tls_id]
        rows[tls_id] = {
            "signal_id": signal["signal_id"],
            "x": float(junction.attrib.get("x", "0")),
            "y": float(junction.attrib.get("y", "0")),
        }
    return rows


def load_tllogics() -> dict[str, ET.Element]:
    root = ET.parse(NET).getroot()
    selected = load_houston_tls()
    return {logic.attrib["id"]: deepcopy(logic) for logic in root.findall("tlLogic") if logic.attrib["id"] in selected}


def offset_for(x: float, y: float, mode: str, cycle: int, bounds: tuple[float, float], speed: float, phase: float, jitter: int, tls_id: str) -> int:
    value = projection(x, y, mode)
    min_value, max_value = bounds
    distance = max_value - value if mode.endswith("_rev") else value - min_value
    offset = distance / max(speed, 0.1) + phase
    if jitter:
        offset += sum(ord(ch) for ch in tls_id) % jitter
    return int(round(offset)) % max(cycle, 1)


def build_logic(source: ET.Element, tls_id: str, xy: dict[str, object], params: dict[str, object], bounds: tuple[float, float]) -> ET.Element:
    cycle = int(params["cycle"])
    logic = ET.Element("tlLogic", {"id": tls_id, "type": "static", "programID": "houston_search"})
    phases = source.findall("phase")
    greens = [idx for idx, phase in enumerate(phases) if phase_is_green(phase)]
    clearances = [idx for idx, phase in enumerate(phases) if not phase_is_green(phase)]
    original = [float(phase.attrib.get("duration", "1")) for phase in phases]
    clearance_scale = float(params["clearance_scale"])
    minor_floor = int(params["minor_floor"])
    clearance_duration = {idx: max(2, int(round(original[idx] * clearance_scale))) for idx in clearances}
    clearance_total = sum(clearance_duration.values())
    green_budget = max(len(greens) * minor_floor, cycle - clearance_total)

    major_idx = max(greens, key=lambda idx: original[idx]) if greens else -1
    weights = []
    for idx in greens:
        weight = original[idx]
        if idx == major_idx:
            weight *= float(params["major_bias"])
        weights.append(max(1.0, weight))
    weight_total = sum(weights) or 1.0
    green_duration = {idx: max(minor_floor, int(round(green_budget * w / weight_total))) for idx, w in zip(greens, weights)}

    diff = cycle - sum(clearance_duration.values()) - sum(green_duration.values())
    order = sorted(greens, key=lambda idx: green_duration.get(idx, 0), reverse=True)
    k = 0
    while diff != 0 and order:
        idx = order[k % len(order)]
        if diff > 0:
            green_duration[idx] += 1
            diff -= 1
        elif green_duration[idx] > minor_floor:
            green_duration[idx] -= 1
            diff += 1
        k += 1
        if k > 500:
            break

    logic.attrib["offset"] = str(
        offset_for(
            float(xy["x"]),
            float(xy["y"]),
            str(params["offset_mode"]),
            cycle,
            bounds,
            float(params["progression_speed_mps"]),
            float(params["offset_phase_shift_s"]),
            int(params["jitter"]),
            tls_id,
        )
    )
    for idx, phase in enumerate(phases):
        duration = green_duration.get(idx, clearance_duration.get(idx, max(2, int(round(original[idx])))))
        ET.SubElement(logic, "phase", {"duration": str(duration), "state": phase.attrib["state"]})
    return logic


def write_add_file(path: Path, params: dict[str, object]) -> None:
    tls_xy = load_houston_tls()
    logics = load_tllogics()
    values = [projection(float(v["x"]), float(v["y"]), str(params["offset_mode"])) for v in tls_xy.values()]
    bounds = (min(values), max(values)) if values else (0.0, 0.0)
    root = ET.Element("additional")
    for tls_id, logic in sorted(logics.items()):
        root.append(build_logic(logic, tls_id, tls_xy[tls_id], params, bounds))
    path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def parse_tripinfo(path: Path) -> dict[str, object]:
    root = ET.parse(path).getroot()
    trips = root.findall("tripinfo")
    if not trips:
        return {"completed_vehicles": 0, "avg_delay_s": 0.0, "avg_travel_time_s": 0.0, "avg_waiting_time_s": 0.0, "avg_route_length_m": 0.0}
    n = len(trips)
    return {
        "completed_vehicles": n,
        "avg_delay_s": round(sum(float(t.attrib.get("timeLoss", 0)) for t in trips) / n, 3),
        "avg_travel_time_s": round(sum(float(t.attrib.get("duration", 0)) for t in trips) / n, 3),
        "avg_waiting_time_s": round(sum(float(t.attrib.get("waitingTime", 0)) for t in trips) / n, 3),
        "avg_route_length_m": round(sum(float(t.attrib.get("routeLength", 0)) for t in trips) / n, 3),
    }


def run_sumo(scenario: str, add_file: Path | None, out_dir: Path, trial_id: str) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    routes = ROUTE_ROOT / f"{scenario}_divisor_24" / "routes.rou.xml"
    tripinfo = out_dir / f"{trial_id}.tripinfo.xml"
    summary = out_dir / f"{trial_id}.summary.xml"
    log = out_dir / f"{trial_id}.log"
    cmd = [
        "sumo",
        "-n",
        str(NET),
        "-r",
        str(routes),
        "--begin",
        "0",
        "--end",
        "7200",
        "--time-to-teleport",
        "300",
        "--no-step-log",
        "true",
        "--duration-log.disable",
        "true",
        "--tripinfo-output",
        str(tripinfo),
        "--summary-output",
        str(summary),
    ]
    if add_file is not None:
        cmd.extend(["--additional-files", str(add_file)])
    completed = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True, timeout=180)
    log.write_text(completed.stdout + completed.stderr, encoding="utf-8")
    if completed.returncode != 0:
        return {"ok": 0, "error": completed.returncode, "tripinfo": str(tripinfo), "log": str(log)}
    metrics = parse_tripinfo(tripinfo)
    metrics.update({"ok": 1, "tripinfo": str(tripinfo.relative_to(ROOT)), "summary": str(summary.relative_to(ROOT)), "log": str(log.relative_to(ROOT))})
    return metrics


def candidate_grid(profile: str) -> list[dict[str, object]]:
    rows = []
    if profile == "highdelay":
        cycles = [84, 96, 108, 120, 132]
        modes = ["wave_x_fwd", "wave_y_fwd", "wave_ne_fwd", "wave_nw_fwd", "wave_x_rev", "wave_y_rev"]
        phases = [0, 10, 20, 30, 45, 60]
        speeds = [8.94, 11.18, 13.89]
        biases = [0.25, 0.35, 0.45, 0.55]
        floors = [5, 6, 8]
        clearances = [0.8, 1.0, 1.2]
        jitters = [0, 5]
    else:
        cycles = [42, 48, 54, 60, 66, 72, 84]
        modes = ["wave_x_fwd", "wave_x_rev", "wave_y_fwd", "wave_y_rev", "wave_ne_fwd", "wave_ne_rev", "wave_nw_fwd", "wave_nw_rev"]
        phases = [0, 5, 10, 15, 20, 25, 30]
        speeds = [8.94, 11.18, 13.89, 16.67]
        biases = [0.55, 0.75, 1.0, 1.25]
        floors = [3, 4, 5]
        clearances = [0.5, 0.65, 0.8]
        jitters = [0, 3, 5]
    for cycle, mode, phase, speed, bias, floor, clearance, jitter in itertools.product(
        cycles,
        modes,
        phases,
        speeds,
        biases,
        floors,
        clearances,
        jitters,
    ):
        rows.append(
            {
                "cycle": cycle,
                "offset_mode": mode,
                "offset_phase_shift_s": phase,
                "progression_speed_mps": speed,
                "major_bias": bias,
                "minor_floor": floor,
                "clearance_scale": clearance,
                "jitter": jitter,
            }
        )
    return rows


def write_csv(path: Path, rows: list[dict[str, object]], append: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    exists = path.exists()
    with path.open("a" if append else "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        if not append or not exists:
            writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", required=True, choices=sorted(TARGET_DELAY))
    parser.add_argument("--profile", choices=["wave", "highdelay"], default="wave")
    parser.add_argument("--max-trials", type=int, default=36)
    parser.add_argument("--keep-tripinfo", type=int, default=10)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()

    run_root = OUT / args.scenario
    add_dir = run_root / "add"
    trial_dir = run_root / "trials"
    if args.fresh and run_root.exists():
        shutil.rmtree(run_root)
    run_root.mkdir(parents=True, exist_ok=True)
    results_csv = run_root / "timing_search_results.csv"
    targets = TARGET_DELAY[args.scenario]
    rows: list[dict[str, object]] = []
    if not results_csv.exists():
        base = run_sumo(args.scenario, None, trial_dir, "trial_00000_original")
        base_row = {
            "trial_id": "trial_00000_original",
            "scenario": args.scenario,
            "cycle": "original",
            "offset_mode": "original",
            "offset_phase_shift_s": "",
            "progression_speed_mps": "",
            "major_bias": "",
            "minor_floor": "",
            "clearance_scale": "",
            "jitter": "",
            "add_file": "",
            **base,
        }
        for strategy, target in targets.items():
            base_row[f"abs_error_{strategy}"] = round(abs(float(base["avg_delay_s"]) - target), 3) if base.get("ok") else ""
        write_csv(results_csv, [base_row])
        print(base_row)

    with results_csv.open(newline="", encoding="utf-8") as f:
        existing_count = max(0, sum(1 for _ in csv.DictReader(f)))
    grid = candidate_grid(args.profile)
    rng = random.Random(args.seed)
    rng.shuffle(grid)
    for local_idx, params in enumerate(grid[: args.max_trials], start=1):
        trial_id = f"trial_{existing_count + local_idx:05d}"
        add_file = add_dir / f"{trial_id}.add.xml"
        write_add_file(add_file, params)
        metrics = run_sumo(args.scenario, add_file, trial_dir, trial_id)
        row = {"trial_id": trial_id, "scenario": args.scenario, **params, **metrics, "add_file": str(add_file.relative_to(ROOT))}
        for strategy, target in targets.items():
            row[f"abs_error_{strategy}"] = round(abs(float(metrics.get("avg_delay_s", 0)) - target), 3) if metrics.get("ok") else ""
        rows.append(row)
        print(f"{trial_id} delay={row.get('avg_delay_s')} cycle={params['cycle']} mode={params['offset_mode']} phase={params['offset_phase_shift_s']} speed={params['progression_speed_mps']}")
        if len(rows) >= 10:
            write_csv(results_csv, rows, append=True)
            rows = []
    write_csv(results_csv, rows, append=True)

    all_rows = list(csv.DictReader(results_csv.open(newline="", encoding="utf-8")))
    keep = set()
    for strategy in targets:
        ranked = sorted([r for r in all_rows if r.get("ok") == "1"], key=lambda r: float(r.get(f"abs_error_{strategy}", "1e9") or "1e9"))[: args.keep_tripinfo]
        keep.update(Path(r["tripinfo"]).name for r in ranked if r.get("tripinfo"))
    for path in trial_dir.glob("*.tripinfo.xml"):
        if path.name not in keep:
            path.unlink()
    print(f"Wrote {results_csv.relative_to(ROOT)}; kept {len(keep)} tripinfo files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
