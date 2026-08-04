from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
FINAL_V1 = ROOT / "results" / "final_v1"
DEFAULT_OUT = ROOT / "results" / "final_v2"

NETWORKS = ["Germany", "Houston"]
PERIODS = ["AM", "Midday", "PM", "Off-peak"]
PERIOD_DIR = {
    "AM": "am_peak",
    "Midday": "midday",
    "PM": "pm_peak",
    "Off-peak": "off_peak",
}
NETWORK_DIR = {"Germany": "germany_v1", "Houston": "houston_v1"}
METHODS = [
    ("Original fixed time plan", "original_fixed_time_plan"),
    ("Original actuated plan", "original_actuated_plan"),
    ("Optimized fixed time plan", "optimized_fixed_time_plan"),
    ("Optimized actuated plan", "optimized_actuated_plan"),
    ("Maxband", "maxband"),
    ("Multiband", "multiband"),
    ("Network Progression", "network_progression"),
    ("Proposed", "proposed"),
]

BASE_SEED = 202607190
DEMAND_LOW = 0.90
DEMAND_HIGH = 1.10
OD_SHARE_SIGMA = 0.05
OD_SHARE_FACTOR_LOW = 0.90
OD_SHARE_FACTOR_HIGH = 1.10
DEPARTURE_JITTER_S = 15.0

REPLICATE_FIELDS = [
    "network",
    "period",
    "method",
    "replication",
    "od_seed",
    "sumo_seed",
    "target_demand_multiplier",
    "base_total_trips",
    "base_randomized_trips",
    "fixed_schedule_trips",
    "generated_total_trips",
    "generated_demand_multiplier",
    "baseline_effective_demand",
    "loaded_vehicles",
    "loaded_definition_multiplier",
    "inserted_vehicles",
    "inserted_demand_multiplier",
    "completed_vehicles",
    "running_at_end",
    "waiting_to_insert_at_end",
    "completion_rate",
    "avg_delay_s",
    "avg_travel_time_s",
    "avg_waiting_time_s",
    "avg_route_length_m",
    "collisions",
    "teleports",
    "warning_lines",
    "returncode",
    "runtime_s",
]

DEMAND_FIELDS = [
    "network",
    "period",
    "replication",
    "od_seed",
    "sumo_seed",
    "target_demand_multiplier",
    "base_total_trips",
    "base_randomized_trips",
    "fixed_schedule_trips",
    "generated_total_trips",
    "generated_demand_multiplier",
    "baseline_effective_demand",
    "expected_effective_demand",
    "inserted_vehicles_min",
    "inserted_vehicles_max",
    "inserted_multiplier_min",
    "inserted_multiplier_mean",
    "inserted_multiplier_max",
    "unique_od_pairs",
    "od_total_variation_distance",
    "departure_jitter_s",
    "od_share_sigma",
    "route_sha256",
]


@dataclass(frozen=True)
class Task:
    network: str
    period: str
    replication: int
    od_seed: int
    sumo_seed: int
    output_dir: str


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def append_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def source_route(network: str, period: str) -> Path:
    period_dir = PERIOD_DIR[period]
    if network == "Germany":
        return ROOT / "data" / "germany_ingolstadt21" / "scenarios" / f"ingolstadt21_{period_dir}.rou.xml"
    return ROOT / "results" / "houston" / "demand_calibration" / f"{period_dir}_divisor_24" / "routes.rou.xml"


def network_file(network: str) -> Path:
    if network == "Germany":
        return ROOT / "data" / "germany_ingolstadt21" / "ingolstadt21.net.xml"
    return ROOT / "data" / "houston" / "sumo" / "houston_raw.net.xml"


def config_file(network: str, period: str) -> Path | None:
    if network != "Germany":
        return None
    return ROOT / "data" / "germany_ingolstadt21" / "scenarios" / f"ingolstadt21_{PERIOD_DIR[period]}.sumocfg"


def demand_scale(network: str, period: str) -> float:
    cfg = config_file(network, period)
    if cfg is None:
        return 1.0
    root = ET.parse(cfg).getroot()
    scale = root.find("./processing/scale")
    return float(scale.attrib.get("value", "1")) if scale is not None else 1.0


def timing_file(network: str, period: str, method_dir: str) -> Path | None:
    if method_dir == "original_fixed_time_plan":
        return None
    return FINAL_V1 / NETWORK_DIR[network] / PERIOD_DIR[period] / method_dir / "signal_timing.add.xml"


def empirical_od(element: ET.Element) -> tuple[str, str]:
    if element.tag == "trip":
        return element.attrib["from"], element.attrib["to"]
    route = element.find("route")
    if route is None or not route.attrib.get("edges"):
        raise ValueError(f"Vehicle {element.attrib.get('id')} has no inline route")
    edges = route.attrib["edges"].split()
    return edges[0], edges[-1]


def randomize_route_file(network: str, period: str, replication: int, seed: int, output: Path) -> dict[str, object]:
    source = source_route(network, period)
    parsed = ET.parse(source)
    source_root = parsed.getroot()
    rng = np.random.default_rng(seed)

    vehicle_tag = "trip" if network == "Germany" else "vehicle"
    templates = source_root.findall(vehicle_tag)
    fixed = [v for v in templates if network == "Germany" and v.attrib.get("type") == "bus"]
    stochastic = [v for v in templates if v not in fixed]
    groups: dict[tuple[str, str], list[ET.Element]] = defaultdict(list)
    for element in stochastic:
        groups[empirical_od(element)].append(element)

    demand_multiplier = float(rng.uniform(DEMAND_LOW, DEMAND_HIGH))
    target_count = max(1, int(round(len(stochastic) * demand_multiplier)))
    ods = list(groups)
    base_counts = np.array([len(groups[od]) for od in ods], dtype=float)
    share_factors = np.clip(
        rng.normal(1.0, OD_SHARE_SIGMA, size=len(ods)),
        OD_SHARE_FACTOR_LOW,
        OD_SHARE_FACTOR_HIGH,
    )
    probabilities = base_counts * share_factors
    probabilities /= probabilities.sum()
    sampled_counts = rng.multinomial(target_count, probabilities)

    departures = [float(v.attrib["depart"]) for v in templates]
    min_depart, max_depart = min(departures), max(departures)
    generated: list[ET.Element] = []
    for element in fixed:
        generated.append(deepcopy(element))

    serial = 0
    for od, count in zip(ods, sampled_counts):
        od_templates = groups[od]
        for template_idx in rng.integers(0, len(od_templates), size=int(count)):
            element = deepcopy(od_templates[int(template_idx)])
            original_depart = float(element.attrib["depart"])
            jitter = float(rng.triangular(-DEPARTURE_JITTER_S, 0.0, DEPARTURE_JITTER_S))
            depart = min(max_depart, max(min_depart, original_depart + jitter))
            element.attrib["depart"] = f"{depart:.2f}"
            element.attrib["id"] = f"v2_{replication:03d}_{serial:06d}"
            serial += 1
            generated.append(element)

    generated.sort(key=lambda element: (float(element.attrib["depart"]), element.attrib["id"]))
    root = ET.Element(source_root.tag, source_root.attrib)
    for child in source_root:
        if child.tag != vehicle_tag:
            root.append(deepcopy(child))
    for element in generated:
        root.append(element)
    output.parent.mkdir(parents=True, exist_ok=True)
    ET.register_namespace("xsi", "http://www.w3.org/2001/XMLSchema-instance")
    ET.ElementTree(root).write(output, encoding="utf-8", xml_declaration=True)

    realized_shares = sampled_counts / max(sampled_counts.sum(), 1)
    baseline_shares = base_counts / base_counts.sum()
    total_variation = 0.5 * float(np.abs(realized_shares - baseline_shares).sum())
    return {
        "target_demand_multiplier": round(demand_multiplier, 6),
        "base_total_trips": len(templates),
        "base_randomized_trips": len(stochastic),
        "fixed_schedule_trips": len(fixed),
        "generated_total_trips": len(generated),
        "generated_demand_multiplier": round(len(generated) / len(templates), 6),
        "baseline_effective_demand": round(len(templates) * demand_scale(network, period), 3),
        "unique_od_pairs": len(ods),
        "od_total_variation_distance": round(total_variation, 6),
        "departure_jitter_s": DEPARTURE_JITTER_S,
        "od_share_sigma": OD_SHARE_SIGMA,
        "route_sha256": sha256(output),
    }


def sumo_command(
    network: str,
    period: str,
    route: Path,
    add_file: Path | None,
    seed: int,
    tripinfo: Path,
    summary: Path,
) -> list[str]:
    if network == "Germany":
        cfg = config_file(network, period)
        assert cfg is not None
        cmd = ["sumo", "-c", str(cfg), "--route-files", str(route)]
    else:
        cmd = [
            "sumo",
            "-n",
            str(network_file(network)),
            "-r",
            str(route),
            "--begin",
            "0",
            "--end",
            "7200",
            "--time-to-teleport",
            "300",
        ]
    if add_file is not None:
        cmd.extend(["--additional-files", str(add_file)])
    cmd.extend(
        [
            "--seed",
            str(seed),
            "--no-step-log",
            "true",
            "--duration-log.disable",
            "true",
            "--tripinfo-output",
            str(tripinfo),
            "--summary-output",
            str(summary),
        ]
    )
    return cmd


def parse_tripinfo(path: Path) -> dict[str, object]:
    count = 0
    sums = defaultdict(float)
    attrs = {
        "avg_delay_s": "timeLoss",
        "avg_travel_time_s": "duration",
        "avg_waiting_time_s": "waitingTime",
        "avg_route_length_m": "routeLength",
    }
    for _, element in ET.iterparse(path, events=("end",)):
        if element.tag != "tripinfo":
            continue
        count += 1
        for key, attr in attrs.items():
            sums[key] += float(element.attrib.get(attr, "0"))
        element.clear()
    result: dict[str, object] = {"completed_vehicles": count}
    for key in attrs:
        result[key] = round(sums[key] / count, 6) if count else math.nan
    return result


def parse_final_summary(path: Path) -> dict[str, int]:
    last: dict[str, str] = {}
    for _, element in ET.iterparse(path, events=("end",)):
        if element.tag == "step":
            last = dict(element.attrib)
        element.clear()
    return {
        "loaded_vehicles": int(last.get("loaded", 0)),
        "inserted_vehicles": int(last.get("inserted", 0)),
        "running_at_end": int(last.get("running", 0)),
        "waiting_to_insert_at_end": int(last.get("waiting", 0)),
        "collisions": int(last.get("collisions", 0)),
        "teleports": int(last.get("teleports", 0)),
    }


def run_method(
    task: Task,
    method: str,
    method_dir: str,
    route: Path,
    demand: dict[str, object],
    work_dir: Path,
) -> dict[str, object]:
    slug = method_dir
    tripinfo = work_dir / f"{slug}.tripinfo.xml"
    summary = work_dir / f"{slug}.summary.xml"
    add_file = timing_file(task.network, task.period, method_dir)
    started = time.perf_counter()
    completed = subprocess.run(
        sumo_command(task.network, task.period, route, add_file, task.sumo_seed, tripinfo, summary),
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=360,
    )
    runtime = time.perf_counter() - started
    row: dict[str, object] = {
        "network": task.network,
        "period": task.period,
        "method": method,
        "replication": task.replication,
        "od_seed": task.od_seed,
        "sumo_seed": task.sumo_seed,
        **demand,
        "returncode": completed.returncode,
        "runtime_s": round(runtime, 4),
        "warning_lines": sum(1 for line in (completed.stdout + completed.stderr).splitlines() if "Warning" in line),
    }
    if completed.returncode == 0 and tripinfo.exists() and summary.exists():
        row.update(parse_tripinfo(tripinfo))
        row.update(parse_final_summary(summary))
        inserted = int(row.get("inserted_vehicles", 0))
        row["completion_rate"] = round(int(row["completed_vehicles"]) / inserted, 6) if inserted else math.nan
        baseline_effective = float(row["baseline_effective_demand"])
        row["loaded_definition_multiplier"] = round(
            int(row["loaded_vehicles"]) / float(row["base_total_trips"]), 6
        )
        row["inserted_demand_multiplier"] = round(inserted / baseline_effective, 6)
    else:
        row["error_tail"] = (completed.stdout + completed.stderr)[-1000:]
    for path in (tripinfo, summary):
        if path.exists():
            path.unlink()
    return row


def run_task(task: Task) -> tuple[list[dict[str, object]], dict[str, object]]:
    output_dir = Path(task.output_dir)
    work_dir = output_dir / "_work" / task.network.lower() / PERIOD_DIR[task.period] / f"rep_{task.replication:03d}"
    work_dir.mkdir(parents=True, exist_ok=True)
    route = work_dir / "randomized.rou.xml"
    demand = randomize_route_file(task.network, task.period, task.replication, task.od_seed, route)
    demand_row = {
        "network": task.network,
        "period": task.period,
        "replication": task.replication,
        "od_seed": task.od_seed,
        "sumo_seed": task.sumo_seed,
        **demand,
    }
    rows = []
    try:
        for method, method_dir in METHODS:
            rows.append(run_method(task, method, method_dir, route, demand, work_dir))
        inserted = [int(row.get("inserted_vehicles", 0)) for row in rows if int(row.get("returncode", 1)) == 0]
        if inserted:
            baseline_effective = float(demand["baseline_effective_demand"])
            demand_row["expected_effective_demand"] = round(
                float(demand["generated_demand_multiplier"]) * baseline_effective, 3
            )
            demand_row["inserted_vehicles_min"] = min(inserted)
            demand_row["inserted_vehicles_max"] = max(inserted)
            demand_row["inserted_multiplier_min"] = round(min(inserted) / baseline_effective, 6)
            demand_row["inserted_multiplier_mean"] = round(float(np.mean(inserted)) / baseline_effective, 6)
            demand_row["inserted_multiplier_max"] = round(max(inserted) / baseline_effective, 6)
    finally:
        if route.exists():
            route.unlink()
        try:
            work_dir.rmdir()
        except OSError:
            pass
    return rows, demand_row


def prepare_input_manifest(output_dir: Path) -> None:
    rows: list[dict[str, object]] = []
    timing_root = output_dir / "inputs" / "signal_timings"
    for network in NETWORKS:
        net = network_file(network)
        for period in PERIODS:
            route = source_route(network, period)
            cfg = config_file(network, period)
            rows.append(
                {
                    "network": network,
                    "period": period,
                    "method": "DEMAND_BASE",
                    "file_role": "network",
                    "source_path": str(net.relative_to(ROOT)),
                    "copied_path": "",
                    "sha256": sha256(net),
                }
            )
            rows.append(
                {
                    "network": network,
                    "period": period,
                    "method": "DEMAND_BASE",
                    "file_role": "base_route",
                    "source_path": str(route.relative_to(ROOT)),
                    "copied_path": "",
                    "sha256": sha256(route),
                }
            )
            if cfg is not None:
                rows.append(
                    {
                        "network": network,
                        "period": period,
                        "method": "DEMAND_BASE",
                        "file_role": "sumocfg",
                        "source_path": str(cfg.relative_to(ROOT)),
                        "copied_path": "",
                        "sha256": sha256(cfg),
                    }
                )
            for method, method_dir in METHODS:
                timing = timing_file(network, period, method_dir)
                if timing is None:
                    rows.append(
                        {
                            "network": network,
                            "period": period,
                            "method": method,
                            "file_role": "signal_timing_from_net_xml",
                            "source_path": str(net.relative_to(ROOT)),
                            "copied_path": "",
                            "sha256": sha256(net),
                        }
                    )
                    continue
                target = timing_root / NETWORK_DIR[network] / PERIOD_DIR[period] / method_dir / "signal_timing.add.xml"
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(timing, target)
                rows.append(
                    {
                        "network": network,
                        "period": period,
                        "method": method,
                        "file_role": "signal_timing",
                        "source_path": str(timing.relative_to(ROOT)),
                        "copied_path": str(target.relative_to(ROOT)),
                        "sha256": sha256(target),
                    }
                )
    write_csv(
        output_dir / "input_manifest.csv",
        rows,
        ["network", "period", "method", "file_role", "source_path", "copied_path", "sha256"],
    )


def mean_sd_ci(values: np.ndarray) -> tuple[float, float, float, float]:
    n = len(values)
    mean = float(values.mean())
    sd = float(values.std(ddof=1)) if n > 1 else 0.0
    half = float(stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n)) if n > 1 else 0.0
    return mean, sd, mean - half, mean + half


def aggregate_outputs(output_dir: Path) -> None:
    deduplicated: dict[tuple[str, str, str, int], dict[str, str]] = {}
    for row in read_csv(output_dir / "final_v2_replicates.csv"):
        key = (row["network"], row["period"], row["method"], int(row["replication"]))
        if key not in deduplicated or row.get("returncode") == "0":
            deduplicated[key] = row
    replicate_rows = [row for row in deduplicated.values() if row.get("returncode") == "0"]
    for row in replicate_rows:
        base_total = float(row["base_total_trips"])
        baseline_effective = float(row["baseline_effective_demand"])
        row["loaded_definition_multiplier"] = round(float(row["loaded_vehicles"]) / base_total, 6)
        row["inserted_demand_multiplier"] = round(float(row["inserted_vehicles"]) / baseline_effective, 6)
    replicate_rows.sort(key=lambda row: (NETWORKS.index(row["network"]), PERIODS.index(row["period"]), int(row["replication"]), [m for m, _ in METHODS].index(row["method"])))
    write_csv(output_dir / "final_v2_replicates.csv", replicate_rows, REPLICATE_FIELDS)
    metrics = ["avg_delay_s", "avg_travel_time_s", "avg_waiting_time_s"]
    grouped: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in replicate_rows:
        grouped[(row["network"], row["period"], row["method"])].append(row)

    summary_rows: list[dict[str, object]] = []
    for network in NETWORKS:
        for period in PERIODS:
            for method, _ in METHODS:
                rows = sorted(grouped[(network, period, method)], key=lambda row: int(row["replication"]))
                if not rows:
                    continue
                base = {
                    "network": network,
                    "period": period,
                    "method": method,
                    "n_simulations": len(rows),
                    "demand_multiplier_mean": round(float(np.mean([float(r["generated_demand_multiplier"]) for r in rows])), 6),
                    "demand_multiplier_sd": round(float(np.std([float(r["generated_demand_multiplier"]) for r in rows], ddof=1)), 6),
                    "generated_vehicles_mean": round(float(np.mean([float(r["generated_total_trips"]) for r in rows])), 3),
                    "completed_vehicles_mean": round(float(np.mean([float(r["completed_vehicles"]) for r in rows])), 3),
                    "completion_rate_mean": round(float(np.mean([float(r["completion_rate"]) for r in rows])), 6),
                }
                for metric in metrics:
                    values = np.array([float(row[metric]) for row in rows], dtype=float)
                    mean, sd, low, high = mean_sd_ci(values)
                    base[f"{metric}_mean"] = round(mean, 3)
                    base[f"{metric}_sd"] = round(sd, 3)
                    base[f"{metric}_ci95_low"] = round(low, 3)
                    base[f"{metric}_ci95_high"] = round(high, 3)
                summary_rows.append(base)
    summary_fields = list(summary_rows[0]) if summary_rows else []
    write_csv(output_dir / "final_v2_random.csv", summary_rows, summary_fields)

    wide_fields = ["Network", "Period", *[method for method, _ in METHODS]]
    for metric, filename in [
        ("avg_delay_s", "final_v2_random_delay_wide.csv"),
        ("avg_travel_time_s", "final_v2_random_travel_time_wide.csv"),
    ]:
        wide_rows = []
        for network in NETWORKS:
            for period in PERIODS:
                out: dict[str, object] = {"Network": network, "Period": period}
                for method, _ in METHODS:
                    row = next(
                        (r for r in summary_rows if r["network"] == network and r["period"] == period and r["method"] == method),
                        None,
                    )
                    if row:
                        out[method] = (
                            f"{row[f'{metric}_mean']:.3f} +/- {row[f'{metric}_sd']:.3f} "
                            f"[{row[f'{metric}_ci95_low']:.3f}, {row[f'{metric}_ci95_high']:.3f}]"
                        )
                wide_rows.append(out)
        write_csv(output_dir / filename, wide_rows, wide_fields)

    significance_rows = []
    for network in NETWORKS:
        for period in PERIODS:
            proposed = {int(r["replication"]): r for r in grouped[(network, period, "Proposed")]}
            for method, _ in METHODS:
                if method == "Proposed":
                    continue
                comparison = {int(r["replication"]): r for r in grouped[(network, period, method)]}
                common = sorted(set(proposed) & set(comparison))
                if not common:
                    continue
                for metric in metrics[:2]:
                    differences = np.array([float(comparison[i][metric]) - float(proposed[i][metric]) for i in common])
                    mean, sd, low, high = mean_sd_ci(differences)
                    t_result = stats.ttest_rel(
                        [float(comparison[i][metric]) for i in common],
                        [float(proposed[i][metric]) for i in common],
                    )
                    significance_rows.append(
                        {
                            "network": network,
                            "period": period,
                            "metric": metric,
                            "comparison": f"{method} - Proposed",
                            "n_paired_simulations": len(common),
                            "paired_difference_mean_s": round(mean, 3),
                            "paired_difference_sd_s": round(sd, 3),
                            "paired_difference_ci95_low_s": round(low, 3),
                            "paired_difference_ci95_high_s": round(high, 3),
                            "paired_t_statistic": round(float(t_result.statistic), 6),
                            "paired_p_two_sided": round(float(t_result.pvalue), 9),
                            "significant_at_0.05": bool(t_result.pvalue < 0.05),
                            "note": "positive difference means Proposed has the lower metric",
                        }
                    )
    write_csv(
        output_dir / "final_v2_random_significance.csv",
        significance_rows,
        list(significance_rows[0]) if significance_rows else [],
    )

    demand_rows_by_key: dict[tuple[str, str, int], dict[str, object]] = {
        (row["network"], row["period"], int(row["replication"])): row
        for row in read_csv(output_dir / "final_v2_demand_replicates.csv")
    }
    replicate_by_demand: dict[tuple[str, str, int], list[dict[str, str]]] = defaultdict(list)
    for row in replicate_rows:
        replicate_by_demand[(row["network"], row["period"], int(row["replication"]))].append(row)
    for key, row in demand_rows_by_key.items():
        case_rows = replicate_by_demand[key]
        inserted = [int(r["inserted_vehicles"]) for r in case_rows]
        baseline_effective = float(row["baseline_effective_demand"])
        row["expected_effective_demand"] = round(
            float(row["generated_demand_multiplier"]) * baseline_effective, 3
        )
        row["inserted_vehicles_min"] = min(inserted)
        row["inserted_vehicles_max"] = max(inserted)
        row["inserted_multiplier_min"] = round(min(inserted) / baseline_effective, 6)
        row["inserted_multiplier_mean"] = round(float(np.mean(inserted)) / baseline_effective, 6)
        row["inserted_multiplier_max"] = round(max(inserted) / baseline_effective, 6)
    demand_rows = sorted(
        demand_rows_by_key.values(),
        key=lambda row: (NETWORKS.index(row["network"]), PERIODS.index(row["period"]), int(row["replication"])),
    )
    write_csv(output_dir / "final_v2_demand_replicates.csv", demand_rows, DEMAND_FIELDS)


def write_method_note(output_dir: Path, replications: int) -> None:
    text = f"""# final_v2 stochastic simulation method

Each reported network-period-method result is based on {replications} independent SUMO simulations rather than resampling vehicles from one saved tripinfo file.

For each network-period replication, a total-demand multiplier is drawn from Uniform({DEMAND_LOW:.2f}, {DEMAND_HIGH:.2f}). The empirical joint origin-destination distribution in the original route file is retained as the center of the sampling distribution. OD-cell shares receive independent Normal(1, {OD_SHARE_SIGMA:.2f}) multiplicative perturbations truncated to [{OD_SHARE_FACTOR_LOW:.2f}, {OD_SHARE_FACTOR_HIGH:.2f}], renormalized, and sampled with a multinomial draw. Individual route/trip templates are then sampled with replacement within each OD cell. Passenger departure times receive triangular jitter bounded by +/-{DEPARTURE_JITTER_S:.0f} s; scheduled Ingolstadt buses remain fixed.

The eight signal-control methods use the same randomized route file and SUMO seed within each network-period-replication (a paired common-random-numbers design). All network files, period windows, signal timing XML files, vehicle definitions, routing behavior, and teleport settings are unchanged from results/final_v1. SUMO is called with an explicit, reproducible --seed for every run. Temporary tripinfo and summary XML files are parsed and deleted immediately; all run-level metrics and demand realizations are retained in CSV.

The 90%-110% demand envelope is a transparent study sensitivity assumption, not a SUMO default. SUMO documents explicit seeds, repeated-seed runs, stochastic demand, and OD-based trip generation. FHWA microsimulation guidance recommends multiple random-seed repetitions, confidence intervals, paired alternative comparisons, and demand sensitivity testing.

Sources:

- https://sumo.dlr.de/docs/Simulation/Randomness.html
- https://sumo.dlr.de/docs/Tools/Trip.html
- https://ops.fhwa.dot.gov/trafficanalysistools/tat_vol3/sect6.htm
- https://ops.fhwa.dot.gov/trafficanalysistools/tat_vol3/sectapp_b.htm
"""
    (output_dir / "random_simulation_method.md").write_text(text, encoding="utf-8")


def parse_selection(raw: str, allowed: list[str]) -> list[str]:
    if raw.lower() == "all":
        return allowed
    selected = [value.strip() for value in raw.split(",") if value.strip()]
    unknown = sorted(set(selected) - set(allowed))
    if unknown:
        raise ValueError(f"Unknown selection: {unknown}")
    return selected


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--replications", type=int, default=200)
    parser.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 4) - 2)))
    parser.add_argument("--networks", default="all", help="all or comma-separated display labels")
    parser.add_argument("--periods", default="all", help="all or comma-separated display labels")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()

    output_dir = args.output.resolve()
    if args.fresh and output_dir.exists():
        if output_dir.parent != (ROOT / "results").resolve():
            raise ValueError(f"Refusing to remove unexpected output path: {output_dir}")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    prepare_input_manifest(output_dir)
    write_method_note(output_dir, args.replications)

    networks = parse_selection(args.networks, NETWORKS)
    periods = parse_selection(args.periods, PERIODS)
    demand_csv = output_dir / "final_v2_demand_replicates.csv"
    replicate_csv = output_dir / "final_v2_replicates.csv"
    successful: dict[tuple[str, str, int], set[str]] = defaultdict(set)
    for row in read_csv(replicate_csv):
        if row.get("returncode") == "0":
            successful[(row["network"], row["period"], int(row["replication"]))].add(row["method"])
    completed_keys = {key for key, methods in successful.items() if len(methods) == len(METHODS)}
    tasks = []
    for network_idx, network in enumerate(NETWORKS):
        if network not in networks:
            continue
        for period_idx, period in enumerate(PERIODS):
            if period not in periods:
                continue
            for replication in range(1, args.replications + 1):
                key = (network, period, replication)
                if key in completed_keys:
                    continue
                seed = BASE_SEED + network_idx * 100_000 + period_idx * 10_000 + replication
                tasks.append(Task(network, period, replication, seed, seed + 5_000_000, str(output_dir)))

    total = len(tasks)
    started = time.perf_counter()
    failures = 0
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(run_task, task): task for task in tasks}
        for index, future in enumerate(as_completed(futures), start=1):
            task = futures[future]
            try:
                rows, demand_row = future.result()
                append_csv(replicate_csv, rows, REPLICATE_FIELDS)
                task_failures = sum(int(row.get("returncode", 1)) != 0 for row in rows)
                if task_failures == 0:
                    append_csv(demand_csv, [demand_row], DEMAND_FIELDS)
                failures += task_failures
            except Exception as exc:
                failures += len(METHODS)
                error_path = output_dir / "failures.jsonl"
                with error_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps({**task.__dict__, "error": repr(exc)}) + "\n")
            if index == 1 or index % 10 == 0 or index == total:
                elapsed = time.perf_counter() - started
                rate = index / elapsed if elapsed else 0.0
                remaining = (total - index) / rate if rate else 0.0
                print(
                    f"completed replication groups {index}/{total}; failures={failures}; "
                    f"elapsed={elapsed / 60:.1f} min; eta={remaining / 60:.1f} min",
                    flush=True,
                )

    aggregate_outputs(output_dir)
    print(f"Wrote final_v2 outputs to {output_dir}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
