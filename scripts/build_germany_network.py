from __future__ import annotations

import copy
import csv
import heapq
import json
import math
import subprocess
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "germany_ingolstadt21"
SCENARIO_DIR = DATA_DIR / "scenarios"
RESULTS_DIR = ROOT / "results" / "germany_ingolstadt21"
DOCS_DIR = ROOT / "docs"
ROUTED_BASE = DATA_DIR / "routes_routed_base.rou.xml"

SUMO_RL_BASE = (
    "https://raw.githubusercontent.com/LucasAlegre/sumo-rl/main/"
    "sumo_rl/nets/RESCO/ingolstadt21"
)

SOURCE_FILES = {
    "ingolstadt21.net.xml": f"{SUMO_RL_BASE}/ingolstadt21.net.xml",
    "ingolstadt21.rou.xml": f"{SUMO_RL_BASE}/ingolstadt21.rou.xml",
    "ingolstadt21.sumocfg": f"{SUMO_RL_BASE}/ingolstadt21.sumocfg",
}

TOD_SCENARIOS = [
    {
        "scenario": "am_peak",
        "hours": "06:00-09:00",
        "representative_start_s": 6 * 3600,
        "representative_end_s": 7 * 3600,
        "paper_demand_level": "high inbound",
        "demand_direction": "inbound",
        "paper_basis": "High inbound traffic demand during 6:00-9:00.",
        "relative_demand": 1.00,
    },
    {
        "scenario": "midday",
        "hours": "10:00-14:00",
        "representative_start_s": 10 * 3600,
        "representative_end_s": 11 * 3600,
        "paper_demand_level": "moderate",
        "demand_direction": "balanced",
        "paper_basis": "Moderate traffic demand during 10:00-14:00.",
        "relative_demand": 0.70,
    },
    {
        "scenario": "pm_peak",
        "hours": "15:00-18:00",
        "representative_start_s": 16 * 3600,
        "representative_end_s": 17 * 3600,
        "paper_demand_level": "high outbound",
        "demand_direction": "outbound",
        "paper_basis": "High outbound traffic demand during 15:00-18:00.",
        "relative_demand": 1.00,
    },
    {
        "scenario": "off_peak",
        "hours": "19:00-05:00",
        "representative_start_s": 19 * 3600,
        "representative_end_s": 20 * 3600,
        "paper_demand_level": "low",
        "demand_direction": "low",
        "paper_basis": "Low traffic demand during 19:00-5:00.",
        "relative_demand": 0.35,
    },
]

PAPER_PERFORMANCE_ROWS = [
    {"metric": "travel_time_s_per_vehicle", "strategy": "Fixed-Time Uncoordinated Plan", "am_peak": 246.2, "midday": 234.5, "pm_peak": 258.6, "off_peak": 210.5},
    {"metric": "travel_time_s_per_vehicle", "strategy": "Base Adaptive Signal Control", "am_peak": 262.9, "midday": 259.2, "pm_peak": 286.1, "off_peak": 224.2},
    {"metric": "travel_time_s_per_vehicle", "strategy": "Major Corridor Maxband", "am_peak": 222.7, "midday": 219.0, "pm_peak": 240.8, "off_peak": 194.3},
    {"metric": "travel_time_s_per_vehicle", "strategy": "Major Corridor Multiband", "am_peak": 220.6, "midday": 219.3, "pm_peak": 233.6, "off_peak": 193.7},
    {"metric": "travel_time_s_per_vehicle", "strategy": "Network Progression", "am_peak": 236.0, "midday": 222.4, "pm_peak": 252.1, "off_peak": 201.0},
    {"metric": "travel_time_s_per_vehicle", "strategy": "Proposed Partition-Based Timing", "am_peak": 203.5, "midday": 200.0, "pm_peak": 221.0, "off_peak": 184.3},
    {"metric": "delay_s_per_vehicle", "strategy": "Fixed-Time Uncoordinated Plan", "am_peak": 104.4, "midday": 97.2, "pm_peak": 119.8, "off_peak": 69.8},
    {"metric": "delay_s_per_vehicle", "strategy": "Base Adaptive Signal Control", "am_peak": 119.9, "midday": 116.2, "pm_peak": 141.5, "off_peak": 84.9},
    {"metric": "delay_s_per_vehicle", "strategy": "Major Corridor Maxband", "am_peak": 79.6, "midday": 76.1, "pm_peak": 96.1, "off_peak": 55.2},
    {"metric": "delay_s_per_vehicle", "strategy": "Major Corridor Multiband", "am_peak": 77.7, "midday": 76.4, "pm_peak": 89.5, "off_peak": 54.6},
    {"metric": "delay_s_per_vehicle", "strategy": "Network Progression", "am_peak": 97.7, "midday": 88.2, "pm_peak": 115.5, "off_peak": 64.3},
    {"metric": "delay_s_per_vehicle", "strategy": "Proposed Partition-Based Timing", "am_peak": 63.7, "midday": 60.6, "pm_peak": 78.8, "off_peak": 49.4},
]


@dataclass(frozen=True)
class Signal:
    signal_id: str
    junction_id: str
    x: float
    y: float
    cycle_length_s: float
    effective_green_s: float
    phase_count: int


@dataclass(frozen=True)
class Edge:
    source: str
    target: str
    distance_m: float


def seconds_to_hhmm(seconds: int) -> str:
    seconds = seconds % (24 * 3600)
    return f"{seconds // 3600:02d}:{(seconds % 3600) // 60:02d}"


def scenario_public_view(scenario: dict) -> dict:
    return {
        "scenario": scenario["scenario"],
        "hours": scenario["hours"],
        "representative_window": (
            f"{seconds_to_hhmm(int(scenario['representative_start_s']))}-"
            f"{seconds_to_hhmm(int(scenario['representative_end_s']))}"
        ),
        "paper_demand_level": scenario["paper_demand_level"],
        "demand_direction": scenario["demand_direction"],
        "paper_basis": scenario["paper_basis"],
        "relative_demand": scenario["relative_demand"],
    }


def download_sources() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for filename, url in SOURCE_FILES.items():
        target = DATA_DIR / filename
        if target.exists() and target.stat().st_size > 0:
            continue
        with urllib.request.urlopen(url, timeout=60) as response:
            target.write_bytes(response.read())


def ensure_routed_base() -> None:
    command = [
        "duarouter",
        "-n",
        str(DATA_DIR / "ingolstadt21.net.xml"),
        "-r",
        str(DATA_DIR / "ingolstadt21.rou.xml"),
        "-o",
        str(ROUTED_BASE),
        "--ignore-errors",
        "true",
        "--no-step-log",
        "true",
    ]
    completed = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
    if completed.returncode != 0:
        raise RuntimeError(
            "duarouter failed while generating routed base demand:\n"
            + completed.stdout
            + completed.stderr
        )
    alt_path = ROUTED_BASE.with_name(ROUTED_BASE.name.replace(".rou.xml", ".rou.alt.xml"))
    if alt_path.exists():
        alt_path.unlink()


def parse_network() -> tuple[dict[str, Signal], list[Edge], dict[str, int]]:
    tree = ET.parse(DATA_DIR / "ingolstadt21.net.xml")
    root = tree.getroot()

    tl_logic = {}
    for logic in root.findall("tlLogic"):
        durations = [float(phase.attrib.get("duration", "0")) for phase in logic.findall("phase")]
        green_durations = [
            float(phase.attrib.get("duration", "0"))
            for phase in logic.findall("phase")
            if "G" in phase.attrib.get("state", "") or "g" in phase.attrib.get("state", "")
        ]
        cycle = sum(durations) or 60.0
        tl_logic[logic.attrib["id"]] = {
            "cycle": cycle,
            "green": sum(green_durations) if green_durations else cycle * 0.5,
            "phase_count": len(durations),
        }

    junctions = {}
    signal_junctions: dict[str, ET.Element] = {}
    for junction in root.findall("junction"):
        jid = junction.attrib["id"]
        junctions[jid] = junction
        signal_id = junction.attrib.get("tl", jid)
        if signal_id in tl_logic:
            signal_junctions[signal_id] = junction

    for connection in root.findall("connection"):
        signal_id = connection.attrib.get("tl")
        via = connection.attrib.get("via", "")
        if not signal_id or signal_id not in tl_logic or signal_id in signal_junctions or not via:
            continue
        junction_id = via.lstrip(":").rsplit("_", 2)[0]
        if junction_id in junctions:
            signal_junctions[signal_id] = junctions[junction_id]

    signals: dict[str, Signal] = {}
    for signal_id, timing in tl_logic.items():
        junction = signal_junctions.get(signal_id)
        if junction is None:
            junction = junctions.get(signal_id)
        if junction is None:
            continue
        signals[signal_id] = Signal(
            signal_id=signal_id,
            junction_id=junction.attrib["id"],
            x=float(junction.attrib["x"]),
            y=float(junction.attrib["y"]),
            cycle_length_s=timing["cycle"],
            effective_green_s=timing["green"],
            phase_count=timing["phase_count"],
        )

    if len(signals) != len(tl_logic):
        missing = sorted(set(tl_logic) - set(signals))
        raise RuntimeError(f"Unable to locate junction geometry for signal programs: {missing}")

    junction_to_signal = {signal.junction_id: signal.signal_id for signal in signals.values()}
    graph: dict[str, list[tuple[str, float]]] = {jid: [] for jid in junctions}
    network_counts = {"edges": 0, "lanes": 0, "junctions": len(junctions)}
    for edge in root.findall("edge"):
        if edge.attrib.get("function") == "internal":
            continue
        from_junction = edge.attrib.get("from")
        to_junction = edge.attrib.get("to")
        if not from_junction or not to_junction:
            continue
        lanes = edge.findall("lane")
        network_counts["edges"] += 1
        network_counts["lanes"] += len(lanes)
        length = max((float(lane.attrib.get("length", "0")) for lane in lanes), default=0.0)
        if length <= 0:
            a = junctions[from_junction]
            b = junctions[to_junction]
            length = math.dist(
                (float(a.attrib["x"]), float(a.attrib["y"])),
                (float(b.attrib["x"]), float(b.attrib["y"])),
            )
        graph.setdefault(from_junction, []).append((to_junction, length))
        graph.setdefault(to_junction, []).append((from_junction, length))

    signal_edges = shortest_signal_adjacency(graph, junction_to_signal)
    network_counts["traffic_signals"] = len(signals)
    network_counts["signal_links"] = len(signal_edges)
    return signals, signal_edges, network_counts


def shortest_signal_adjacency(
    graph: dict[str, list[tuple[str, float]]], junction_to_signal: dict[str, str]
) -> list[Edge]:
    found: dict[tuple[str, str], float] = {}
    for start_junction, start_signal in junction_to_signal.items():
        heap = [(0.0, start_junction)]
        best = {start_junction: 0.0}
        while heap:
            distance, node = heapq.heappop(heap)
            if distance > best[node]:
                continue
            if node != start_junction and node in junction_to_signal:
                other_signal = junction_to_signal[node]
                key = tuple(sorted((start_signal, other_signal)))
                if key[0] != key[1]:
                    found[key] = min(found.get(key, float("inf")), distance)
                continue
            for neighbor, length in graph.get(node, []):
                new_distance = distance + length
                if new_distance < best.get(neighbor, float("inf")) and new_distance <= 1200:
                    best[neighbor] = new_distance
                    heapq.heappush(heap, (new_distance, neighbor))
    return [Edge(source=a, target=b, distance_m=round(d, 2)) for (a, b), d in sorted(found.items())]


def parse_routes() -> dict[str, int]:
    tree = ET.parse(DATA_DIR / "ingolstadt21.rou.xml")
    hourly = {f"{hour:02d}:00-{hour + 1:02d}:00": 0 for hour in range(24)}
    for vehicle in list(tree.getroot().findall("vehicle")) + list(tree.getroot().findall("trip")):
        depart = float(vehicle.attrib.get("depart", "0"))
        hour = min(23, int(depart // 3600))
        hourly[f"{hour:02d}:00-{hour + 1:02d}:00"] += 1
    for flow in tree.getroot().findall("flow"):
        begin = float(flow.attrib.get("begin", "0"))
        end = float(flow.attrib.get("end", str(begin)))
        if "number" in flow.attrib:
            count = int(float(flow.attrib["number"]))
        elif "vehsPerHour" in flow.attrib:
            count = int(round(float(flow.attrib["vehsPerHour"]) * max(0.0, end - begin) / 3600.0))
        else:
            count = 0
        if count:
            hour = min(23, int(begin // 3600))
            hourly[f"{hour:02d}:00-{hour + 1:02d}:00"] += count
    return hourly


def parse_network_edge_junctions() -> dict[str, tuple[str | None, str | None]]:
    tree = ET.parse(DATA_DIR / "ingolstadt21.net.xml")
    edge_junctions = {}
    for edge in tree.getroot().findall("edge"):
        if edge.attrib.get("function") == "internal":
            continue
        edge_junctions[edge.attrib["id"]] = (edge.attrib.get("from"), edge.attrib.get("to"))
    return edge_junctions


def derive_signal_pair_flows(signals: dict[str, Signal]) -> dict[tuple[str, str], int]:
    junction_to_signal = {signal.junction_id: signal.signal_id for signal in signals.values()}
    edge_junctions = parse_network_edge_junctions()
    flows: dict[tuple[str, str], int] = {}
    tree = ET.parse(ROUTED_BASE)
    for vehicle in tree.getroot().findall("vehicle"):
        route = vehicle.find("route")
        if route is None:
            continue
        signal_sequence: list[str] = []
        for edge_id in route.attrib.get("edges", "").split():
            for junction_id in edge_junctions.get(edge_id, (None, None)):
                signal_id = junction_to_signal.get(junction_id)
                if signal_id and (not signal_sequence or signal_sequence[-1] != signal_id):
                    signal_sequence.append(signal_id)
        for source, target in zip(signal_sequence, signal_sequence[1:]):
            if source == target:
                continue
            flows[(source, target)] = flows.get((source, target), 0) + 1
    return flows


def scenario_link_demands(
    signals: dict[str, Signal],
    signal_edges: list[Edge],
    directed_flows: dict[tuple[str, str], int],
) -> dict[str, dict[tuple[str, str], dict]]:
    centroid_x = sum(signal.x for signal in signals.values()) / len(signals)
    centroid_y = sum(signal.y for signal in signals.values()) / len(signals)

    def is_inbound(source: str, target: str) -> bool:
        source_dist = math.dist((signals[source].x, signals[source].y), (centroid_x, centroid_y))
        target_dist = math.dist((signals[target].x, signals[target].y), (centroid_x, centroid_y))
        return target_dist < source_dist

    base_totals = [
        directed_flows.get((edge.source, edge.target), 0)
        + directed_flows.get((edge.target, edge.source), 0)
        for edge in signal_edges
    ]
    positive_totals = sorted(total for total in base_totals if total > 0)
    demand_scale = positive_totals[int(0.70 * (len(positive_totals) - 1))] if positive_totals else 1

    scenario_demands: dict[str, dict[tuple[str, str], dict]] = {}
    for scenario in TOD_SCENARIOS:
        scenario_name = scenario["scenario"]
        link_rows: dict[tuple[str, str], dict] = {}
        for edge in signal_edges:
            flow_ab = directed_flows.get((edge.source, edge.target), 0)
            flow_ba = directed_flows.get((edge.target, edge.source), 0)
            inbound_ab = is_inbound(edge.source, edge.target)
            inbound_ba = is_inbound(edge.target, edge.source)

            if scenario["demand_direction"] == "inbound":
                weighted_flow = (
                    flow_ab * (1.70 if inbound_ab else 0.35)
                    + flow_ba * (1.70 if inbound_ba else 0.35)
                )
            elif scenario["demand_direction"] == "outbound":
                weighted_flow = (
                    flow_ab * (0.35 if inbound_ab else 1.70)
                    + flow_ba * (0.35 if inbound_ba else 1.70)
                )
            elif scenario["demand_direction"] == "balanced":
                weighted_flow = (flow_ab + flow_ba) * 0.75
            else:
                weighted_flow = (flow_ab + flow_ba) * 0.25

            demand_multiplier = (
                min(2.50, weighted_flow / max(demand_scale, 1) * 1.50)
                if weighted_flow > 0
                else 0.0
            )
            link_rows[(edge.source, edge.target)] = {
                "scenario": scenario_name,
                "from": edge.source,
                "to": edge.target,
                "flow_from_to": flow_ab,
                "flow_to_from": flow_ba,
                "from_to_direction": "inbound" if inbound_ab else "outbound",
                "to_from_direction": "inbound" if inbound_ba else "outbound",
                "weighted_flow": round(weighted_flow, 3),
                "demand_multiplier": round(demand_multiplier, 6),
            }
        scenario_demands[scenario_name] = link_rows
    return scenario_demands


def route_departure_window() -> tuple[float, float]:
    tree = ET.parse(DATA_DIR / "ingolstadt21.rou.xml")
    times: list[float] = []
    for element in tree.getroot():
        for attr in ("depart", "begin", "end"):
            if attr in element.attrib:
                times.append(float(element.attrib[attr]))
    if not times:
        raise RuntimeError("No departure times found in RESCO route file.")
    return min(times), max(times)


def write_sumo_scenarios() -> list[dict]:
    SCENARIO_DIR.mkdir(parents=True, exist_ok=True)
    base_tree = ET.parse(DATA_DIR / "ingolstadt21.rou.xml")
    base_begin, base_end = route_departure_window()
    generated = []

    for scenario in TOD_SCENARIOS:
        shifted_tree = copy.deepcopy(base_tree)
        offset = float(scenario["representative_start_s"]) - base_begin
        for element in shifted_tree.getroot():
            for attr in ("depart", "begin", "end"):
                if attr in element.attrib:
                    shifted = float(element.attrib[attr]) + offset
                    element.attrib[attr] = f"{shifted:.2f}"

        scenario_name = scenario["scenario"]
        route_name = f"ingolstadt21_{scenario_name}.rou.xml"
        cfg_name = f"ingolstadt21_{scenario_name}.sumocfg"
        route_path = SCENARIO_DIR / route_name
        cfg_path = SCENARIO_DIR / cfg_name
        shifted_tree.write(route_path, encoding="utf-8", xml_declaration=True)

        cfg = ET.Element("configuration")
        input_node = ET.SubElement(cfg, "input")
        ET.SubElement(input_node, "net-file", value="../ingolstadt21.net.xml")
        ET.SubElement(input_node, "route-files", value=route_name)
        time_node = ET.SubElement(cfg, "time")
        ET.SubElement(time_node, "begin", value=str(int(scenario["representative_start_s"])))
        ET.SubElement(time_node, "end", value=str(int(scenario["representative_end_s"])))
        processing_node = ET.SubElement(cfg, "processing")
        ET.SubElement(processing_node, "scale", value=str(scenario["relative_demand"]))
        ET.SubElement(processing_node, "scale-suffix", value=f".{scenario_name}")
        ET.ElementTree(cfg).write(cfg_path, encoding="utf-8", xml_declaration=True)

        generated.append(
            {
                "scenario": scenario_name,
                "sumocfg": str(cfg_path.relative_to(ROOT)),
                "route_file": str(route_path.relative_to(ROOT)),
                "source_route_window_s": f"{base_begin:.0f}-{base_end:.0f}",
                "representative_start_s": scenario["representative_start_s"],
                "representative_end_s": scenario["representative_end_s"],
                "sumo_scale": scenario["relative_demand"],
            }
        )
    return generated


def scn_weight(signal_a: Signal, signal_b: Signal, distance_m: float, demand_multiplier: float) -> float:
    dmax = 800.0
    eta = 0.5
    common_cycle = max(signal_a.cycle_length_s, signal_b.cycle_length_s, 1.0)
    green_band = min(signal_a.effective_green_s, signal_b.effective_green_s) * 3600.0 / common_cycle
    benefit = green_band * max(0.0, 1.0 - distance_m / dmax) * demand_multiplier
    drawback = abs(signal_a.cycle_length_s - signal_b.cycle_length_s) * 3600.0 / common_cycle
    return round(benefit - eta * drawback, 3)


def enumerate_partitions(
    signals: dict[str, Signal], edges: list[Edge], link_demands: dict[tuple[str, str], dict]
) -> tuple[list[dict], list[dict]]:
    signal_ids = sorted(signals)
    node_index = {node: idx for idx, node in enumerate(signal_ids)}
    adjacency: dict[str, set[str]] = {node: set() for node in signal_ids}
    edge_weights: dict[tuple[str, str], float] = {}

    for edge in edges:
        demand = link_demands[(edge.source, edge.target)]
        weight = scn_weight(
            signals[edge.source],
            signals[edge.target],
            edge.distance_m,
            float(demand["demand_multiplier"]),
        )
        if weight <= 0:
            continue
        adjacency[edge.source].add(edge.target)
        adjacency[edge.target].add(edge.source)
        edge_weights[tuple(sorted((edge.source, edge.target)))] = weight

    candidates: dict[tuple[str, tuple[str, ...]], dict] = {}
    for node in signal_ids:
        candidates[("K1", (node,))] = {
            "type": "K1",
            "signals": [node],
            "weight": 0.0,
            "description": "isolated signal timing",
        }

    def path_weight(path: tuple[str, ...]) -> float:
        return round(
            sum(edge_weights[tuple(sorted((path[i], path[i + 1])))] for i in range(len(path) - 1)), 3
        )

    def add_path(path: tuple[str, ...]) -> None:
        canonical = min(path, tuple(reversed(path)))
        if len(canonical) >= 2:
            candidates[("P", canonical)] = {
                "type": f"P{len(canonical)}",
                "signals": list(canonical),
                "weight": path_weight(canonical),
                "description": "arterial progression",
            }

    def dfs(path: list[str]) -> None:
        if 2 <= len(path) <= 5:
            add_path(tuple(path))
        if len(path) == 5:
            return
        for nxt in sorted(adjacency[path[-1]]):
            if nxt not in path:
                dfs(path + [nxt])

    for node in signal_ids:
        dfs([node])

    for cycle in enumerate_cycles(adjacency, 3) + enumerate_cycles(adjacency, 4):
        candidates[(f"C{len(cycle)}", cycle)] = {
            "type": f"C{len(cycle)}",
            "signals": list(cycle),
            "weight": cycle_weight(cycle, edge_weights),
            "description": "network progression",
        }

    selected = solve_exact_cover(signal_ids, list(candidates.values()), node_index)
    scn_edges = [
        {
            "from": a,
            "to": b,
            "weight": weight,
            "demand_multiplier": link_demands[(a, b)]["demand_multiplier"]
            if (a, b) in link_demands
            else link_demands[(b, a)]["demand_multiplier"],
            "flow_from_to": link_demands[(a, b)]["flow_from_to"]
            if (a, b) in link_demands
            else link_demands[(b, a)]["flow_to_from"],
            "flow_to_from": link_demands[(a, b)]["flow_to_from"]
            if (a, b) in link_demands
            else link_demands[(b, a)]["flow_from_to"],
            "weighted_flow": link_demands[(a, b)]["weighted_flow"]
            if (a, b) in link_demands
            else link_demands[(b, a)]["weighted_flow"],
            "distance_m": next(
                edge.distance_m
                for edge in edges
                if tuple(sorted((edge.source, edge.target))) == tuple(sorted((a, b)))
            ),
        }
        for (a, b), weight in sorted(edge_weights.items())
    ]
    return selected, scn_edges


def enumerate_cycles(adjacency: dict[str, set[str]], size: int) -> list[tuple[str, ...]]:
    cycles: set[tuple[str, ...]] = set()
    for start in sorted(adjacency):
        def dfs(path: list[str]) -> None:
            if len(path) == size:
                if start in adjacency[path[-1]]:
                    cycles.add(canonical_cycle(tuple(path)))
                return
            for nxt in sorted(adjacency[path[-1]]):
                if nxt <= start or nxt in path:
                    continue
                dfs(path + [nxt])

        dfs([start])
    return sorted(cycles)


def canonical_cycle(cycle: tuple[str, ...]) -> tuple[str, ...]:
    variants = []
    nodes = list(cycle)
    for seq in (nodes, list(reversed(nodes))):
        for idx in range(len(seq)):
            variants.append(tuple(seq[idx:] + seq[:idx]))
    return min(variants)


def cycle_weight(cycle: tuple[str, ...], edge_weights: dict[tuple[str, str], float]) -> float:
    total = 0.0
    for idx, node in enumerate(cycle):
        nxt = cycle[(idx + 1) % len(cycle)]
        total += edge_weights[tuple(sorted((node, nxt)))]
    return round(total, 3)


def solve_exact_cover(signal_ids: list[str], candidates: list[dict], node_index: dict[str, int]) -> list[dict]:
    by_first_node: dict[int, list[dict]] = {idx: [] for idx in range(len(signal_ids))}
    for candidate in candidates:
        mask = 0
        for signal_id in candidate["signals"]:
            mask |= 1 << node_index[signal_id]
        candidate["mask"] = mask
        first = min(node_index[signal_id] for signal_id in candidate["signals"])
        by_first_node[first].append(candidate)

    full_mask = (1 << len(signal_ids)) - 1
    memo: dict[int, tuple[float, list[dict]]] = {}

    def dp(mask: int) -> tuple[float, list[dict]]:
        if mask == full_mask:
            return 0.0, []
        if mask in memo:
            return memo[mask]
        first_uncovered = next(idx for idx in range(len(signal_ids)) if not mask & (1 << idx))
        best_score = -float("inf")
        best_groups: list[dict] = []
        for candidate in by_first_node[first_uncovered]:
            if candidate["mask"] & mask:
                continue
            score, groups = dp(mask | candidate["mask"])
            score += candidate["weight"]
            if score > best_score:
                best_score = score
                cleaned = {
                    key: value
                    for key, value in candidate.items()
                    if key in {"type", "signals", "weight", "description"}
                }
                best_groups = [cleaned] + groups
        memo[mask] = (best_score, best_groups)
        return memo[mask]

    return dp(0)[1]


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_partition_group_csv(partitions: dict[str, list[dict]]) -> None:
    for scenario, groups in partitions.items():
        rows = []
        for idx, group in enumerate(groups, start=1):
            rows.append(
                {
                    "group_id": f"G{idx}",
                    "motif_type": group["type"],
                    "description": group["description"],
                    "weight": group["weight"],
                    "signals": "|".join(group["signals"]),
                }
            )
        write_csv(
            RESULTS_DIR / f"partition_groups_{scenario}.csv",
            rows,
            ["group_id", "motif_type", "description", "weight", "signals"],
        )


def extract_network_edge_geometry() -> list[tuple[float, float, float, float]]:
    tree = ET.parse(DATA_DIR / "ingolstadt21.net.xml")
    root = tree.getroot()
    junctions = {
        junction.attrib["id"]: (float(junction.attrib["x"]), float(junction.attrib["y"]))
        for junction in root.findall("junction")
    }
    rows = []
    for edge in root.findall("edge"):
        if edge.attrib.get("function") == "internal":
            continue
        from_id = edge.attrib.get("from")
        to_id = edge.attrib.get("to")
        if from_id in junctions and to_id in junctions:
            rows.append((*junctions[from_id], *junctions[to_id]))
    return rows


def write_partition_svgs(
    signals: dict[str, Signal],
    network_edges: list[tuple[float, float, float, float]],
    partitions: dict[str, list[dict]],
) -> None:
    colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf", "#8c564b", "#e377c2"]
    xs = [signal.x for signal in signals.values()]
    ys = [signal.y for signal in signals.values()]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    width, height, pad = 1200, 900, 60

    def project(x: float, y: float) -> tuple[float, float]:
        sx = pad + (x - min_x) / max(max_x - min_x, 1.0) * (width - 2 * pad)
        sy = height - pad - (y - min_y) / max(max_y - min_y, 1.0) * (height - 2 * pad)
        return sx, sy

    for scenario, groups in partitions.items():
        signal_to_group: dict[str, tuple[int, str]] = {}
        for idx, group in enumerate(groups):
            for signal_id in group["signals"]:
                signal_to_group[signal_id] = (idx, group["type"])

        parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
            '<rect width="100%" height="100%" fill="#ffffff"/>',
            f'<text x="{pad}" y="34" font-family="Arial" font-size="24" font-weight="700">Ingolstadt21 partition: {scenario}</text>',
        ]
        for x1, y1, x2, y2 in network_edges:
            ax, ay = project(x1, y1)
            bx, by = project(x2, y2)
            parts.append(f'<line x1="{ax:.1f}" y1="{ay:.1f}" x2="{bx:.1f}" y2="{by:.1f}" stroke="#d9d9d9" stroke-width="1"/>')

        for idx, group in enumerate(groups):
            group_signals = group["signals"]
            color = colors[idx % len(colors)]
            for a, b in zip(group_signals, group_signals[1:]):
                ax, ay = project(signals[a].x, signals[a].y)
                bx, by = project(signals[b].x, signals[b].y)
                parts.append(f'<line x1="{ax:.1f}" y1="{ay:.1f}" x2="{bx:.1f}" y2="{by:.1f}" stroke="{color}" stroke-width="5" stroke-linecap="round" opacity="0.9"/>')
            if group["type"].startswith("C") and len(group_signals) > 2:
                a, b = group_signals[-1], group_signals[0]
                ax, ay = project(signals[a].x, signals[a].y)
                bx, by = project(signals[b].x, signals[b].y)
                parts.append(f'<line x1="{ax:.1f}" y1="{ay:.1f}" x2="{bx:.1f}" y2="{by:.1f}" stroke="{color}" stroke-width="5" stroke-linecap="round" opacity="0.9"/>')

        for signal_id, signal in sorted(signals.items()):
            group_idx, group_type = signal_to_group[signal_id]
            color = colors[group_idx % len(colors)]
            x, y = project(signal.x, signal.y)
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="12" fill="{color}" stroke="#111111" stroke-width="1.5"/>')
            parts.append(f'<text x="{x + 15:.1f}" y="{y + 5:.1f}" font-family="Arial" font-size="13" fill="#111111">G{group_idx + 1} {group_type}</text>')

        legend_y = 66
        for idx, group in enumerate(groups):
            color = colors[idx % len(colors)]
            label = f"G{idx + 1}: {group['type']} ({len(group['signals'])} signals)"
            parts.append(f'<rect x="{pad}" y="{legend_y + idx * 22}" width="14" height="14" fill="{color}"/>')
            parts.append(f'<text x="{pad + 20}" y="{legend_y + idx * 22 + 12}" font-family="Arial" font-size="14">{label}</text>')
        parts.append("</svg>")
        (RESULTS_DIR / f"partition_{scenario}.svg").write_text("\n".join(parts), encoding="utf-8")


def write_readme(
    signals: dict[str, Signal],
    network_counts: dict[str, int],
    hourly_routes: dict[str, int],
    partitions: dict[str, list[dict]],
    scenario_configs: list[dict],
) -> None:
    total_resco_routes = sum(hourly_routes.values())
    lines = [
        "# Germany Ingolstadt21 Scenario",
        "",
        "## Source",
        "",
        "- Network: SUMO-RL RESCO `ingolstadt21` from `LucasAlegre/sumo-rl`.",
        "- Paper: `Network_Signal_Coordination.pdf`, Ingolstadt experiment section.",
        "",
        "## Network",
        "",
        f"- Signalized intersections in this RESCO subset: {network_counts['traffic_signals']}",
        f"- SUMO junctions: {network_counts['junctions']}",
        f"- SUMO non-internal edges: {network_counts['edges']}",
        f"- SUMO lanes: {network_counts['lanes']}",
        f"- Derived signal-to-signal links within 1200 m: {network_counts['signal_links']}",
        "",
        "The paper describes this network as the Nordwest Stadtbezirk and adjacent downtown blocks in Ingolstadt, Germany, with 21 signalized intersections and irregular European street geometry.",
        "",
        "## Demand Settings",
        "",
        "- AM peak: 06:00-09:00, high inbound traffic.",
        "- Midday: 10:00-14:00, moderate traffic.",
        "- PM peak: 15:00-18:00, high outbound traffic.",
        "- Off peak: 19:00-05:00, low traffic.",
        f"- The provided RESCO route file contains {total_resco_routes} vehicle routes; hourly counts are exported separately.",
        "- The public route file is a one-hour 16:00 demand slice. Scenario configs shift that public slice to representative ToD hours, and partition weights use route-derived directed signal-link demand instead of one global demand scalar.",
        "",
        "## Runnable SUMO Configs",
        "",
    ]
    for config in scenario_configs:
        lines.append(
            f"- `{config['scenario']}`: `{config['sumocfg']}`, scale={config['sumo_scale']}, "
            f"window={seconds_to_hhmm(int(config['representative_start_s']))}-"
            f"{seconds_to_hhmm(int(config['representative_end_s']))}"
        )
    lines.extend(
        [
            "",
            "Run one scenario from the workspace root with:",
            "",
            "```powershell",
            "sumo -c data\\germany_ingolstadt21\\scenarios\\ingolstadt21_pm_peak.sumocfg --no-step-log true --duration-log.statistics",
            "```",
            "",
            "## Partition Output",
            "",
            "The files in this folder show one partition per ToD scenario. Each partition follows the paper categories: `K1` isolated timing, `Pk` arterial progression, and `C3`/`C4` network progression motifs where selected. The implementation uses the paper SCN ingredients that are available from the open SUMO files: signal spacing, cycle compatibility, and route-derived directed demand on each signal link. Movement-level detector volumes are not included in the public RESCO files, so the exported weights are reproducible proxies rather than the authors' private detector-calibrated weights.",
            "",
        ]
    )
    for scenario, groups in partitions.items():
        lines.append(f"### {scenario}")
        for idx, group in enumerate(groups, start=1):
            signals_text = ", ".join(group["signals"])
            lines.append(
                f"- G{idx}: `{group['type']}` {group['description']} | weight={group['weight']:.3f} | signals: {signals_text}"
            )
        lines.append("")

    (RESULTS_DIR / "README.md").write_text("\n".join(lines), encoding="utf-8")


def write_docs(scenario_configs: list[dict]) -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Paper-To-SUMO Mapping",
        "",
        "## Paper Settings Implemented",
        "",
        "- Network: Ingolstadt, Germany, Nordwest Stadtbezirk and adjacent downtown blocks.",
        "- Signalized intersections: 21.",
        "- Platform: SUMO.",
        "- SCN weight ingredients: green-band benefit, distance decay with `dmax = 800 m`, and cycle mismatch penalty with `eta = 0.5`.",
        "- Candidate motifs: `K1`, path motifs `P2` through `P5`, and cycle motifs `C3`/`C4`.",
        "",
        "## Time-of-Day Demand",
        "",
        "| Scenario | Paper hours | Paper demand description | Directional weighting | Runnable representative window | SUMO scale |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for scenario in TOD_SCENARIOS:
        lines.append(
            f"| {scenario['scenario']} | {scenario['hours']} | {scenario['paper_demand_level']} | {scenario['demand_direction']} | "
            f"{seconds_to_hhmm(int(scenario['representative_start_s']))}-"
            f"{seconds_to_hhmm(int(scenario['representative_end_s']))} | {scenario['relative_demand']} |"
        )
    lines.extend(
        [
            "",
            "The public SUMO-RL RESCO folder provides `ingolstadt21.rou.xml` as a 16:00-17:00 demand slice. The paper states that hourly demand profiles came from the open-source SUMO-RL/SAVeNoW network data, but the movement-level OD and detector volume tables used for exact Webster critical-flow calculations are not included in the RESCO folder. For that reason, this implementation materializes the public trips with `duarouter`, aggregates directed signal-pair traversals, and uses ToD directional weighting: AM emphasizes inbound links toward the signal-network centroid, PM emphasizes outbound links, midday is balanced, and off-peak is low.",
            "",
            "Important correction: a scenario-wide demand multiplier is not sufficient for demand-sensitive partitioning because it preserves most SCN edge rankings. The paper should explicitly state that ToD demand changes the movement-level or signal-link-level `v` terms in the SCN weights. If the experiment only applies a global multiplier per ToD, then claims about different partition plans across ToD are not supported.",
            "",
            "## Generated SUMO Configs",
            "",
        ]
    )
    for config in scenario_configs:
        lines.append(f"- `{config['scenario']}`: `{config['sumocfg']}`")
    lines.extend(
        [
            "",
            "## Paper Ingolstadt Benchmarks",
            "",
            "The paper benchmark values are exported to `results/germany_ingolstadt21/paper_benchmark_ingolstadt.csv`. Houston values are intentionally not implemented in this workspace yet.",
        ]
    )
    (DOCS_DIR / "paper_to_sumo_mapping.md").write_text("\n".join(lines), encoding="utf-8")

    correction_lines = [
        "# Paper Correction Note",
        "",
        "## Problem Found",
        "",
        "The implementation initially used one scalar demand multiplier for each ToD scenario. That is not enough for a demand-sensitive network partition. A uniform multiplier changes the magnitude of most SCN benefits but largely preserves the edge ranking, so the maximum set-packing solution can remain the same across AM, midday, PM, and off-peak. If the paper describes different ToD partitions, the methodology must show that ToD demand changes edge-level or movement-level SCN weights, not just total network demand.",
        "",
        "## Method Text To Tighten",
        "",
        "Define SCN weights by time period: `w_ij(t) = B_ij(t) - eta D_ij(t)`. The demand-dependent part should enter through movement volumes `v_i,m(t)` and phase critical flow ratios `y_i,p(t)`, or through a documented signal-link demand proxy when detector movements are unavailable. The manuscript should avoid wording that implies a global AM/midday/PM/off-peak multiplier is sufficient.",
        "",
        "## Experiment Text To Tighten",
        "",
        "For each ToD scenario, report how OD or movement volumes are assigned before SCN construction. At minimum, export or summarize the signal-link demand table used to compute each `w_ij(t)`. Then show that the selected partition changes because specific links gain or lose weight, not because the whole network was scaled uniformly.",
        "",
        "## Current Workspace Correction",
        "",
        "This workspace now routes the public RESCO trips with `duarouter`, counts directed traversals between signalized intersections, and applies directional ToD weighting: AM inbound, PM outbound, midday balanced, and off-peak low. The exported `scn_demand_<scenario>.csv` files provide the auditable demand values for each candidate signal link.",
    ]
    (DOCS_DIR / "paper_correction_note.md").write_text("\n".join(correction_lines), encoding="utf-8")


def main() -> None:
    download_sources()
    ensure_routed_base()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    signals, signal_edges, network_counts = parse_network()
    hourly_routes = parse_routes()
    scenario_configs = write_sumo_scenarios()
    directed_flows = derive_signal_pair_flows(signals)
    link_demands_by_scenario = scenario_link_demands(signals, signal_edges, directed_flows)

    write_csv(
        DATA_DIR / "signal_nodes.csv",
        [
            {
                "signal_id": signal.signal_id,
                "junction_id": signal.junction_id,
                "x": round(signal.x, 2),
                "y": round(signal.y, 2),
                "cycle_length_s": round(signal.cycle_length_s, 2),
                "effective_green_s": round(signal.effective_green_s, 2),
                "phase_count": signal.phase_count,
            }
            for signal in sorted(signals.values(), key=lambda item: item.signal_id)
        ],
        ["signal_id", "junction_id", "x", "y", "cycle_length_s", "effective_green_s", "phase_count"],
    )

    write_csv(
        DATA_DIR / "signal_links.csv",
        [{"from": edge.source, "to": edge.target, "distance_m": edge.distance_m} for edge in signal_edges],
        ["from", "to", "distance_m"],
    )
    write_csv(
        DATA_DIR / "demand_profile_tod.csv",
        [scenario_public_view(scenario) for scenario in TOD_SCENARIOS],
        [
            "scenario",
            "hours",
            "representative_window",
            "paper_demand_level",
            "demand_direction",
            "paper_basis",
            "relative_demand",
        ],
    )
    write_csv(
        DATA_DIR / "resco_route_hourly_counts.csv",
        [{"hour": hour, "vehicle_routes": count} for hour, count in hourly_routes.items()],
        ["hour", "vehicle_routes"],
    )
    write_csv(
        RESULTS_DIR / "paper_benchmark_ingolstadt.csv",
        PAPER_PERFORMANCE_ROWS,
        ["metric", "strategy", "am_peak", "midday", "pm_peak", "off_peak"],
    )

    partitions: dict[str, list[dict]] = {}
    for scenario in TOD_SCENARIOS:
        link_demands = link_demands_by_scenario[scenario["scenario"]]
        write_csv(
            RESULTS_DIR / f"scn_demand_{scenario['scenario']}.csv",
            list(link_demands.values()),
            [
                "scenario",
                "from",
                "to",
                "flow_from_to",
                "flow_to_from",
                "from_to_direction",
                "to_from_direction",
                "weighted_flow",
                "demand_multiplier",
            ],
        )
        selected, scn_edges = enumerate_partitions(signals, signal_edges, link_demands)
        partitions[scenario["scenario"]] = selected
        (RESULTS_DIR / f"partition_{scenario['scenario']}.json").write_text(
            json.dumps(selected, indent=2), encoding="utf-8"
        )
        write_csv(
            RESULTS_DIR / f"scn_edges_{scenario['scenario']}.csv",
            scn_edges,
            [
                "from",
                "to",
                "weight",
                "demand_multiplier",
                "flow_from_to",
                "flow_to_from",
                "weighted_flow",
                "distance_m",
            ],
        )

    write_partition_group_csv(partitions)
    write_partition_svgs(signals, extract_network_edge_geometry(), partitions)
    write_docs(scenario_configs)

    summary = {
        "source": SOURCE_FILES,
        "network_counts": network_counts,
        "scenario_configs": scenario_configs,
        "paper_settings": {
            "dmax_m": 800,
            "eta": 0.5,
            "motifs": ["K1", "Pk where 2 <= k <= 5", "C3", "C4"],
            "tod_scenarios": [scenario_public_view(scenario) for scenario in TOD_SCENARIOS],
        },
        "demand_model": {
            "base_public_routes": str(ROUTED_BASE.relative_to(ROOT)),
            "method": (
                "duarouter materializes public trips into edge routes; vehicle paths are "
                "aggregated into directed signal-pair traversals; AM emphasizes inbound "
                "links toward the signal-network centroid, PM emphasizes outbound links, "
                "midday is balanced, and off-peak is scaled low using a common normalization."
            ),
            "directed_signal_pair_count": len(directed_flows),
        },
        "public_data_limitation": (
            "The public RESCO Ingolstadt21 files do not contain movement-level detector "
            "volumes or OD tables used by the paper to compute exact critical flow ratios. "
            "This package therefore exports a reproducible route-derived geometry/cycle/demand proxy for SCN weights."
        ),
    }
    (DATA_DIR / "scenario_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_readme(signals, network_counts, hourly_routes, partitions, scenario_configs)


if __name__ == "__main__":
    main()
