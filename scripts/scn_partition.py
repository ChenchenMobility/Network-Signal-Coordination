from __future__ import annotations

import csv
import itertools
import math
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

import build_germany_network as germany_builder


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "new_methods"

SCENARIOS = ["am_peak", "midday", "pm_peak", "off_peak"]
SAT_FLOW_PER_LANE = 1800.0
PROGRESSION_SPEED_MPS = 13.89
CYCLE_MIN = 40.0
CYCLE_MAX = 150.0
LOST_TIME_PER_PHASE = 4.0


@dataclass(frozen=True)
class Node:
    node_id: str
    x: float
    y: float
    label: str


@dataclass
class EdgeDemand:
    a: str
    b: str
    distance_m: float
    q_ab: float
    q_ba: float
    lanes_ab: int
    lanes_ba: int
    street_name: str = ""
    direction: str = ""
    axis: str = ""


@dataclass
class Timing:
    cycle: float
    phase_green: dict[str, float]
    phase_y: dict[str, float]
    phase_count: int
    lost_time: float
    movement_delay: dict[tuple[str, str], float]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def scenario_factor(direction: str, scenario: str) -> float:
    if scenario == "am_peak":
        return 1.70 if direction == "inbound" else 0.35
    if scenario == "pm_peak":
        return 0.35 if direction == "inbound" else 1.70
    if scenario == "midday":
        return 0.75
    return 0.25


def lane_lookup() -> dict[tuple[str, str, str, str], int]:
    path = ROOT / "results" / "final_v1" / "segment_vph_per_lane_audit.csv"
    lookup: dict[tuple[str, str, str, str], int] = {}
    if not path.exists():
        return lookup
    for row in read_csv(path):
        network = row["network"]
        scenario = row["scenario"]
        src = row.get("src") or row.get("from")
        dst = row.get("dst") or row.get("to")
        signal_from = row.get("from", "")
        signal_to = row.get("to", "")
        lanes = int(float(row.get("lane_count") or 1))
        if signal_from and signal_to:
            lookup[(network, scenario, signal_from, signal_to)] = max(1, lanes)
        if src and dst:
            lookup[(network, scenario, src, dst)] = max(1, lanes)
    return lookup


def load_germany_nodes() -> dict[str, Node]:
    signals, _, _ = germany_builder.parse_network()
    return {
        signal_id: Node(signal_id, float(signal.x), float(signal.y), signal_id)
        for signal_id, signal in signals.items()
    }


def load_houston_nodes() -> dict[str, Node]:
    rows = read_csv(ROOT / "data" / "houston" / "signal_nodes.csv")
    return {
        row["signal_id"]: Node(
            row["signal_id"],
            float(row["lon"]),
            float(row["lat"]),
            row["signal_id"],
        )
        for row in rows
    }


def load_germany_demands(scenario: str, lanes: dict[tuple[str, str, str, str], int]) -> dict[tuple[str, str], EdgeDemand]:
    rows = read_csv(ROOT / "results" / "germany_v1" / "_network_artifacts" / scenario / f"scn_demand_{scenario}.csv")
    dist_rows = read_csv(ROOT / "data" / "germany_ingolstadt21" / "signal_links.csv")
    distances = {tuple(sorted((r["from"], r["to"]))): float(r["distance_m"]) for r in dist_rows}
    out = {}
    for row in rows:
        a, b = row["from"], row["to"]
        q_ab = float(row["flow_from_to"]) * scenario_factor(row["from_to_direction"], scenario)
        q_ba = float(row["flow_to_from"]) * scenario_factor(row["to_from_direction"], scenario)
        if q_ab <= 0 and q_ba <= 0:
            continue
        out[tuple(sorted((a, b)))] = EdgeDemand(
            a=a,
            b=b,
            distance_m=distances.get(tuple(sorted((a, b))), 300.0),
            q_ab=q_ab,
            q_ba=q_ba,
            lanes_ab=lanes.get(("Germany", scenario, a, b), 1),
            lanes_ba=lanes.get(("Germany", scenario, b, a), lanes.get(("Germany", scenario, a, b), 1)),
        )
    return out


def load_houston_demands(scenario: str, lanes: dict[tuple[str, str, str, str], int]) -> dict[tuple[str, str], EdgeDemand]:
    street_axis = {
        row["street_name"]: row["axis"]
        for row in read_csv(ROOT / "data" / "houston" / "baseline_directional_demand.csv")
    }
    rows = read_csv(ROOT / "results" / "houston_v1" / "_network_artifacts" / scenario / f"scn_demand_{scenario}.csv")
    out = {}
    for row in rows:
        a, b = row["from"], row["to"]
        q_ab = float(row["weighted_flow"])
        if q_ab <= 0:
            continue
        out[tuple(sorted((a, b)))] = EdgeDemand(
            a=a,
            b=b,
            distance_m=float(row["distance_m"]),
            q_ab=q_ab,
            q_ba=0.0,
            lanes_ab=lanes.get(("Houston", scenario, a, b), 1),
            lanes_ba=lanes.get(("Houston", scenario, b, a), lanes.get(("Houston", scenario, a, b), 1)),
            street_name=row["street_name"],
            direction=row["direction"],
            axis=street_axis.get(row["street_name"], "horizontal"),
        )
    return out


def edge_axis(edge: EdgeDemand, nodes: dict[str, Node], node_id: str) -> str:
    if edge.axis:
        return edge.axis
    other = edge.b if node_id == edge.a else edge.a
    dx = nodes[other].x - nodes[node_id].x
    dy = nodes[other].y - nodes[node_id].y
    angle = abs(math.atan2(dy, dx))
    # Two-phase approximation: one phase serves the stronger east-west-like axis,
    # the other serves the north-south-like/cross axis.
    return "axis0" if abs(math.cos(angle)) >= abs(math.sin(angle)) else "axis1"


def build_movements(nodes: dict[str, Node], edges: dict[tuple[str, str], EdgeDemand]) -> dict[str, list[dict[str, object]]]:
    movements: dict[str, list[dict[str, object]]] = defaultdict(list)
    for edge in edges.values():
        for src, dst, q, lanes in [
            (edge.a, edge.b, edge.q_ab, edge.lanes_ab),
            (edge.b, edge.a, edge.q_ba, edge.lanes_ba),
        ]:
            if q <= 0:
                continue
            sat = SAT_FLOW_PER_LANE * max(1, lanes)
            axis = edge_axis(edge, nodes, src)
            item = {"src": src, "dst": dst, "q": q, "sat": sat, "axis": axis}
            movements[src].append(item)
            # The same through flow is also served at the downstream signal.
            down_axis = edge_axis(edge, nodes, dst)
            movements[dst].append({"src": src, "dst": dst, "q": q, "sat": sat, "axis": down_axis})
    return movements


def uniform_delay(cycle: float, green: float, q: float, sat: float) -> float:
    lam = min(0.95, max(0.05, green / max(cycle, 1e-6)))
    x = q / max(sat * lam, 1e-6)
    denom = max(1e-6, 1.0 - min(1.0, x) * lam)
    return 0.5 * cycle * (1.0 - lam) ** 2 / denom


def compute_timings(nodes: dict[str, Node], movements: dict[str, list[dict[str, object]]], cycle_override: float | None = None) -> dict[str, Timing]:
    timings = {}
    for node_id in nodes:
        phase_y: dict[str, float] = defaultdict(float)
        for mv in movements.get(node_id, []):
            y = float(mv["q"]) / max(float(mv["sat"]), 1e-6)
            phase_y[str(mv["axis"])] = max(phase_y[str(mv["axis"])], y)
        if not phase_y:
            phase_y = {"axis0": 0.05, "axis1": 0.05}
        if len(phase_y) == 1:
            other = "axis1" if "axis0" in phase_y else "axis0"
            phase_y[other] = 0.05
        y_sum = min(0.95, max(0.05, sum(phase_y.values())))
        lost = LOST_TIME_PER_PHASE * len(phase_y)
        webster = (1.5 * lost + 5.0) / max(0.05, 1.0 - y_sum)
        cycle = cycle_override if cycle_override is not None else min(CYCLE_MAX, max(CYCLE_MIN, webster))
        eff = max(5.0, cycle - lost)
        phase_green = {phase: max(4.0, y / y_sum * eff) for phase, y in phase_y.items()}
        movement_delay = {}
        for mv in movements.get(node_id, []):
            green = phase_green[str(mv["axis"])]
            movement_delay[(str(mv["src"]), str(mv["dst"]))] = uniform_delay(cycle, green, float(mv["q"]), float(mv["sat"]))
        timings[node_id] = Timing(cycle, phase_green, dict(phase_y), len(phase_y), lost, movement_delay)
    return timings


def green_for(timing: Timing, axis: str, common_cycle: float) -> float:
    y_sum = min(0.95, max(0.05, sum(timing.phase_y.values())))
    y = timing.phase_y.get(axis, max(timing.phase_y.values()) if timing.phase_y else 0.05)
    return max(4.0, y / y_sum * max(5.0, common_cycle - timing.lost_time))


def in_green(t: float, start: float, green: float, cycle: float) -> bool:
    return ((t - start) % cycle) < green


def bandwidth_search(
    cycle: float,
    gi: float,
    gj: float,
    tau_ij: float,
    tau_ji: float,
    q_ij: float,
    q_ji: float,
    sat_ij: float,
    sat_ji: float,
    ddown_ij: float,
    ddown_ji: float,
) -> tuple[float, float, float]:
    step = 1.0
    times = np.arange(0.0, cycle, step)
    best = (-1.0, 0.0, 0.0, 0.0)
    for theta in np.arange(0.0, cycle, step):
        b_ij = 0.0
        b_ji = 0.0
        for t in times:
            if q_ij > 0 and in_green(t, 0.0, gi, cycle) and in_green(t + tau_ij, theta, gj, cycle):
                b_ij += step
            if q_ji > 0 and in_green(t, theta, gj, cycle) and in_green(t + tau_ji, 0.0, gi, cycle):
                b_ji += step
        pass_ij = min(q_ij, sat_ij * b_ij / cycle) if cycle > 0 else 0.0
        pass_ji = min(q_ji, sat_ji * b_ji / cycle) if cycle > 0 else 0.0
        saving = pass_ij * ddown_ij + pass_ji * ddown_ji
        if saving > best[0]:
            best = (saving, b_ij, b_ji, theta)
    return best[1], best[2], best[3]


def pair_weight(
    edge: EdgeDemand,
    nodes: dict[str, Node],
    movements: dict[str, list[dict[str, object]]],
    local: dict[str, Timing],
) -> dict[str, object]:
    a, b = edge.a, edge.b
    common_cycle = max(local[a].cycle, local[b].cycle)
    common = compute_timings(nodes, movements, cycle_override=common_cycle)

    dind = 0.0
    dcom = 0.0
    seen = set()
    for node_id in [a, b]:
        for mv in movements.get(node_id, []):
            key = (node_id, mv["src"], mv["dst"], mv["q"])
            if key in seen:
                continue
            seen.add(key)
            q = float(mv["q"])
            axis = str(mv["axis"])
            local_green = local[node_id].phase_green.get(axis, max(local[node_id].phase_green.values()))
            common_green = green_for(local[node_id], axis, common_cycle)
            dind += q * uniform_delay(local[node_id].cycle, local_green, q, float(mv["sat"]))
            dcom += q * uniform_delay(common_cycle, common_green, q, float(mv["sat"]))

    axis_a = edge_axis(edge, nodes, a)
    axis_b = edge_axis(edge, nodes, b)
    gi_ab = green_for(local[a], axis_a, common_cycle)
    gj_ab = green_for(local[b], axis_b, common_cycle)
    gi_ba = gj_ab
    gj_ba = gi_ab

    tau = edge.distance_m / PROGRESSION_SPEED_MPS
    sat_ab = SAT_FLOW_PER_LANE * max(1, edge.lanes_ab)
    sat_ba = SAT_FLOW_PER_LANE * max(1, edge.lanes_ba)

    # Downstream through delay under the common-cycle plan.
    ddown_ab = common[b].movement_delay.get((a, b), uniform_delay(common_cycle, gj_ab, edge.q_ab, sat_ab))
    ddown_ba = common[a].movement_delay.get((b, a), uniform_delay(common_cycle, gj_ba, edge.q_ba, sat_ba))
    b_ab, b_ba, theta = bandwidth_search(
        common_cycle,
        gi_ab,
        gj_ab,
        tau,
        tau,
        edge.q_ab,
        edge.q_ba,
        min(sat_ab, sat_ab),
        min(sat_ba, sat_ba),
        ddown_ab,
        ddown_ba,
    )
    qpass_ab = min(edge.q_ab, sat_ab * b_ab / common_cycle) if common_cycle else 0.0
    qpass_ba = min(edge.q_ba, sat_ba * b_ba / common_cycle) if common_cycle else 0.0
    saving = qpass_ab * ddown_ab + qpass_ba * ddown_ba

    dcoord = dcom - saving
    weight = dind - dcoord
    return {
        "from": a,
        "to": b,
        "distance_m": round(edge.distance_m, 2),
        "q_from_to": round(edge.q_ab, 3),
        "q_to_from": round(edge.q_ba, 3),
        "lanes_from_to": edge.lanes_ab,
        "lanes_to_from": edge.lanes_ba,
        "local_cycle_from": round(local[a].cycle, 3),
        "local_cycle_to": round(local[b].cycle, 3),
        "common_cycle": round(common_cycle, 3),
        "band_from_to_s": round(b_ab, 3),
        "band_to_from_s": round(b_ba, 3),
        "offset_s": round(theta, 3),
        "D_ind_veh_s": round(dind, 3),
        "D_com_veh_s": round(dcom, 3),
        "S_save_veh_s": round(saving, 3),
        "D_coord_veh_s": round(dcoord, 3),
        "weight_veh_s_per_h": round(weight, 3),
    }


def canonical_path(path: tuple[str, ...]) -> tuple[str, ...]:
    rev = tuple(reversed(path))
    return min(path, rev)


def cycle_edges(cycle: tuple[str, ...]) -> set[tuple[str, str]]:
    return {tuple(sorted((cycle[i], cycle[(i + 1) % len(cycle)]))) for i in range(len(cycle))}


def enumerate_cycles(graph: nx.Graph, sizes: tuple[int, ...] = (3, 4)) -> list[tuple[str, ...]]:
    cycles = set()
    nodes = list(graph.nodes)
    for size in sizes:
        for combo in itertools.combinations(nodes, size):
            sub = graph.subgraph(combo)
            if nx.is_connected(sub) and sub.number_of_edges() >= size:
                for cyc in nx.simple_cycles(nx.DiGraph(sub.to_directed())):
                    if len(cyc) == size:
                        rots = []
                        for seq in (cyc, list(reversed(cyc))):
                            for k in range(size):
                                rots.append(tuple(seq[k:] + seq[:k]))
                        cycles.add(min(rots))
    return sorted(cycles)


def candidate_weight(edges: set[tuple[str, str]], weights: dict[tuple[str, str], float]) -> float:
    return sum(weights.get(tuple(sorted(e)), 0.0) for e in edges)


def angle_diff_parallel(a: float, b: float) -> float:
    diff = abs((a - b + math.pi) % (2.0 * math.pi) - math.pi)
    return min(diff, abs(math.pi - diff))


def is_same_direction_corridor_path(
    network: str,
    path: tuple[str, ...],
    nodes: dict[str, Node],
    demands: dict[tuple[str, str], EdgeDemand],
) -> bool:
    """Return True only for a same-corridor/same-direction arterial path.

    Network-progression motifs may turn through a block. Arterial `P_k` motifs
    should not: they represent a major corridor coordination plan.
    """
    if len(path) < 2:
        return False

    edge_items = []
    bearings = []
    forward_ok = []
    for u, v in zip(path, path[1:]):
        key = tuple(sorted((u, v)))
        edge = demands.get(key)
        if edge is None:
            return False
        edge_items.append(edge)
        bearings.append(math.atan2(nodes[v].y - nodes[u].y, nodes[v].x - nodes[u].x))

        if edge.a == u and edge.b == v:
            q_forward, q_reverse = edge.q_ab, edge.q_ba
        else:
            q_forward, q_reverse = edge.q_ba, edge.q_ab
        total = q_forward + q_reverse
        if total <= 0:
            return False
        dominant_share = max(q_forward, q_reverse) / total
        # For balanced two-way links, either orientation can be coordinated.
        # For strongly directional links, the path orientation must follow the
        # dominant flow; otherwise a path can silently stitch opposite flows.
        forward_ok.append(dominant_share < 0.65 or q_forward >= q_reverse)

    if any(angle_diff_parallel(bearings[0], bearing) > math.radians(35.0) for bearing in bearings[1:]):
        return False

    if network == "houston":
        streets = {edge.street_name for edge in edge_items}
        directions = {edge.direction for edge in edge_items}
        if len(streets) != 1 or len(directions) != 1:
            return False

    return all(forward_ok)


def enumerate_candidates(
    network: str,
    graph: nx.Graph,
    weights: dict[tuple[str, str], float],
    nodes: dict[str, Node],
    demands: dict[tuple[str, str], EdgeDemand],
) -> list[dict[str, object]]:
    candidates: list[dict[str, object]] = []
    for node in graph.nodes:
        candidates.append({
            "type": "K1",
            "description": "isolated signal timing",
            "nodes": (node,),
            "edges": frozenset(),
            "weight": 0.0,
        })

    path_seen = set()
    for source in graph.nodes:
        for target in graph.nodes:
            if source == target:
                continue
            for path in nx.all_simple_paths(graph, source, target, cutoff=4):
                if len(path) < 2 or len(path) > 5:
                    continue
                if not is_same_direction_corridor_path(network, tuple(path), nodes, demands):
                    continue
                can = canonical_path(tuple(path))
                if can in path_seen:
                    continue
                path_seen.add(can)
                pedges = {tuple(sorted((can[i], can[i + 1]))) for i in range(len(can) - 1)}
                w = candidate_weight(pedges, weights)
                if w > 0:
                    candidates.append({
                        "type": f"P{len(can)}",
                        "description": "arterial progression",
                        "nodes": can,
                        "edges": frozenset(pedges),
                        "weight": w,
                    })

    cycles = enumerate_cycles(graph)
    cycle_items = []
    for cycle in cycles:
        edges = cycle_edges(cycle)
        w = candidate_weight(edges, weights)
        if w > 0:
            item = {
                "type": f"C{len(cycle)}",
                "description": "network progression loop",
                "nodes": tuple(sorted(cycle)),
                "edges": frozenset(edges),
                "weight": w,
                "cycle": cycle,
            }
            candidates.append(item)
            cycle_items.append(item)

    if network == "houston":
        ids = [n for n in graph.nodes if n.startswith("H") and n[1:].isdigit()]
        if len(ids) >= 32:
            rows = sorted({(int(n[1:]) - 1) // 4 for n in ids})
            cols = sorted({(int(n[1:]) - 1) % 4 for n in ids})
            for r0 in rows:
                for r1 in rows:
                    if r1 <= r0:
                        continue
                    for c0 in cols:
                        for c1 in cols:
                            if c1 <= c0:
                                continue
                            nodes = tuple(
                                f"H{r * 4 + c + 1:02d}"
                                for r in range(r0, r1 + 1)
                                for c in range(c0, c1 + 1)
                                if f"H{r * 4 + c + 1:02d}" in graph
                            )
                            if len(nodes) < 4:
                                continue
                            sub = graph.subgraph(nodes)
                            if not nx.is_connected(sub):
                                continue
                            internal = {tuple(sorted(e)) for e in sub.edges}
                            w = candidate_weight(internal, weights)
                            if w > 0:
                                candidates.append({
                                    "type": f"N{r1-r0+1}x{c1-c0+1}",
                                    "description": "merged loop network progression",
                                    "nodes": nodes,
                                    "edges": frozenset(internal),
                                    "weight": w,
                                })
    else:
        # For irregular Ingolstadt, add connected unions of compatible loop motifs.
        loop_graph = nx.Graph()
        for idx, item in enumerate(cycle_items):
            loop_graph.add_node(idx)
        for i, a in enumerate(cycle_items):
            for j, b in enumerate(cycle_items):
                if j <= i:
                    continue
                if set(a["nodes"]) & set(b["nodes"]):
                    loop_graph.add_edge(i, j)
        for comp in nx.connected_components(loop_graph):
            if len(comp) < 2:
                continue
            nodes = tuple(sorted(set().union(*(set(cycle_items[i]["nodes"]) for i in comp))))
            edges = frozenset(set().union(*(set(cycle_items[i]["edges"]) for i in comp)))
            w = candidate_weight(set(edges), weights)
            if w > 0:
                candidates.append({
                    "type": f"N{len(nodes)}",
                    "description": "merged loop network progression",
                    "nodes": nodes,
                    "edges": edges,
                    "weight": w,
                })

    # Remove exact duplicate node sets/types, retaining the strongest edge definition.
    best: dict[tuple[str, tuple[str, ...]], dict[str, object]] = {}
    for cand in candidates:
        key = (str(cand["type"]), tuple(sorted(cand["nodes"])))
        if key not in best or float(cand["weight"]) > float(best[key]["weight"]):
            best[key] = cand
    return list(best.values())


def solve_partition(nodes: list[str], candidates: list[dict[str, object]]) -> list[dict[str, object]]:
    node_index = {node: idx for idx, node in enumerate(nodes)}
    n = len(candidates)
    a = np.zeros((len(nodes), n))
    for col, cand in enumerate(candidates):
        for node in cand["nodes"]:
            a[node_index[node], col] = 1.0
    constraints = LinearConstraint(a, np.ones(len(nodes)), np.ones(len(nodes)))
    c = np.array([-float(cand["weight"]) for cand in candidates])
    res = milp(c=c, integrality=np.ones(n), bounds=Bounds(0, 1), constraints=constraints, options={"time_limit": 60})
    if not res.success:
        raise RuntimeError(f"MILP failed: {res.message}")
    selected = [candidates[i] for i, value in enumerate(res.x) if value > 0.5]
    selected.sort(key=lambda cand: (min(node_index[n] for n in cand["nodes"]), -len(cand["nodes"])))
    return selected


def plot_partition(
    network: str,
    scenario: str,
    nodes: dict[str, Node],
    graph: nx.Graph,
    weights: dict[tuple[str, str], float],
    selected: list[dict[str, object]],
    objective: float,
) -> Path:
    colors = ["#7b3294", "#c51b7d", "#008837", "#e66101", "#0571b0", "#a6611a", "#5aae61", "#d01c8b"]
    fig, ax = plt.subplots(figsize=(10, 9))
    max_abs = max((abs(v) for v in weights.values()), default=1.0)
    for a, b in graph.edges:
        n1, n2 = nodes[a], nodes[b]
        w = weights.get(tuple(sorted((a, b))), 0.0)
        lw = 0.4 + 2.3 * abs(w) / max_abs
        ax.plot([n1.x, n2.x], [n1.y, n2.y], color="#d4d4d4", linewidth=lw, alpha=0.5, zorder=1)

    for idx, cand in enumerate(selected):
        color = colors[idx % len(colors)]
        cedges = list(cand["edges"])
        if not cedges and len(cand["nodes"]) == 1:
            continue
        for a, b in cedges:
            if a not in nodes or b not in nodes:
                continue
            n1, n2 = nodes[a], nodes[b]
            ax.plot([n1.x, n2.x], [n1.y, n2.y], color=color, linewidth=4.0, alpha=0.92, zorder=3)

    for idx, cand in enumerate(selected):
        color = colors[idx % len(colors)]
        xs = [nodes[n].x for n in cand["nodes"] if n in nodes]
        ys = [nodes[n].y for n in cand["nodes"] if n in nodes]
        ax.scatter(xs, ys, s=70, marker="s", color="white", edgecolor=color, linewidth=2.3, zorder=5)
        if xs and ys:
            ax.text(
                sum(xs) / len(xs),
                sum(ys) / len(ys),
                f"G{idx+1}",
                fontsize=11,
                weight="bold",
                ha="center",
                va="center",
                color=color,
                zorder=6,
            )

    title = f"{network.title()} {scenario.replace('_', ' ')} - paper-style SCN partition"
    ax.set_title(title, fontsize=15, weight="bold")
    ax.text(
        0.5,
        -0.035,
        f"Final objective weight = {objective:,.0f} veh-s/h",
        transform=ax.transAxes,
        fontsize=13,
        weight="bold",
        ha="center",
        va="top",
        bbox={"facecolor": "white", "edgecolor": "#333333", "alpha": 0.92, "pad": 5},
    )
    ax.set_aspect("equal", adjustable="datalim")
    ax.axis("off")
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    path = OUT / f"{network}_{scenario}_paper_scn_partition.png"
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return path


def process(network: str, scenario: str, lanes: dict[tuple[str, str, str, str], int]) -> dict[str, object]:
    if network == "germany":
        nodes = load_germany_nodes()
        demands = load_germany_demands(scenario, lanes)
    else:
        nodes = load_houston_nodes()
        demands = load_houston_demands(scenario, lanes)

    graph = nx.Graph()
    graph.add_nodes_from(nodes)
    for key, edge in demands.items():
        if edge.a in nodes and edge.b in nodes:
            graph.add_edge(edge.a, edge.b)

    movements = build_movements(nodes, demands)
    local = compute_timings(nodes, movements)
    edge_rows = []
    weights = {}
    for key, edge in demands.items():
        if edge.a not in nodes or edge.b not in nodes:
            continue
        row = pair_weight(edge, nodes, movements, local)
        edge_rows.append(row)
        weights[tuple(sorted((edge.a, edge.b)))] = float(row["weight_veh_s_per_h"])

    candidates = enumerate_candidates(network, graph, weights, nodes, demands)
    selected = solve_partition(list(nodes.keys()), candidates)
    objective = sum(float(c["weight"]) for c in selected)

    scenario_dir = OUT / network / scenario
    write_csv(scenario_dir / "paper_scn_edge_weights.csv", edge_rows, list(edge_rows[0].keys()))
    cand_rows = [
        {
            "rank": i,
            "motif_type": c["type"],
            "description": c["description"],
            "weight_veh_s_per_h": round(float(c["weight"]), 3),
            "signals": "|".join(c["nodes"]),
            "internal_edges": "|".join(f"{a}-{b}" for a, b in sorted(c["edges"])),
        }
        for i, c in enumerate(sorted(candidates, key=lambda x: float(x["weight"]), reverse=True), start=1)
    ]
    write_csv(scenario_dir / "paper_scn_candidates.csv", cand_rows, ["rank", "motif_type", "description", "weight_veh_s_per_h", "signals", "internal_edges"])
    group_rows = [
        {
            "group_id": f"G{i}",
            "motif_type": c["type"],
            "description": c["description"],
            "weight_veh_s_per_h": round(float(c["weight"]), 3),
            "signals": "|".join(c["nodes"]),
            "internal_edges": "|".join(f"{a}-{b}" for a, b in sorted(c["edges"])),
        }
        for i, c in enumerate(selected, start=1)
    ]
    write_csv(scenario_dir / "paper_scn_partition_groups.csv", group_rows, ["group_id", "motif_type", "description", "weight_veh_s_per_h", "signals", "internal_edges"])
    image = plot_partition(network, scenario, nodes, graph, weights, selected, objective)
    return {
        "network": network,
        "scenario": scenario,
        "final_objective_weight_veh_s_per_h": round(objective, 3),
        "groups": len(selected),
        "positive_edge_weights": sum(1 for v in weights.values() if v > 0),
        "negative_edge_weights": sum(1 for v in weights.values() if v < 0),
        "candidate_count": len(candidates),
        "image": str(image.relative_to(ROOT)),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    lanes = lane_lookup()
    summary = []
    for network in ["germany", "houston"]:
        for scenario in SCENARIOS:
            print(f"processing {network} {scenario}")
            summary.append(process(network, scenario, lanes))
    write_csv(
        OUT / "paper_scn_partition_summary.csv",
        summary,
        ["network", "scenario", "final_objective_weight_veh_s_per_h", "groups", "positive_edge_weights", "negative_edge_weights", "candidate_count", "image"],
    )
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
