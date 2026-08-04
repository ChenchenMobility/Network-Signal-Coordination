from __future__ import annotations

import csv
import json
import math
import xml.etree.ElementTree as ET
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path

from PIL import Image
import matplotlib.pyplot as plt
import pypdfium2 as pdfium


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "houston"
RESULTS_DIR = ROOT / "results" / "houston"
PLOTS_DIR = RESULTS_DIR / "plots"
DOCS_DIR = ROOT / "docs"

OSM_FILE = DATA_DIR / "export.osm"
TERM_PAPER = ROOT / "Network_Signal_Coordination.pdf"
NETWORK_PAPER = ROOT / "Network_Signal_Coordination.pdf"

ALLOWED_HIGHWAYS = {"primary", "secondary", "tertiary", "unclassified"}
EXCLUDED_STREET_TERMS = {
    "Frontage",
    "Memorial",
    "Allen Parkway",
    "Houston Avenue",
    "Riesner",
}

HOURLY_DEMAND = [
    ("00:00-01:00", 1880, 0.230),
    ("01:00-02:00", 1335, 0.163),
    ("02:00-03:00", 1256, 0.153),
    ("03:00-04:00", 1508, 0.184),
    ("04:00-05:00", 2639, 0.322),
    ("05:00-06:00", 8419, 1.028),
    ("06:00-07:00", 10796, 1.318),
    ("07:00-08:00", 9959, 1.216),
    ("08:00-09:00", 13064, 1.595),
    ("09:00-10:00", 11370, 1.388),
    ("10:00-11:00", 9202, 1.124),
    ("11:00-12:00", 9071, 1.108),
    ("12:00-13:00", 9390, 1.147),
    ("13:00-14:00", 9661, 1.180),
    ("14:00-15:00", 9832, 1.201),
    ("15:00-16:00", 9873, 1.206),
    ("16:00-17:00", 12423, 1.517),
    ("17:00-18:00", 14073, 1.718),
    ("18:00-19:00", 14916, 1.821),
    ("19:00-20:00", 10642, 1.299),
    ("20:00-21:00", 8984, 1.097),
    ("21:00-22:00", 6931, 0.846),
    ("22:00-23:00", 5712, 0.697),
    ("23:00-24:00", 3613, 0.441),
]

TOD_DEMAND = [
    {
        "scenario": "am_peak",
        "wahid_term_hours": "07:00-10:00",
        "network_paper_hours": "06:00-09:00",
        "average_factor": 1.400,
        "description": "AM peak demand.",
    },
    {
        "scenario": "midday",
        "wahid_term_hours": "10:00-15:00",
        "network_paper_hours": "10:00-14:00",
        "average_factor": 1.143,
        "description": "Midday stable demand.",
    },
    {
        "scenario": "pm_peak",
        "wahid_term_hours": "15:00-18:00",
        "network_paper_hours": "15:00-18:00",
        "average_factor": 1.539,
        "description": "PM peak demand.",
    },
    {
        "scenario": "off_peak",
        "wahid_term_hours": "18:00-07:00",
        "network_paper_hours": "19:00-05:00",
        "average_factor": 0.600,
        "description": "Off-peak/night demand.",
    },
]

HOUSTON_TIMING_SCENARIOS = {
    "am_peak": {
        "target_cycle_s": 100,
        "commute_bias": "inbound",
        "representative_hour": "08:00-09:00",
    },
    "midday": {
        "target_cycle_s": 90,
        "commute_bias": "balanced",
        "representative_hour": "12:00-13:00",
    },
    "pm_peak": {
        "target_cycle_s": 110,
        "commute_bias": "outbound",
        "representative_hour": "17:00-18:00",
    },
    "off_peak": {
        "target_cycle_s": 70,
        "commute_bias": "low",
        "representative_hour": "22:00-23:00",
    },
}

SKETCH_DIRECTIONAL_DEMAND = [
    {
        "demand_id": "D01",
        "axis": "horizontal",
        "street_name": "Polk Street",
        "direction": "westbound",
        "raw_sketch_count": 2500,
        "note": "Approximate westbound demand from the hand-marked right-side Polk entry.",
    },
    {
        "demand_id": "D02",
        "axis": "horizontal",
        "street_name": "Dallas Street",
        "direction": "eastbound",
        "raw_sketch_count": 2282,
        "note": "Approximate eastbound Dallas demand; 1500 at west edge treated as a local feeder cue.",
    },
    {
        "demand_id": "D03",
        "axis": "horizontal",
        "street_name": "Lamar Street",
        "direction": "westbound",
        "raw_sketch_count": 2418,
        "note": "Approximate westbound Lamar demand from the hand-marked 2418/2000 values.",
    },
    {
        "demand_id": "D04",
        "axis": "horizontal",
        "street_name": "McKinney Street",
        "direction": "eastbound",
        "raw_sketch_count": 4445,
        "note": "Approximate eastbound McKinney demand from the hand-marked 4000/4445 values.",
    },
    {
        "demand_id": "D05",
        "axis": "horizontal",
        "street_name": "Walker Street",
        "direction": "westbound",
        "raw_sketch_count": 6410,
        "note": "Approximate westbound Walker demand; 7945 is treated as a stronger western downstream count.",
    },
    {
        "demand_id": "D06",
        "axis": "horizontal",
        "street_name": "Rusk Street",
        "direction": "eastbound",
        "raw_sketch_count": 2900,
        "note": "Estimated from the hand-marked 3147 and 2711 Rusk values.",
    },
    {
        "demand_id": "D07",
        "axis": "horizontal",
        "street_name": "Capitol Street",
        "direction": "westbound",
        "raw_sketch_count": 5650,
        "note": "Estimated from the hand-marked 5801 and 5500 Capitol values.",
    },
    {
        "demand_id": "D08",
        "axis": "horizontal",
        "street_name": "Texas Avenue",
        "direction": "eastbound",
        "raw_sketch_count": 6200,
        "note": "Estimated from the hand-marked 6000 and 6270 Texas values.",
    },
    {
        "demand_id": "D09",
        "axis": "vertical",
        "street_name": "Smith Street",
        "direction": "southbound",
        "raw_sketch_count": 8654,
        "note": "Approximate Smith southbound demand from the repeated 8650-ish sketch counts.",
    },
    {
        "demand_id": "D10",
        "axis": "vertical",
        "street_name": "Louisiana Street",
        "direction": "northbound",
        "raw_sketch_count": 8647,
        "note": "Approximate Louisiana northbound demand from the central 8647 sketch count.",
    },
    {
        "demand_id": "D11",
        "axis": "vertical",
        "street_name": "Milam Street",
        "direction": "southbound",
        "raw_sketch_count": 12200,
        "note": "Approximate Milam southbound demand from the 12120/12200/13263 sketch values.",
    },
    {
        "demand_id": "D12",
        "axis": "vertical",
        "street_name": "Travis Street",
        "direction": "northbound",
        "raw_sketch_count": 6000,
        "note": "Estimated Travis northbound demand from the 5545/6250/8000 sketch values.",
    },
]

HOUSTON_BASELINE_DAILY_DIVISOR = 8.0

HOUSTON_SIGNAL_GRID_ROWS = [
    "Polk Street",
    "Dallas Street",
    "Lamar Street",
    "McKinney Street",
    "Walker Street",
    "Rusk Street",
    "Capitol Street",
    "Texas Avenue",
]

HOUSTON_SIGNAL_GRID_COLUMNS = [
    "Smith Street",
    "Louisiana Street",
    "Milam Street",
    "Travis Street",
]

HOUSTON_ROW_DIRECTIONS = {
    "Polk Street": "westbound",
    "Dallas Street": "eastbound",
    "Lamar Street": "westbound",
    "McKinney Street": "eastbound",
    "Walker Street": "westbound",
    "Rusk Street": "eastbound",
    "Capitol Street": "westbound",
    "Texas Avenue": "eastbound",
}

HOUSTON_COLUMN_DIRECTIONS = {
    "Smith Street": "southbound",
    "Louisiana Street": "northbound",
    "Milam Street": "southbound",
    "Travis Street": "northbound",
}

MOTIF_SELECTION_BONUS = {
    "network": 1.0,
    "path": 1.0,
}

HOUSTON_TOD_HOUR_INDICES = {
    "am_peak": [6, 7, 8],
    "midday": [10, 11, 12, 13],
    "pm_peak": [15, 16, 17],
    "off_peak": [19, 20, 21, 22, 23, 0, 1, 2, 3, 4],
}

SCN_CYCLE_MISMATCH_ETA = 0.5


@dataclass(frozen=True)
class OsmWay:
    way_id: str
    node_ids: list[str]
    highway: str
    name: str


@dataclass(frozen=True)
class Candidate:
    raw_node_ids: tuple[str, ...]
    lat: float
    lon: float
    street_names: tuple[str, ...]


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius = 6371000.0
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * radius * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def load_osm() -> tuple[dict[str, tuple[float, float]], list[OsmWay]]:
    root = ET.parse(OSM_FILE).getroot()
    nodes = {
        node.attrib["id"]: (float(node.attrib["lat"]), float(node.attrib["lon"]))
        for node in root.findall("node")
    }
    ways = []
    for way in root.findall("way"):
        tags = {tag.attrib["k"]: tag.attrib["v"] for tag in way.findall("tag")}
        highway = tags.get("highway", "")
        name = tags.get("name", "")
        if highway in ALLOWED_HIGHWAYS and name:
            ways.append(
                OsmWay(
                    way_id=way.attrib["id"],
                    node_ids=[node.attrib["ref"] for node in way.findall("nd")],
                    highway=highway,
                    name=name,
                )
            )
    return nodes, ways


def extract_red_box_centers() -> list[tuple[float, float]]:
    pdf = pdfium.PdfDocument(str(NETWORK_PAPER))
    page = pdf[9]
    image = page.render(scale=2).to_pil().convert("RGB")
    width, _ = image.size
    mask = set()
    for y in range(120, 620):
        for x in range(650, width - 50):
            red, green, blue = image.getpixel((x, y))
            if red > 160 and green < 100 and blue < 100:
                mask.add((x, y))

    seen = set()
    components = []
    for point in list(mask):
        if point in seen:
            continue
        queue = deque([point])
        seen.add(point)
        xs = []
        ys = []
        while queue:
            x, y = queue.popleft()
            xs.append(x)
            ys.append(y)
            for neighbor in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if neighbor in mask and neighbor not in seen:
                    seen.add(neighbor)
                    queue.append(neighbor)
        if 80 <= len(xs) <= 250:
            components.append((sum(xs) / len(xs), sum(ys) / len(ys)))

    if len(components) != 32:
        raise RuntimeError(f"Expected 32 red signal boxes in paper figure, found {len(components)}")
    return sorted(components, key=lambda item: (item[1], item[0]))


def extract_candidates(nodes: dict[str, tuple[float, float]], ways: list[OsmWay]) -> list[Candidate]:
    node_way_names: dict[str, list[str]] = defaultdict(list)
    for way in ways:
        for node_id in way.node_ids:
            node_way_names[node_id].append(way.name)

    raw = []
    for node_id, names in node_way_names.items():
        street_names = tuple(sorted(set(names)))
        lat, lon = nodes[node_id]
        if len(street_names) < 2:
            continue
        if not (29.7550 <= lat <= 29.7649 and -95.3712 <= lon <= -95.3595):
            continue
        if any(any(term in name for term in EXCLUDED_STREET_TERMS) for name in street_names):
            continue
        raw.append(Candidate(raw_node_ids=(node_id,), lat=lat, lon=lon, street_names=street_names))

    grouped = []
    used = set()
    for idx, candidate in enumerate(raw):
        if idx in used:
            continue
        members = [candidate]
        used.add(idx)
        for other_idx, other in enumerate(raw):
            if other_idx in used:
                continue
            if other.street_names != candidate.street_names:
                continue
            if abs(other.lat - candidate.lat) < 0.00025 and abs(other.lon - candidate.lon) < 0.00025:
                members.append(other)
                used.add(other_idx)
        grouped.append(
            Candidate(
                raw_node_ids=tuple(node_id for member in members for node_id in member.raw_node_ids),
                lat=sum(member.lat for member in members) / len(members),
                lon=sum(member.lon for member in members) / len(members),
                street_names=candidate.street_names,
            )
        )
    return grouped


def select_continuous_houston_signal_grid(candidates: list[Candidate]) -> list[Candidate]:
    ordered = []
    for row_name in HOUSTON_SIGNAL_GRID_ROWS:
        for column_name in HOUSTON_SIGNAL_GRID_COLUMNS:
            matches = [
                candidate
                for candidate in candidates
                if row_name in candidate.street_names and column_name in candidate.street_names
            ]
            if len(matches) != 1:
                raise RuntimeError(
                    f"Expected one Houston grid candidate at {row_name} / {column_name}, found {len(matches)}"
                )
            ordered.append(matches[0])

    if len(ordered) != len(HOUSTON_SIGNAL_GRID_ROWS) * len(HOUSTON_SIGNAL_GRID_COLUMNS):
        raise RuntimeError("Houston grid selection did not produce the expected 32 intersections.")
    return ordered


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_directional_demand_rows() -> tuple[list[dict], list[dict], float, int]:
    raw_total = sum(row["raw_sketch_count"] for row in SKETCH_DIRECTIONAL_DEMAND)
    base_hourly_total = raw_total / HOUSTON_BASELINE_DAILY_DIVISOR
    wide_rows = []
    tod_rows = []
    for demand in SKETCH_DIRECTIONAL_DEMAND:
        share = demand["raw_sketch_count"] / raw_total
        base_vph = demand["raw_sketch_count"] / HOUSTON_BASELINE_DAILY_DIVISOR
        wide_row = {
            "demand_id": demand["demand_id"],
            "axis": demand["axis"],
            "street_name": demand["street_name"],
            "direction": demand["direction"],
            "raw_sketch_count": demand["raw_sketch_count"],
            "baseline_daily_divisor": HOUSTON_BASELINE_DAILY_DIVISOR,
            "share_of_directional_total": round(share, 6),
            "base_hourly_vph": round(base_vph, 2),
            "note": demand["note"],
        }
        for period in TOD_DEMAND:
            scenario_vph = base_vph * period["average_factor"]
            wide_row[f"{period['scenario']}_vph"] = round(scenario_vph, 2)
            tod_rows.append(
                {
                    "scenario": period["scenario"],
                    "street_name": demand["street_name"],
                    "direction": demand["direction"],
                    "axis": demand["axis"],
                    "demand_id": demand["demand_id"],
                    "flow_vph": round(scenario_vph, 2),
                    "scenario_total_vph": round(base_hourly_total * period["average_factor"], 2),
                    "baseline_daily_divisor": HOUSTON_BASELINE_DAILY_DIVISOR,
                    "share_of_directional_total": round(share, 6),
                }
            )
        wide_rows.append(wide_row)
    return wide_rows, tod_rows, base_hourly_total, raw_total


def direction_to_vector(direction: str) -> tuple[int, int]:
    lookup = {
        "eastbound": (1, 0),
        "westbound": (-1, 0),
        "northbound": (0, 1),
        "southbound": (0, -1),
    }
    return lookup[direction]


def vector_to_direction(vector: tuple[int, int]) -> str:
    lookup = {
        (1, 0): "eastbound",
        (-1, 0): "westbound",
        (0, 1): "northbound",
        (0, -1): "southbound",
    }
    return lookup[vector]


def left_direction(direction: str) -> str:
    dx, dy = direction_to_vector(direction)
    return vector_to_direction((-dy, dx))


def right_direction(direction: str) -> str:
    dx, dy = direction_to_vector(direction)
    return vector_to_direction((dy, -dx))


def build_turning_distribution_rows(signals: list[dict]) -> list[dict]:
    rows = []
    for signal in signals:
        names = set(signal["intersection_name"].split(" & "))
        row_street = next(name for name in HOUSTON_SIGNAL_GRID_ROWS if name in names)
        column_street = next(name for name in HOUSTON_SIGNAL_GRID_COLUMNS if name in names)
        approaches = [
            {
                "axis": "horizontal",
                "inbound_street": row_street,
                "inbound_direction": HOUSTON_ROW_DIRECTIONS[row_street],
                "cross_street": column_street,
                "cross_direction": HOUSTON_COLUMN_DIRECTIONS[column_street],
                "turn_share": 0.10,
            },
            {
                "axis": "vertical",
                "inbound_street": column_street,
                "inbound_direction": HOUSTON_COLUMN_DIRECTIONS[column_street],
                "cross_street": row_street,
                "cross_direction": HOUSTON_ROW_DIRECTIONS[row_street],
                "turn_share": 0.06,
            },
        ]
        for approach in approaches:
            legal_left = left_direction(approach["inbound_direction"]) == approach["cross_direction"]
            legal_right = right_direction(approach["inbound_direction"]) == approach["cross_direction"]
            left_prob = approach["turn_share"] if legal_left else 0.0
            right_prob = approach["turn_share"] if legal_right else 0.0
            through_prob = 1.0 - left_prob - right_prob
            rows.append(
                {
                    "signal_id": signal["signal_id"],
                    "intersection_name": signal["intersection_name"],
                    "axis": approach["axis"],
                    "inbound_street": approach["inbound_street"],
                    "inbound_direction": approach["inbound_direction"],
                    "through_street": approach["inbound_street"],
                    "through_direction": approach["inbound_direction"],
                    "left_street": approach["cross_street"] if legal_left else "",
                    "left_direction": approach["cross_direction"] if legal_left else "",
                    "left_probability": round(left_prob, 4),
                    "right_street": approach["cross_street"] if legal_right else "",
                    "right_direction": approach["cross_direction"] if legal_right else "",
                    "right_probability": round(right_prob, 4),
                    "through_probability": round(through_prob, 4),
                    "source": (
                        "Baseline one-way grid split. Illegal wrong-way turns are zero; "
                        "horizontal approaches use 90/10 through/turn and vertical approaches use 94/6."
                    ),
                }
            )
    return rows


def signal_grid_parts(signal: dict) -> tuple[str, str]:
    names = set(signal["intersection_name"].split(" & "))
    row_street = next(name for name in HOUSTON_SIGNAL_GRID_ROWS if name in names)
    column_street = next(name for name in HOUSTON_SIGNAL_GRID_COLUMNS if name in names)
    return row_street, column_street


def build_signal_timing_rows(signals: list[dict], demand_rows: list[dict]) -> dict[str, list[dict]]:
    demand_by_scenario_street = {}
    for demand in demand_rows:
        for scenario in HOUSTON_TIMING_SCENARIOS:
            demand_by_scenario_street[(scenario, demand["street_name"])] = float(demand[f"{scenario}_vph"])

    timing_by_scenario = {}
    for scenario, settings in HOUSTON_TIMING_SCENARIOS.items():
        cycle = float(settings["target_cycle_s"])
        clearance_total = 8.0
        effective_green = cycle - clearance_total
        rows = []
        for signal in signals:
            row_street, column_street = signal_grid_parts(signal)
            row_flow = demand_by_scenario_street[(scenario, row_street)]
            column_flow = demand_by_scenario_street[(scenario, column_street)]
            row_share = row_flow / max(row_flow + column_flow, 1.0)
            row_share = min(0.65, max(0.35, row_share))
            row_green = effective_green * row_share
            column_green = effective_green - row_green
            rows.append(
                {
                    "scenario": scenario,
                    "signal_id": signal["signal_id"],
                    "intersection_name": signal["intersection_name"],
                    "cycle_s": round(cycle, 2),
                    "row_street": row_street,
                    "row_direction": HOUSTON_ROW_DIRECTIONS[row_street],
                    "row_flow_vph": round(row_flow, 2),
                    "row_green_s": round(row_green, 2),
                    "row_yellow_allred_s": 4.0,
                    "row_red_s": round(cycle - row_green, 2),
                    "column_street": column_street,
                    "column_direction": HOUSTON_COLUMN_DIRECTIONS[column_street],
                    "column_flow_vph": round(column_flow, 2),
                    "column_green_s": round(column_green, 2),
                    "column_yellow_allred_s": 4.0,
                    "column_red_s": round(cycle - column_green, 2),
                    "split_rule": "Webster-style demand proportional split with 35%-65% bounds and 8 s total clearance.",
                }
            )
        timing_by_scenario[scenario] = rows
    return timing_by_scenario


def derive_signal_links(signals: list[dict], nodes: dict[str, tuple[float, float]], ways: list[OsmWay]) -> list[dict]:
    signal_lookup = {signal["signal_id"]: signal for signal in signals}
    links = {}

    street_groups: dict[str, list[dict]] = defaultdict(list)
    for signal in signals:
        for street_name in signal["intersection_name"].split(" & "):
            street_groups[street_name].append(signal)

    for street_name, street_signals in street_groups.items():
        if len(street_signals) < 2:
            continue

        mean_lon = sum(signal["lon"] for signal in street_signals) / len(street_signals)
        mean_lat = sum(signal["lat"] for signal in street_signals) / len(street_signals)
        cov_xx = sum((signal["lon"] - mean_lon) ** 2 for signal in street_signals)
        cov_yy = sum((signal["lat"] - mean_lat) ** 2 for signal in street_signals)
        cov_xy = sum((signal["lon"] - mean_lon) * (signal["lat"] - mean_lat) for signal in street_signals)
        angle = 0.5 * math.atan2(2 * cov_xy, cov_xx - cov_yy)
        axis_x = math.cos(angle)
        axis_y = math.sin(angle)

        ordered = sorted(
            street_signals,
            key=lambda signal: (signal["lon"] - mean_lon) * axis_x + (signal["lat"] - mean_lat) * axis_y,
        )
        for source_signal, target_signal in zip(ordered, ordered[1:]):
            source = source_signal["signal_id"]
            target = target_signal["signal_id"]
            if source == target:
                continue
            key = tuple(sorted((source, target)))
            distance = haversine_m(
                signal_lookup[key[0]]["lat"],
                signal_lookup[key[0]]["lon"],
                signal_lookup[key[1]]["lat"],
                signal_lookup[key[1]]["lon"],
            )
            if key not in links or distance < links[key]["distance_m"]:
                links[key] = {
                    "from": key[0],
                    "to": key[1],
                    "street_name": street_name,
                    "distance_m": round(distance, 2),
                    "from_streets": signal_lookup[key[0]]["intersection_name"],
                    "to_streets": signal_lookup[key[1]]["intersection_name"],
                    "derivation": "consecutive_selected_signals_on_same_named_street",
                }
    return sorted(links.values(), key=lambda row: (row["from"], row["to"]))


def street_signals(signals: list[dict], street_name: str) -> list[dict]:
    return [
        signal
        for signal in signals
        if street_name in signal["intersection_name"].split(" & ")
    ]


def draw_network(
    path_base: Path,
    nodes: dict[str, tuple[float, float]],
    ways: list[OsmWay],
    signals: list[dict] | None = None,
    focus_signals: list[dict] | None = None,
) -> None:
    path_base.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 9))
    for way in ways:
        coords = [nodes[node_id] for node_id in way.node_ids if node_id in nodes]
        if len(coords) < 2:
            continue
        lats = [lat for lat, _ in coords]
        lons = [lon for _, lon in coords]
        linewidth = 1.8 if way.highway in {"primary", "secondary"} else 1.1
        color = "#202020" if way.highway in {"primary", "secondary", "tertiary"} else "#888888"
        ax.plot(lons, lats, color=color, linewidth=linewidth, alpha=0.85, zorder=1)

    if signals:
        for signal in signals:
            ax.scatter(
                [signal["lon"]],
                [signal["lat"]],
                marker="s",
                s=74,
                facecolors="none",
                edgecolors="#d7191c",
                linewidths=1.8,
                zorder=3,
            )
            ax.text(
                signal["lon"] + 0.00008,
                signal["lat"] + 0.00003,
                signal["signal_id"],
                fontsize=7,
                color="#111111",
                zorder=4,
            )

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.grid(True, linewidth=0.3, color="#dddddd")
    ax.set_title("Downtown Houston OSM network" + (" with 32 signalized intersections" if signals else ""))
    if focus_signals:
        lons = [signal["lon"] for signal in focus_signals]
        lats = [signal["lat"] for signal in focus_signals]
        lon_padding = max((max(lons) - min(lons)) * 0.14, 0.0006)
        lat_padding = max((max(lats) - min(lats)) * 0.14, 0.0006)
        ax.set_xlim(min(lons) - lon_padding, max(lons) + lon_padding)
        ax.set_ylim(min(lats) - lat_padding, max(lats) + lat_padding)
    fig.tight_layout()
    fig.savefig(path_base.with_suffix(".png"), dpi=220)
    fig.savefig(path_base.with_suffix(".svg"))
    plt.close(fig)


def draw_baseline_demand(
    path_base: Path,
    nodes: dict[str, tuple[float, float]],
    ways: list[OsmWay],
    signals: list[dict],
    demand_rows: list[dict],
) -> None:
    path_base.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 9))
    for way in ways:
        coords = [nodes[node_id] for node_id in way.node_ids if node_id in nodes]
        if len(coords) < 2:
            continue
        lats = [lat for lat, _ in coords]
        lons = [lon for _, lon in coords]
        linewidth = 1.5 if way.highway in {"primary", "secondary"} else 0.9
        color = "#2f2f2f" if way.highway in {"primary", "secondary", "tertiary"} else "#999999"
        ax.plot(lons, lats, color=color, linewidth=linewidth, alpha=0.55, zorder=1)

    max_vph = max(row["base_hourly_vph"] for row in demand_rows)
    for row in demand_rows:
        members = street_signals(signals, row["street_name"])
        if len(members) < 2:
            continue
        if row["axis"] == "horizontal":
            ordered = sorted(members, key=lambda signal: signal["lon"])
            start = ordered[0] if row["direction"] == "eastbound" else ordered[-1]
            end = ordered[-1] if row["direction"] == "eastbound" else ordered[0]
            color = "#d7191c"
            label_offset = 0.00008
        else:
            ordered = sorted(members, key=lambda signal: signal["lat"])
            start = ordered[0] if row["direction"] == "northbound" else ordered[-1]
            end = ordered[-1] if row["direction"] == "northbound" else ordered[0]
            color = "#7a1fa2"
            label_offset = 0.00012

        width = 1.4 + 4.0 * row["base_hourly_vph"] / max_vph
        ax.annotate(
            "",
            xy=(end["lon"], end["lat"]),
            xytext=(start["lon"], start["lat"]),
            arrowprops={
                "arrowstyle": "->",
                "color": color,
                "lw": width,
                "alpha": 0.82,
                "shrinkA": 12,
                "shrinkB": 12,
            },
            zorder=3,
        )
        ax.text(
            (start["lon"] + end["lon"]) / 2,
            (start["lat"] + end["lat"]) / 2 + label_offset,
            f"{row['demand_id']} {row['base_hourly_vph']:.0f}",
            fontsize=8,
            color=color,
            weight="bold",
            ha="center",
            va="center",
            zorder=4,
        )

    for signal in signals:
        ax.scatter(
            [signal["lon"]],
            [signal["lat"]],
            marker="s",
            s=52,
            facecolors="white",
            edgecolors="#111111",
            linewidths=1.0,
            zorder=5,
        )

    lons = [signal["lon"] for signal in signals]
    lats = [signal["lat"] for signal in signals]
    lon_padding = max((max(lons) - min(lons)) * 0.14, 0.0006)
    lat_padding = max((max(lats) - min(lats)) * 0.14, 0.0006)
    ax.set_xlim(min(lons) - lon_padding, max(lons) + lon_padding)
    ax.set_ylim(min(lats) - lat_padding, max(lats) + lat_padding)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.grid(True, linewidth=0.3, color="#dddddd")
    ax.set_title("Houston baseline directional demand, base hour vph")
    fig.tight_layout()
    fig.savefig(path_base.with_suffix(".png"), dpi=220)
    fig.savefig(path_base.with_suffix(".svg"))
    plt.close(fig)


def unit_vector_from_direction(direction: str) -> tuple[float, float]:
    dx, dy = direction_to_vector(direction)
    return float(dx), float(dy)


def signal_lookup(signals: list[dict]) -> dict[str, dict]:
    return {signal["signal_id"]: signal for signal in signals}


def street_sequence(signals: list[dict], street_name: str) -> list[str]:
    members = [
        signal
        for signal in signals
        if street_name in signal["intersection_name"].split(" & ")
    ]
    if street_name in HOUSTON_SIGNAL_GRID_ROWS:
        members.sort(key=lambda signal: HOUSTON_SIGNAL_GRID_COLUMNS.index(signal_grid_parts(signal)[1]))
    else:
        members.sort(key=lambda signal: HOUSTON_SIGNAL_GRID_ROWS.index(signal_grid_parts(signal)[0]))
    return [signal["signal_id"] for signal in members]


def timing_lookup(timing_rows: list[dict]) -> dict[tuple[str, str], float]:
    lookup = {}
    for row in timing_rows:
        lookup[(row["signal_id"], row["row_street"])] = float(row["row_green_s"])
        lookup[(row["signal_id"], row["column_street"])] = float(row["column_green_s"])
    return lookup


def hour_label_to_index(hour_label: str) -> int:
    return int(hour_label.split(":")[0])


def street_direction(street_name: str) -> str:
    if street_name in HOUSTON_ROW_DIRECTIONS:
        return HOUSTON_ROW_DIRECTIONS[street_name]
    return HOUSTON_COLUMN_DIRECTIONS[street_name]


def downstream_signal_id(signal_id: str, street_name: str, sequences: dict[str, list[str]]) -> str | None:
    sequence = sequences[street_name]
    index = sequence.index(signal_id)
    direction = street_direction(street_name)
    next_index = index + 1 if direction in {"eastbound", "northbound"} else index - 1
    if 0 <= next_index < len(sequence):
        return sequence[next_index]
    return None


def boundary_entry_signal_id(street_name: str, sequences: dict[str, list[str]]) -> str:
    sequence = sequences[street_name]
    direction = street_direction(street_name)
    return sequence[0] if direction in {"eastbound", "northbound"} else sequence[-1]


def street_hour_boundary_multiplier(street_name: str, hour_index: int) -> float:
    street_index = (HOUSTON_SIGNAL_GRID_ROWS + HOUSTON_SIGNAL_GRID_COLUMNS).index(street_name)
    direction = street_direction(street_name)
    am_peak = math.exp(-0.5 * ((hour_index - 8) / 1.7) ** 2)
    pm_peak = math.exp(-0.5 * ((hour_index - 17) / 1.8) ** 2)
    direction_vec = unit_vector_from_direction(direction)
    inbound_hint = direction_vec[0] * 0.30 + direction_vec[1] * 0.70
    street_wave = 1.0 + 0.10 * math.sin(2 * math.pi * (hour_index + 2 * street_index) / 24.0)
    commute_wave = 1.0 + 0.18 * inbound_hint * am_peak - 0.18 * inbound_hint * pm_peak
    return max(0.55, street_wave * commute_wave)


def build_hourly_link_demand_rows(
    signals: list[dict],
    signal_links: list[dict],
    demand_rows: list[dict],
) -> list[dict]:
    base_flow_by_street = {row["street_name"]: float(row["base_hourly_vph"]) for row in demand_rows}
    sequences = {
        street: street_sequence(signals, street)
        for street in HOUSTON_SIGNAL_GRID_ROWS + HOUSTON_SIGNAL_GRID_COLUMNS
    }
    link_lookup = {tuple(sorted((link["from"], link["to"]))): link for link in signal_links}
    all_streets = HOUSTON_SIGNAL_GRID_ROWS + HOUSTON_SIGNAL_GRID_COLUMNS
    hourly_rows = []

    for hour_label, hourly_count, hourly_factor in HOURLY_DEMAND:
        hour_index = hour_label_to_index(hour_label)
        external_approach: dict[tuple[str, str], float] = defaultdict(float)
        boundary_multiplier_by_street = {}
        for street in all_streets:
            multiplier = street_hour_boundary_multiplier(street, hour_index)
            boundary_multiplier_by_street[street] = multiplier
            entry_signal = boundary_entry_signal_id(street, sequences)
            external_approach[(entry_signal, street)] += base_flow_by_street[street] * hourly_factor * multiplier

        link_flow: dict[tuple[str, str, str], float] = defaultdict(float)
        for _ in range(120):
            approach_flow: dict[tuple[str, str], float] = defaultdict(float)
            approach_flow.update(external_approach)
            for (source, target, street), flow in link_flow.items():
                approach_flow[(target, street)] += flow

            new_link_flow: dict[tuple[str, str, str], float] = defaultdict(float)
            for signal in signals:
                signal_id = signal["signal_id"]
                row_street, column_street = signal_grid_parts(signal)
                for inbound_street, cross_street, turn_share in [
                    (row_street, column_street, 0.10),
                    (column_street, row_street, 0.06),
                ]:
                    inflow = approach_flow[(signal_id, inbound_street)]
                    if inflow <= 0:
                        continue
                    inbound_direction = street_direction(inbound_street)
                    cross_direction = street_direction(cross_street)
                    legal_turn = (
                        left_direction(inbound_direction) == cross_direction
                        or right_direction(inbound_direction) == cross_direction
                    )
                    through_share = 1.0 - (turn_share if legal_turn else 0.0)
                    through_target = downstream_signal_id(signal_id, inbound_street, sequences)
                    if through_target:
                        new_link_flow[(signal_id, through_target, inbound_street)] += inflow * through_share
                    turn_target = downstream_signal_id(signal_id, cross_street, sequences)
                    if legal_turn and turn_target:
                        new_link_flow[(signal_id, turn_target, cross_street)] += inflow * turn_share

            max_delta = 0.0
            all_keys = set(link_flow) | set(new_link_flow)
            for key in all_keys:
                max_delta = max(max_delta, abs(new_link_flow.get(key, 0.0) - link_flow.get(key, 0.0)))
            link_flow = new_link_flow
            if max_delta < 0.01:
                break

        for link in signal_links:
            street = link["street_name"]
            source = link["from"]
            target = link["to"]
            direction = street_direction(street)
            directed_source = source
            directed_target = target
            if downstream_signal_id(source, street, sequences) != target:
                directed_source = target
                directed_target = source
            key = tuple(sorted((source, target)))
            base_flow = base_flow_by_street[street]
            flow = link_flow.get((directed_source, directed_target, street), 0.0)
            hourly_rows.append(
                {
                    "hour": hour_label,
                    "hour_index": hour_index,
                    "hourly_count": hourly_count,
                    "hourly_factor": hourly_factor,
                    "from": source,
                    "to": target,
                    "directed_from": directed_source,
                    "directed_to": directed_target,
                    "street_name": street,
                    "direction": direction,
                    "distance_m": float(link_lookup[key]["distance_m"]),
                    "base_boundary_flow_vph": round(base_flow, 2),
                    "boundary_multiplier": round(boundary_multiplier_by_street[street], 4),
                    "flow_vph": round(flow, 2),
                    "assignment_note": "Conservative turning-flow assignment from boundary street demand.",
                }
            )
    return hourly_rows


def build_hourly_node_balance_rows(
    signals: list[dict],
    hourly_link_rows: list[dict],
    demand_rows: list[dict],
) -> list[dict]:
    base_flow_by_street = {row["street_name"]: float(row["base_hourly_vph"]) for row in demand_rows}
    sequences = {
        street: street_sequence(signals, street)
        for street in HOUSTON_SIGNAL_GRID_ROWS + HOUSTON_SIGNAL_GRID_COLUMNS
    }
    signal_ids = [signal["signal_id"] for signal in signals]
    rows = []
    for hour_label, hourly_count, hourly_factor in HOURLY_DEMAND:
        hour_index = hour_label_to_index(hour_label)
        internal_in: dict[str, float] = defaultdict(float)
        internal_out: dict[str, float] = defaultdict(float)
        for row in hourly_link_rows:
            if row["hour"] != hour_label:
                continue
            flow = float(row["flow_vph"])
            internal_out[row["directed_from"]] += flow
            internal_in[row["directed_to"]] += flow

        external_in: dict[str, float] = defaultdict(float)
        for street in HOUSTON_SIGNAL_GRID_ROWS + HOUSTON_SIGNAL_GRID_COLUMNS:
            entry_signal = boundary_entry_signal_id(street, sequences)
            external_in[entry_signal] += (
                base_flow_by_street[street]
                * hourly_factor
                * street_hour_boundary_multiplier(street, hour_index)
            )

        for signal_id in signal_ids:
            row_index = (int(signal_id[1:]) - 1) // len(HOUSTON_SIGNAL_GRID_COLUMNS)
            col_index = (int(signal_id[1:]) - 1) % len(HOUSTON_SIGNAL_GRID_COLUMNS)
            boundary_signal = (
                row_index in {0, len(HOUSTON_SIGNAL_GRID_ROWS) - 1}
                or col_index in {0, len(HOUSTON_SIGNAL_GRID_COLUMNS) - 1}
            )
            total_in = internal_in[signal_id] + external_in[signal_id]
            net_boundary_exchange = total_in - internal_out[signal_id]
            rows.append(
                {
                    "hour": hour_label,
                    "hour_index": hour_index,
                    "signal_id": signal_id,
                    "is_boundary_signal": "yes" if boundary_signal else "no",
                    "internal_in_vph": round(internal_in[signal_id], 3),
                    "external_in_vph": round(external_in[signal_id], 3),
                    "internal_out_vph": round(internal_out[signal_id], 3),
                    "net_boundary_exchange_vph": round(net_boundary_exchange, 3),
                    "conservation_ok": "yes" if boundary_signal or abs(net_boundary_exchange) < 0.05 else "no",
                }
            )
    return rows


def scenario_link_flows(hourly_link_rows: list[dict], scenario: str) -> dict[tuple[str, str], float]:
    hour_indices = set(HOUSTON_TOD_HOUR_INDICES[scenario])
    grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in hourly_link_rows:
        if int(row["hour_index"]) in hour_indices:
            grouped[tuple(sorted((row["from"], row["to"])))] .append(float(row["flow_vph"]))
    return {key: sum(values) / len(values) for key, values in grouped.items() if values}


def estimate_local_cycle_lengths(
    signals: list[dict],
    signal_links: list[dict],
    link_flows: dict[tuple[str, str], float],
) -> dict[str, float]:
    signal_flows: dict[str, dict[str, list[float]]] = {
        signal["signal_id"]: {"row": [], "column": []}
        for signal in signals
    }
    for link in signal_links:
        key = tuple(sorted((link["from"], link["to"])))
        flow = link_flows.get(key, 0.0)
        axis = "row" if link["street_name"] in HOUSTON_SIGNAL_GRID_ROWS else "column"
        signal_flows[link["from"]][axis].append(flow)
        signal_flows[link["to"]][axis].append(flow)

    cycles = {}
    lost_time = 8.0
    saturation_flow = 4000.0
    for signal_id, axis_flows in signal_flows.items():
        row_flow = max(axis_flows["row"] or [0.0])
        column_flow = max(axis_flows["column"] or [0.0])
        y_sum = min(0.96, row_flow / saturation_flow + column_flow / saturation_flow)
        cycle = (1.5 * lost_time + 5.0) / max(0.08, 1.0 - y_sum)
        cycles[signal_id] = min(180.0, max(45.0, cycle))
    return cycles


def build_scn_link_demands(
    signals: list[dict],
    signal_links: list[dict],
    demand_tod_rows: list[dict],
    timing_rows: list[dict],
    scenario: str,
    hourly_link_rows: list[dict],
) -> tuple[list[dict], dict[tuple[str, str], float]]:
    signal_by_id = signal_lookup(signals)
    green_lookup = timing_lookup(timing_rows)
    link_flows = scenario_link_flows(hourly_link_rows, scenario)
    local_cycles = estimate_local_cycle_lengths(signals, signal_links, link_flows)
    settings = HOUSTON_TIMING_SCENARIOS[scenario]
    common_cycle = float(settings["target_cycle_s"])
    raw_rows = []
    for link in signal_links:
        source = signal_by_id[link["from"]]
        target = signal_by_id[link["to"]]
        street = link["street_name"]
        direction = HOUSTON_ROW_DIRECTIONS.get(street, HOUSTON_COLUMN_DIRECTIONS.get(street))
        key = tuple(sorted((link["from"], link["to"])))
        weighted_flow = link_flows[key]
        local_cycle_from = local_cycles[link["from"]]
        local_cycle_to = local_cycles[link["to"]]
        cycle_mismatch_drawback = abs(local_cycle_from - local_cycle_to) * 3600.0 / common_cycle
        raw_rows.append(
            {
                "scenario": scenario,
                "from": link["from"],
                "to": link["to"],
                "street_name": street,
                "direction": direction,
                "distance_m": float(link["distance_m"]),
                "weighted_flow": round(weighted_flow, 2),
                "green_band_s": round(min(green_lookup[(link["from"], street)], green_lookup[(link["to"], street)]), 2),
                "local_cycle_from_s": round(local_cycle_from, 2),
                "local_cycle_to_s": round(local_cycle_to, 2),
                "cycle_mismatch_drawback": round(cycle_mismatch_drawback, 3),
            }
        )

    positive = sorted(row["weighted_flow"] for row in raw_rows if row["weighted_flow"] > 0)
    demand_scale = positive[len(positive) // 2] if positive else 1.0
    weights = {}
    for row in raw_rows:
        demand_multiplier = min(1.35, max(0.65, row["weighted_flow"] / max(demand_scale, 1.0)))
        distance_decay = max(0.0, 1.0 - row["distance_m"] / 800.0)
        coordination_benefit = row["green_band_s"] * 3600.0 / common_cycle * distance_decay * demand_multiplier
        cycle_penalty = SCN_CYCLE_MISMATCH_ETA * row["cycle_mismatch_drawback"]
        weight = coordination_benefit - cycle_penalty
        row["demand_multiplier"] = round(demand_multiplier, 6)
        row["distance_decay"] = round(distance_decay, 6)
        row["coordination_benefit"] = round(coordination_benefit, 3)
        row["cycle_penalty"] = round(cycle_penalty, 3)
        row["scn_weight"] = round(weight, 3)
        weights[tuple(sorted((row["from"], row["to"])))] = weight
    return raw_rows, weights


def path_score(path: list[str], edge_weights: dict[tuple[str, str], float]) -> float:
    total = 0.0
    for source, target in zip(path, path[1:]):
        total += edge_weights.get(tuple(sorted((source, target))), 0.0)
    return total


def internal_block_score(block: list[str], edge_weights: dict[tuple[str, str], float]) -> float:
    nodes = set(block)
    total = 0.0
    for row_idx in range(len(HOUSTON_SIGNAL_GRID_ROWS)):
        for col_idx in range(len(HOUSTON_SIGNAL_GRID_COLUMNS)):
            signal_id = f"H{row_idx * 4 + col_idx + 1:02d}"
            if signal_id not in nodes:
                continue
            if col_idx + 1 < len(HOUSTON_SIGNAL_GRID_COLUMNS):
                right_id = f"H{row_idx * 4 + col_idx + 2:02d}"
                if right_id in nodes:
                    total += edge_weights.get(tuple(sorted((signal_id, right_id))), 0.0)
            if row_idx + 1 < len(HOUSTON_SIGNAL_GRID_ROWS):
                up_id = f"H{(row_idx + 1) * 4 + col_idx + 1:02d}"
                if up_id in nodes:
                    total += edge_weights.get(tuple(sorted((signal_id, up_id))), 0.0)
    return total


def network_block_bonus(row_count: int, col_count: int) -> float:
    return MOTIF_SELECTION_BONUS["network"]


def enumerate_houston_partition_candidates(signals: list[dict], edge_weights: dict[tuple[str, str], float]) -> list[dict]:
    candidates = []
    for street in HOUSTON_SIGNAL_GRID_ROWS + HOUSTON_SIGNAL_GRID_COLUMNS:
        sequence = street_sequence(signals, street)
        max_len = 5 if street in HOUSTON_SIGNAL_GRID_COLUMNS else 4
        for length in range(2, min(max_len, len(sequence)) + 1):
            for start in range(0, len(sequence) - length + 1):
                path = sequence[start : start + length]
                score = path_score(path, edge_weights)
                if score <= 0:
                    continue
                motif_type = f"P{length}"
                candidates.append(
                    {
                        "type": motif_type,
                        "signals": path,
                        "weight": round(score, 3),
                        "motif_bonus": MOTIF_SELECTION_BONUS["path"],
                        "selection_score": round(score * MOTIF_SELECTION_BONUS["path"], 3),
                        "description": f"{street} arterial progression",
                    }
                )

    for row_count in range(2, len(HOUSTON_SIGNAL_GRID_ROWS) + 1):
        for col_count in range(2, len(HOUSTON_SIGNAL_GRID_COLUMNS) + 1):
            for row_start in range(0, len(HOUSTON_SIGNAL_GRID_ROWS) - row_count + 1):
                for col_start in range(0, len(HOUSTON_SIGNAL_GRID_COLUMNS) - col_count + 1):
                    block = [
                        f"H{row_idx * 4 + col_idx + 1:02d}"
                        for row_idx in range(row_start, row_start + row_count)
                        for col_idx in range(col_start, col_start + col_count)
                    ]
                    score = internal_block_score(block, edge_weights)
                    if score <= 0:
                        continue
                    motif_type = f"N{row_count}x{col_count}"
                    bonus = network_block_bonus(row_count, col_count)
                    candidates.append(
                        {
                            "type": motif_type,
                            "signals": block,
                            "weight": round(score, 3),
                            "motif_bonus": round(bonus, 3),
                            "selection_score": round(score * bonus, 3),
                            "description": f"{row_count}x{col_count} connected network progression block",
                        }
                    )
    return sorted(candidates, key=lambda item: (item["selection_score"], item["weight"]), reverse=True)


def select_houston_partitions(signals: list[dict], edge_weights: dict[tuple[str, str], float]) -> list[dict]:
    candidates = enumerate_houston_partition_candidates(signals, edge_weights)
    signal_ids = [signal["signal_id"] for signal in signals]
    bit_index = {signal_id: idx for idx, signal_id in enumerate(signal_ids)}

    candidate_items = []
    for candidate in candidates:
        mask = 0
        for signal_id in candidate["signals"]:
            mask |= 1 << bit_index[signal_id]
        if float(candidate["selection_score"]) > 0:
            candidate_items.append((mask, candidate))

    dp: dict[int, tuple[float, list[dict]]] = {0: (0.0, [])}
    for candidate_mask, candidate in candidate_items:
        current_states = list(dp.items())
        for mask, (score, chosen) in current_states:
            if mask & candidate_mask:
                continue
            new_mask = mask | candidate_mask
            new_score = score + float(candidate["selection_score"])
            if new_mask not in dp or new_score > dp[new_mask][0]:
                dp[new_mask] = (new_score, chosen + [candidate])
        if len(dp) > 200000:
            retained = sorted(
                dp.items(),
                key=lambda item: (item[1][0], item[0].bit_count(), -len(item[1][1])),
                reverse=True,
            )[:100000]
            dp = dict(retained)

    _, selected = max(
        dp.values(),
        key=lambda item: (
            item[0],
            sum(len(group["signals"]) for group in item[1]),
            -len(item[1]),
        ),
    )
    used = {signal_id for group in selected for signal_id in group["signals"]}

    selected = sorted(selected, key=lambda group: min(int(signal_id[1:]) for signal_id in group["signals"]))
    for signal in signals:
        if signal["signal_id"] not in used:
            selected.append(
                {
                    "type": "K1",
                    "signals": [signal["signal_id"]],
                    "weight": 0.0,
                    "motif_bonus": 1.0,
                    "selection_score": 0.0,
                    "description": "isolated signal timing",
                }
            )
    return selected


def draw_partition(
    path_base: Path,
    nodes: dict[str, tuple[float, float]],
    ways: list[OsmWay],
    signals: list[dict],
    groups: list[dict],
    scenario: str,
) -> None:
    path_base.parent.mkdir(parents=True, exist_ok=True)
    colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf", "#8c564b", "#e377c2"]
    fig, ax = plt.subplots(figsize=(9, 9))
    for way in ways:
        coords = [nodes[node_id] for node_id in way.node_ids if node_id in nodes]
        if len(coords) < 2:
            continue
        ax.plot([lon for _, lon in coords], [lat for lat, _ in coords], color="#999999", linewidth=0.8, alpha=0.35)

    signal_by_id = signal_lookup(signals)
    for idx, group in enumerate(groups):
        color = colors[idx % len(colors)]
        group_signals = [signal_by_id[sid] for sid in group["signals"]]
        ax.scatter(
            [float(signal["lon"]) for signal in group_signals],
            [float(signal["lat"]) for signal in group_signals],
            s=86,
            color=color,
            edgecolors="#111111",
            linewidths=0.6,
            zorder=4,
            label=f"G{idx + 1} {group['type']}",
        )
        if len(group_signals) > 1:
            ax.plot(
                [float(signal["lon"]) for signal in group_signals],
                [float(signal["lat"]) for signal in group_signals],
                color=color,
                linewidth=3.0,
                alpha=0.82,
                zorder=3,
            )
        for signal in group_signals:
            ax.text(float(signal["lon"]) + 0.00004, float(signal["lat"]) + 0.00003, signal["signal_id"], fontsize=7)

    lons = [float(signal["lon"]) for signal in signals]
    lats = [float(signal["lat"]) for signal in signals]
    lon_padding = max((max(lons) - min(lons)) * 0.14, 0.0006)
    lat_padding = max((max(lats) - min(lats)) * 0.14, 0.0006)
    ax.set_xlim(min(lons) - lon_padding, max(lons) + lon_padding)
    ax.set_ylim(min(lats) - lat_padding, max(lats) + lat_padding)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.grid(True, linewidth=0.3, color="#dddddd")
    ax.set_title(f"Houston partition: {scenario}")
    ax.legend(loc="upper left", fontsize=7, ncol=2, frameon=True)
    fig.tight_layout()
    fig.savefig(path_base.with_suffix(".png"), dpi=220)
    fig.savefig(path_base.with_suffix(".svg"))
    plt.close(fig)


def draw_signal_link_network(
    path_base: Path,
    nodes: dict[str, tuple[float, float]],
    ways: list[OsmWay],
    signals: list[dict],
    signal_links: list[dict],
) -> None:
    path_base.parent.mkdir(parents=True, exist_ok=True)
    signal_by_id = signal_lookup(signals)
    fig, ax = plt.subplots(figsize=(10, 10))
    for way in ways:
        coords = [nodes[node_id] for node_id in way.node_ids if node_id in nodes]
        if len(coords) < 2:
            continue
        ax.plot(
            [lon for _, lon in coords],
            [lat for lat, _ in coords],
            color="#d0d0d0",
            linewidth=0.8,
            alpha=0.65,
            zorder=1,
        )

    for link in signal_links:
        a = signal_by_id[link["from"]]
        b = signal_by_id[link["to"]]
        street = link["street_name"]
        color = "#d7191c" if street in HOUSTON_SIGNAL_GRID_ROWS else "#7a1fa2"
        ax.plot(
            [float(a["lon"]), float(b["lon"])],
            [float(a["lat"]), float(b["lat"])],
            color=color,
            linewidth=2.1,
            alpha=0.9,
            zorder=3,
        )
        ax.text(
            (float(a["lon"]) + float(b["lon"])) / 2,
            (float(a["lat"]) + float(b["lat"])) / 2,
            street.replace(" Street", "").replace(" Avenue", " Ave"),
            fontsize=6,
            color=color,
            ha="center",
            va="center",
            zorder=4,
        )

    for signal in signals:
        ax.scatter(
            [float(signal["lon"])],
            [float(signal["lat"])],
            marker="s",
            s=74,
            facecolors="white",
            edgecolors="#111111",
            linewidths=1.2,
            zorder=5,
        )
        ax.text(
            float(signal["lon"]) + 0.00004,
            float(signal["lat"]) + 0.00003,
            signal["signal_id"],
            fontsize=8,
            color="#111111",
            zorder=6,
        )

    lons = [float(signal["lon"]) for signal in signals]
    lats = [float(signal["lat"]) for signal in signals]
    lon_padding = max((max(lons) - min(lons)) * 0.16, 0.0006)
    lat_padding = max((max(lats) - min(lats)) * 0.16, 0.0006)
    ax.set_xlim(min(lons) - lon_padding, max(lons) + lon_padding)
    ax.set_ylim(min(lats) - lat_padding, max(lats) + lat_padding)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.grid(True, linewidth=0.3, color="#dddddd")
    ax.set_title("Houston 32-signal connectivity graph")
    fig.tight_layout()
    fig.savefig(path_base.with_suffix(".png"), dpi=220)
    fig.savefig(path_base.with_suffix(".svg"))
    plt.close(fig)


def draw_scn_weight_network(
    path_base: Path,
    nodes: dict[str, tuple[float, float]],
    ways: list[OsmWay],
    signals: list[dict],
    scn_rows: list[dict],
    scenario: str,
) -> None:
    path_base.parent.mkdir(parents=True, exist_ok=True)
    signal_by_id = signal_lookup(signals)
    max_abs_weight = max((abs(float(row["scn_weight"])) for row in scn_rows), default=1.0)
    fig, ax = plt.subplots(figsize=(10, 10))
    for way in ways:
        coords = [nodes[node_id] for node_id in way.node_ids if node_id in nodes]
        if len(coords) < 2:
            continue
        ax.plot(
            [lon for _, lon in coords],
            [lat for lat, _ in coords],
            color="#d7d7d7",
            linewidth=0.7,
            alpha=0.55,
            zorder=1,
        )

    for row in scn_rows:
        a = signal_by_id[row["from"]]
        b = signal_by_id[row["to"]]
        weight = float(row["scn_weight"])
        flow = float(row["weighted_flow"])
        street = row["street_name"]
        color = "#d7191c" if street in HOUSTON_SIGNAL_GRID_ROWS else "#7a1fa2"
        linewidth = 0.7 + 5.0 * abs(weight) / max(max_abs_weight, 1.0)
        x1, y1 = float(a["lon"]), float(a["lat"])
        x2, y2 = float(b["lon"]), float(b["lat"])
        ax.plot(
            [x1, x2],
            [y1, y2],
            color=color,
            linewidth=linewidth,
            alpha=0.82,
            linestyle="--" if weight < 0 else "-",
            zorder=3,
        )
        dx = x2 - x1
        dy = y2 - y1
        norm = math.hypot(dx, dy) or 1.0
        offset_scale = 0.000055
        offset_x = -dy / norm * offset_scale
        offset_y = dx / norm * offset_scale
        ax.text(
            (x1 + x2) / 2 + offset_x,
            (y1 + y2) / 2 + offset_y,
            f"d={flow:.0f}\nw={weight:.0f}",
            fontsize=5.6,
            color="#111111",
            ha="center",
            va="center",
            linespacing=0.85,
            bbox={"boxstyle": "round,pad=0.12", "facecolor": "white", "edgecolor": "none", "alpha": 0.72},
            zorder=5,
        )

    for signal in signals:
        ax.scatter(
            [float(signal["lon"])],
            [float(signal["lat"])],
            marker="s",
            s=62,
            facecolors="white",
            edgecolors="#111111",
            linewidths=1.0,
            zorder=6,
        )
        ax.text(float(signal["lon"]) + 0.00004, float(signal["lat"]) + 0.00003, signal["signal_id"], fontsize=7)

    lons = [float(signal["lon"]) for signal in signals]
    lats = [float(signal["lat"]) for signal in signals]
    lon_padding = max((max(lons) - min(lons)) * 0.16, 0.0006)
    lat_padding = max((max(lats) - min(lats)) * 0.16, 0.0006)
    ax.set_xlim(min(lons) - lon_padding, max(lons) + lon_padding)
    ax.set_ylim(min(lats) - lat_padding, max(lats) + lat_padding)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.grid(True, linewidth=0.3, color="#dddddd")
    ax.set_title(f"Houston SCN link weights: {scenario} (labels: demand vph / SCN weight)")
    fig.tight_layout()
    fig.savefig(path_base.with_suffix(".png"), dpi=220)
    fig.savefig(path_base.with_suffix(".svg"))
    plt.close(fig)


def draw_link_demand_network(
    path_base: Path,
    nodes: dict[str, tuple[float, float]],
    ways: list[OsmWay],
    signals: list[dict],
    scn_rows: list[dict],
    scenario: str,
) -> None:
    path_base.parent.mkdir(parents=True, exist_ok=True)
    signal_by_id = signal_lookup(signals)
    max_flow = max((float(row["weighted_flow"]) for row in scn_rows), default=1.0)
    fig, ax = plt.subplots(figsize=(10, 10))
    for way in ways:
        coords = [nodes[node_id] for node_id in way.node_ids if node_id in nodes]
        if len(coords) < 2:
            continue
        ax.plot(
            [lon for _, lon in coords],
            [lat for lat, _ in coords],
            color="#d7d7d7",
            linewidth=0.7,
            alpha=0.55,
            zorder=1,
        )

    for row in scn_rows:
        a = signal_by_id[row["from"]]
        b = signal_by_id[row["to"]]
        flow = float(row["weighted_flow"])
        street = row["street_name"]
        color = "#d7191c" if street in HOUSTON_SIGNAL_GRID_ROWS else "#7a1fa2"
        linewidth = 1.4 + 5.6 * flow / max(max_flow, 1.0)
        ax.plot(
            [float(a["lon"]), float(b["lon"])],
            [float(a["lat"]), float(b["lat"])],
            color=color,
            linewidth=linewidth,
            alpha=0.78,
            zorder=3,
        )
        ax.text(
            (float(a["lon"]) + float(b["lon"])) / 2,
            (float(a["lat"]) + float(b["lat"])) / 2,
            f"{flow:.0f}",
            fontsize=6,
            color="#111111",
            ha="center",
            va="center",
            zorder=5,
        )

    for signal in signals:
        ax.scatter(
            [float(signal["lon"])],
            [float(signal["lat"])],
            marker="s",
            s=62,
            facecolors="white",
            edgecolors="#111111",
            linewidths=1.0,
            zorder=6,
        )
        ax.text(float(signal["lon"]) + 0.00004, float(signal["lat"]) + 0.00003, signal["signal_id"], fontsize=7)

    lons = [float(signal["lon"]) for signal in signals]
    lats = [float(signal["lat"]) for signal in signals]
    lon_padding = max((max(lons) - min(lons)) * 0.16, 0.0006)
    lat_padding = max((max(lats) - min(lats)) * 0.16, 0.0006)
    ax.set_xlim(min(lons) - lon_padding, max(lons) + lon_padding)
    ax.set_ylim(min(lats) - lat_padding, max(lats) + lat_padding)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.grid(True, linewidth=0.3, color="#dddddd")
    ax.set_title(f"Houston link demand, weighted vph: {scenario}")
    fig.tight_layout()
    fig.savefig(path_base.with_suffix(".png"), dpi=220)
    fig.savefig(path_base.with_suffix(".svg"))
    plt.close(fig)


def draw_hourly_link_demand_heatmap(path_base: Path, hourly_link_rows: list[dict]) -> None:
    path_base.parent.mkdir(parents=True, exist_ok=True)
    link_order = sorted(
        {
            (row["from"], row["to"], row["street_name"])
            for row in hourly_link_rows
        },
        key=lambda item: (item[2], item[0], item[1]),
    )
    hour_order = [hour for hour, _, _ in HOURLY_DEMAND]
    flow_lookup = {
        (row["from"], row["to"], row["street_name"], row["hour"]): float(row["flow_vph"])
        for row in hourly_link_rows
    }
    matrix = [
        [flow_lookup.get((source, target, street, hour), 0.0) for hour in hour_order]
        for source, target, street in link_order
    ]

    fig_height = max(8.0, len(link_order) * 0.18)
    fig, ax = plt.subplots(figsize=(13, fig_height))
    image = ax.imshow(matrix, aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(hour_order)))
    ax.set_xticklabels([hour.split("-")[0] for hour in hour_order], rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(len(link_order)))
    ax.set_yticklabels([f"{source}-{target} {street.replace(' Street', '').replace(' Avenue', 'Ave')}" for source, target, street in link_order], fontsize=6)
    ax.set_xlabel("Hour")
    ax.set_ylabel("Signal link")
    ax.set_title("Houston hourly link demand with spatial variation, vph")
    fig.colorbar(image, ax=ax, label="flow vph", fraction=0.025, pad=0.02)
    fig.tight_layout()
    fig.savefig(path_base.with_suffix(".png"), dpi=220)
    fig.savefig(path_base.with_suffix(".svg"))
    plt.close(fig)


def main() -> None:
    nodes, ways = load_osm()
    red_centers = extract_red_box_centers()
    candidates = extract_candidates(nodes, ways)
    selected = select_continuous_houston_signal_grid(candidates)
    demand_rows, demand_tod_rows, base_hourly_total, raw_directional_total = build_directional_demand_rows()

    selected_rows = []
    for idx, candidate in enumerate(selected, start=1):
        selected_rows.append(
            {
                "signal_id": f"H{idx:02d}",
                "intersection_name": " & ".join(candidate.street_names),
                "lat": round(candidate.lat, 7),
                "lon": round(candidate.lon, 7),
                "raw_osm_node_ids": "|".join(candidate.raw_node_ids),
                "source": "Continuous 8x4 Houston signal grid reconstructed from Network_Signal_Coordination Figure 3(b).",
            }
        )

    signal_links = derive_signal_links(selected_rows, nodes, ways)
    turning_rows = build_turning_distribution_rows(selected_rows)
    timing_by_scenario = build_signal_timing_rows(selected_rows, demand_rows)
    hourly_link_rows = build_hourly_link_demand_rows(selected_rows, signal_links, demand_rows)
    hourly_node_balance_rows = build_hourly_node_balance_rows(selected_rows, hourly_link_rows, demand_rows)
    write_csv(
        DATA_DIR / "signal_nodes.csv",
        selected_rows,
        ["signal_id", "intersection_name", "lat", "lon", "raw_osm_node_ids", "source"],
    )
    write_csv(
        DATA_DIR / "signal_links.csv",
        signal_links,
        ["from", "to", "street_name", "distance_m", "from_streets", "to_streets", "derivation"],
    )
    write_csv(
        DATA_DIR / "demand_hourly_factors.csv",
        [
            {"hour": hour, "hourly_count": count, "hourly_factor": factor}
            for hour, count, factor in HOURLY_DEMAND
        ],
        ["hour", "hourly_count", "hourly_factor"],
    )
    write_csv(
        DATA_DIR / "demand_profile_tod.csv",
        TOD_DEMAND,
        ["scenario", "wahid_term_hours", "network_paper_hours", "average_factor", "description"],
    )
    write_csv(
        DATA_DIR / "baseline_directional_demand.csv",
        demand_rows,
        [
            "demand_id",
            "axis",
            "street_name",
            "direction",
            "raw_sketch_count",
            "baseline_daily_divisor",
            "share_of_directional_total",
            "base_hourly_vph",
            "am_peak_vph",
            "midday_vph",
            "pm_peak_vph",
            "off_peak_vph",
            "note",
        ],
    )
    write_csv(
        DATA_DIR / "baseline_directional_demand_by_tod.csv",
        demand_tod_rows,
        [
            "scenario",
            "street_name",
            "direction",
            "axis",
            "demand_id",
            "flow_vph",
            "scenario_total_vph",
            "baseline_daily_divisor",
            "share_of_directional_total",
        ],
    )
    write_csv(
        DATA_DIR / "hourly_link_demand.csv",
        hourly_link_rows,
        [
            "hour",
            "hour_index",
            "hourly_count",
            "hourly_factor",
            "from",
            "to",
            "street_name",
            "direction",
            "distance_m",
            "directed_from",
            "directed_to",
            "base_boundary_flow_vph",
            "boundary_multiplier",
            "flow_vph",
            "assignment_note",
        ],
    )
    write_csv(
        DATA_DIR / "hourly_node_flow_balance.csv",
        hourly_node_balance_rows,
        [
            "hour",
            "hour_index",
            "signal_id",
            "is_boundary_signal",
            "internal_in_vph",
            "external_in_vph",
            "internal_out_vph",
            "net_boundary_exchange_vph",
            "conservation_ok",
        ],
    )
    write_csv(
        DATA_DIR / "turning_movement_distributions.csv",
        turning_rows,
        [
            "signal_id",
            "intersection_name",
            "axis",
            "inbound_street",
            "inbound_direction",
            "through_street",
            "through_direction",
            "left_street",
            "left_direction",
            "left_probability",
            "right_street",
            "right_direction",
            "right_probability",
            "through_probability",
            "source",
        ],
    )
    for scenario, timing_rows in timing_by_scenario.items():
        write_csv(
            DATA_DIR / f"signal_timing_{scenario}.csv",
            timing_rows,
            [
                "scenario",
                "signal_id",
                "intersection_name",
                "cycle_s",
                "row_street",
                "row_direction",
                "row_flow_vph",
                "row_green_s",
                "row_yellow_allred_s",
                "row_red_s",
                "column_street",
                "column_direction",
                "column_flow_vph",
                "column_green_s",
                "column_yellow_allred_s",
                "column_red_s",
                "split_rule",
            ],
        )

    draw_network(PLOTS_DIR / "houston_downtown_network", nodes, ways, signals=None, focus_signals=selected_rows)
    draw_network(
        PLOTS_DIR / "houston_signalized_intersections",
        nodes,
        ways,
        signals=selected_rows,
        focus_signals=selected_rows,
    )
    draw_baseline_demand(PLOTS_DIR / "houston_baseline_directional_demand", nodes, ways, selected_rows, demand_rows)
    draw_signal_link_network(PLOTS_DIR / "houston_signal_connectivity", nodes, ways, selected_rows, signal_links)
    draw_hourly_link_demand_heatmap(PLOTS_DIR / "houston_hourly_link_demand_heatmap", hourly_link_rows)

    partitions = {}
    for scenario, timing_rows in timing_by_scenario.items():
        scn_rows, edge_weights = build_scn_link_demands(
            selected_rows,
            signal_links,
            demand_tod_rows,
            timing_rows,
            scenario,
            hourly_link_rows,
        )
        groups = select_houston_partitions(selected_rows, edge_weights)
        candidate_rows = enumerate_houston_partition_candidates(selected_rows, edge_weights)
        partitions[scenario] = groups
        write_csv(
            RESULTS_DIR / f"scn_demand_{scenario}.csv",
            scn_rows,
            [
                "scenario",
                "from",
                "to",
                "street_name",
                "direction",
                "distance_m",
                "weighted_flow",
                "green_band_s",
                "local_cycle_from_s",
                "local_cycle_to_s",
                "cycle_mismatch_drawback",
                "demand_multiplier",
                "distance_decay",
                "coordination_benefit",
                "cycle_penalty",
                "scn_weight",
            ],
        )
        write_csv(
            RESULTS_DIR / f"partition_groups_{scenario}.csv",
            [
                {
                    "group_id": f"G{idx:02d}",
                    "motif_type": group["type"],
                    "description": group["description"],
                    "weight": group["weight"],
                    "motif_bonus": group["motif_bonus"],
                    "selection_score": group["selection_score"],
                    "signals": "|".join(group["signals"]),
                }
                for idx, group in enumerate(groups, start=1)
            ],
            ["group_id", "motif_type", "description", "weight", "motif_bonus", "selection_score", "signals"],
        )
        write_csv(
            RESULTS_DIR / f"partition_candidates_{scenario}.csv",
            [
                {
                    "rank": rank,
                    "motif_type": candidate["type"],
                    "description": candidate["description"],
                    "weight": candidate["weight"],
                    "motif_bonus": candidate["motif_bonus"],
                    "selection_score": candidate["selection_score"],
                    "signals": "|".join(candidate["signals"]),
                }
                for rank, candidate in enumerate(candidate_rows, start=1)
            ],
            ["rank", "motif_type", "description", "weight", "motif_bonus", "selection_score", "signals"],
        )
        (RESULTS_DIR / f"partition_{scenario}.json").write_text(json.dumps(groups, indent=2), encoding="utf-8")
        draw_partition(PLOTS_DIR / f"partition_{scenario}", nodes, ways, selected_rows, groups, scenario)
        draw_link_demand_network(PLOTS_DIR / f"link_demand_network_{scenario}", nodes, ways, selected_rows, scn_rows, scenario)
        draw_scn_weight_network(PLOTS_DIR / f"scn_weight_network_{scenario}", nodes, ways, selected_rows, scn_rows, scenario)

    summary = {
        "source_files": {
            "osm": str(OSM_FILE.relative_to(ROOT)),
            "term_paper": str(TERM_PAPER.relative_to(ROOT)),
            "network_paper": str(NETWORK_PAPER.relative_to(ROOT)),
        },
        "network_counts": {
            "osm_nodes": len(nodes),
            "osm_named_highway_ways": len(ways),
            "paper_signal_markers_detected": len(red_centers),
            "selected_signalized_intersections": len(selected_rows),
            "derived_signal_links": len(signal_links),
        },
        "demand_sources": {
            "hourly_factors": "Wahid_CVEN618_Term Paper.pdf Table 2",
            "tod_factors": "Wahid_CVEN618_Term Paper.pdf Table 3",
            "network_paper_tod_windows": "Network_Signal_Coordination.pdf experiment settings",
            "directional_distribution": "User-provided hand-marked Houston corridor sketch, treated as daily or long-period directional volumes and scaled by the calibrated divisor.",
        },
        "baseline_demand_counts": {
            "raw_directional_total": raw_directional_total,
            "base_hourly_total_vph": round(base_hourly_total, 2),
            "baseline_daily_divisor": HOUSTON_BASELINE_DAILY_DIVISOR,
            "directional_flows": len(demand_rows),
            "hourly_signal_link_rows": len(hourly_link_rows),
            "hourly_link_demand_file": str((DATA_DIR / "hourly_link_demand.csv").relative_to(ROOT)),
            "hourly_node_balance_file": str((DATA_DIR / "hourly_node_flow_balance.csv").relative_to(ROOT)),
        },
        "turning_distribution_counts": {
            "inbound_approach_rows": len(turning_rows),
            "horizontal_through_probability": 0.90,
            "vertical_through_probability": 0.94,
            "note": "One-way grid baseline; illegal wrong-way turns have zero probability.",
        },
        "signal_timing": {
            scenario: {
                "target_cycle_s": settings["target_cycle_s"],
                "representative_hour": settings["representative_hour"],
                "commute_bias": settings["commute_bias"],
                "timing_file": str((DATA_DIR / f"signal_timing_{scenario}.csv").relative_to(ROOT)),
                "partition_file": str((PLOTS_DIR / f"partition_{scenario}.png").relative_to(ROOT)),
            }
            for scenario, settings in HOUSTON_TIMING_SCENARIOS.items()
        },
        "partition_solver": {
            "method": "connected-loop motif set packing",
            "scn_edge_weight": "distance-adjusted green-band benefit minus eta times local-cycle mismatch drawback",
            "raw_weight": "sum of internal SCN link weights in the candidate coordination group",
            "selection_score": "raw_weight; no artificial shape bonus is used",
            "motif_selection_bonus": MOTIF_SELECTION_BONUS,
            "candidate_network_motifs": "merged connected C4-loop rectangles from N2x2 through N8x4, including N4x4 and full-network N8x4 when beneficial",
            "candidate_path_motifs": "arterial P2-P5 motifs",
            "hourly_demand_variation": (
                "Wahid hourly demand factors scale boundary street inflows; internal link flows are then propagated "
                "through the one-way grid using the LT/RT/through turning table, so non-boundary nodes satisfy flow conservation."
            ),
            "selection_sequence": (
                "Solve one maximum set-packing problem over network, path, and implicit K1 alternatives. The selected "
                "network candidates represent connected merged C4-loop groups, so groups may be 2x2, 4x4, 8x4, or other "
                "rectangular loop unions depending on SCN weights."
            ),
        },
        "selection_note": (
            "OSM export has no highway=traffic_signals node tags. Signalized intersections are reconstructed "
            "as the continuous 8x4 downtown Houston grid in Network_Signal_Coordination Figure 3(b): rows "
            "Polk, Dallas, Lamar, McKinney, Walker, Rusk, Capitol, Texas by columns Smith, Louisiana, Milam, Travis."
        ),
        "label_order_note": (
            "Houston signal IDs are assigned from the lower-left paper-figure corner, row by row through the "
            "continuous grid: Polk, Dallas, Lamar, McKinney, Walker, Rusk, Capitol, Texas; each row is ordered "
            "Smith, Louisiana, Milam, Travis."
        ),
    }
    (DATA_DIR / "scenario_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    docs = [
        "# Houston Network Extraction",
        "",
        "The Houston OSM export does not contain explicit `highway=traffic_signals` node tags. The 32 signalized intersections are therefore reconstructed from the continuous 8x4 downtown grid shown in `Network_Signal_Coordination.pdf` Figure 3(b), using named OSM street-crossing candidates.",
        "",
        "Signal IDs are assigned to match the paper figure visually: start from the lower-left corner of the highlighted Houston grid, label consecutive intersections left-to-right on each row, then move upward through Polk, Dallas, Lamar, McKinney, Walker, Rusk, Capitol, and Texas. Each row uses the same four continuous columns: Smith, Louisiana, Milam, and Travis.",
        "",
        "## Outputs",
        "",
        "- `data/houston/signal_nodes.csv`: 32 inferred signalized intersection locations.",
        "- `data/houston/signal_links.csv`: signal-to-signal links derived from consecutive selected intersections on each named downtown street.",
        "- `data/houston/turning_movement_distributions.csv`: baseline LT/RT/through probabilities for each signal approach.",
        "- `data/houston/signal_timing_<scenario>.csv`: demand-proportional red/green timing plans for each ToD scenario.",
        "- `data/houston/demand_hourly_factors.csv`: hourly counts and factors from Wahid term paper Table 2.",
        "- `data/houston/demand_profile_tod.csv`: ToD factors from Wahid term paper Table 3 with Network Signal Coordination paper windows included for comparison.",
        "- `data/houston/baseline_directional_demand.csv`: estimated baseline corridor-direction demand split from the hand-marked Houston demand sketch.",
        "- `data/houston/baseline_directional_demand_by_tod.csv`: long-format ToD demand flows for SUMO flow generation.",
        "- `data/houston/hourly_link_demand.csv`: 52 signal-link demands for each hour from a conservative turning-flow assignment.",
        "- `data/houston/hourly_node_flow_balance.csv`: node-level conservation check; only boundary signals are allowed nonzero net exchange with outside traffic.",
        "- `results/houston/plots/houston_downtown_network.png`: OSM network plot.",
        "- `results/houston/plots/houston_signalized_intersections.png`: OSM network with the 32 inferred signals.",
        "- `results/houston/plots/houston_signal_connectivity.png`: the 52-link signal-to-signal connectivity graph used by SCN partitioning.",
        "- `results/houston/plots/houston_baseline_directional_demand.png`: baseline directional demand arrows.",
        "- `results/houston/plots/houston_hourly_link_demand_heatmap.png`: hourly link-demand heatmap showing spatial and temporal demand variation.",
        "- `results/houston/plots/partition_<scenario>.png`: demand-sensitive network partitions for each ToD scenario.",
        "- `results/houston/plots/link_demand_network_<scenario>.png`: scenario-specific link demand in weighted vph after aggregating hourly link demand over the ToD window.",
        "- `results/houston/plots/scn_weight_network_<scenario>.png`: scenario-specific SCN link weights, with wider links indicating larger weights.",
        "- `data/houston/sumo/houston_raw.net.xml`: SUMO network generated from the Houston OSM export with the 32 selected signal nodes forced as TLS.",
        "- `data/houston/sumo/houston_signal_timing_<scenario>.add.xml`: SUMO TLS add-files generated from the demand-proportional timing tables.",
        "- `data/houston/sumo/houston_turn_probabilities.turns.xml`: SUMO turn-probability file generated from the LT/RT/through baseline table.",
        "",
        "## Caution",
        "",
        "The signal locations are reconstructed from the paper figure and OSM geometry, not from an explicit signal-node GIS layer. The earlier fringe points on Main, Fannin, Prairie, Preston, and Franklin are intentionally excluded because they break the continuous 8x4 grid visible in the paper figure.",
        "",
        "The baseline directional demand values treat the hand-marked counts as daily or long-period corridor volumes. A SUMO calibration sweep selected a daily divisor of 8 for the PM peak: divisor 4-6 left substantial uncleared queues, divisor 7 still left residual waiting, and divisor 8 cleared almost all vehicles without teleports while keeping the network visibly loaded.",
        "",
        "The turning movement table is a first baseline for the one-way grid. Each signal has one horizontal and one vertical inbound approach. Horizontal approaches keep 90% through and assign 10% to the only legal left/right turn; vertical approaches keep 94% through and assign 6% to the only legal left/right turn. Wrong-way turns are set to zero.",
        "",
        "The signal timing files assign scenario-specific fixed-time cycles and red/green splits. Green time is proportional to row-versus-column demand at each intersection, bounded between 35% and 65% of effective green after 8 s total clearance. Link demand is no longer generated by independent per-link multipliers. `hourly_link_demand.csv` starts from Wahid's hourly factors and street-level boundary inflows, then propagates vehicles through the one-way grid using the LT/RT/through turning table. Only boundary signals can exchange flow with outside traffic; non-boundary signals satisfy conservation as checked in `hourly_node_flow_balance.csv`.",
        "",
        "The Houston partition solver follows the paper's SCN objective more closely. Each SCN edge is the distance-adjusted green-band benefit minus eta times the local-cycle mismatch drawback. Candidate CSV files keep both raw `weight` and solver `selection_score`; no artificial shape bonus is used. The basic 2x2 loop is treated as a building block, not the final required group shape: adjacent compatible loops are represented as larger merged network candidates from N2x2 through N8x4, including N4x4 and full-network N8x4 when the weights justify it. A single maximum set-packing solve lets network groups, arterial Pk groups, and K1 isolated signals compete.",
        "",
        "The SUMO helper `scripts/iterate_houston_demand_sumo.py --write-turns-only --force-net` regenerates the SUMO network, timing add-files, and turn-probability files. The forced TLS conversion is important because `netconvert --tls.guess` did not mark all 32 reconstructed paper intersections as traffic signals.",
    ]
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    (DOCS_DIR / "houston_extraction_note.md").write_text("\n".join(docs), encoding="utf-8")


if __name__ == "__main__":
    main()
