"""
build_corridor.py — Builds a subset of PEMS-BAY sensors along one freeway.

It works out which sensors are CONSECUTIVE only from the graphs of the DCRNN repository
(+ the speed profiles, to separate the two carriageways).

It can be run from any folder (the paths start from the position of this script):
    python data/processing/build_corridor.py

Input (paths relative to the root of the repo):
    data/graph_sensor_locations_bay.csv                 id, lat, lon (from the DCRNN repo)
    data/original_datasets/distances_bay_2017.csv       from, to, road distance [m] (DIRECTED, from the DCRNN repo)
    data/original_datasets/pems-bay.h5                  speed every 5 minutes
Output:
    data/processing/pems_bay_subset_us101_45_v2.csv
    data/processing/pems_bay_subset_us101_45_v2.png
    data/processing/pems_bay_consecutive_edges.csv     (all the "consecutive" edges of the graph, for checking)
"""
import collections
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT_DIR = Path(__file__).resolve().parents[2]          # data/processing/ -> root of the repo
DATA_DIR = ROOT_DIR / "data"
OUT_DIR = DATA_DIR / "processing"

LOCATIONS_CSV = DATA_DIR / "graph_sensor_locations_bay.csv"
DISTANCES_CSV = DATA_DIR / "original_datasets" / "distances_bay_2017.csv"
H5 = DATA_DIR / "original_datasets" / "pems-bay.h5"

OUT_CSV = OUT_DIR / "pems_bay_subset_us101_45_v2.csv"
OUT_PNG = OUT_DIR / "pems_bay_subset_us101_45_v2.png"
EDGES_CSV = OUT_DIR / "pems_bay_consecutive_edges.csv"

R_MAX = 1.05      # step 1: road distance at most 5% longer than the straight line -> same road
TOL_M = 30        # step 2: tolerance (m) to say that k is "in between" i and j
CORR_MIN = 0.5    # step 3: minimum correlation of the daily profiles -> same carriageway
N_TARGET = 45
SEEDS = {"NB": 402368, "SB": 402369}   # two sensors 23 m apart, one per carriageway

# ---------------------------------------------------------------- data
for p in (LOCATIONS_CSV, DISTANCES_CSV, H5):
    if not p.exists():
        raise FileNotFoundError(f"Missing input file: {p.relative_to(ROOT_DIR)}")

loc = pd.read_csv(LOCATIONS_CSV, header=None,
                  names=["id", "lat", "lon"]).set_index("id")
dist = pd.read_csv(DISTANCES_CSV, header=None, names=["f", "t", "c"])
dist = dist[dist.f != dist.t]          # remove the self-loops (distance 0)

with h5py.File(H5, "r") as f:
    g = f["speed"]
    speed = pd.DataFrame(g["block0_values"][:], index=pd.to_datetime(g["axis1"][:]),
                         columns=g["block0_items"][:].astype(int))
speed = speed.replace(0, np.nan)        # 0 = missing reading in PEMS-BAY


def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371000 * np.arcsin(np.sqrt(a))


def bearing(a, b):
    la1, lo1, la2, lo2 = map(np.radians, (loc.lat[a], loc.lon[a], loc.lat[b], loc.lon[b]))
    x = np.sin(lo2 - lo1) * np.cos(la2)
    y = np.cos(la1) * np.sin(la2) - np.sin(la1) * np.cos(la2) * np.cos(lo2 - lo1)
    return np.degrees(np.arctan2(x, y)) % 360


# ------------------------------------------- step 1: "same road" edges
# distances_bay_2017.csv has the DRIVING distance from i to j. If it is almost equal to the
# straight line (ratio ~1), j is reached from i by driving straight on: same road, j downstream of i.
# If the ratio is high, going from i to j needs a detour (exit, U-turn, another freeway):
# they do not follow each other on the same carriageway.
dist["h"] = haversine(loc.lat[dist.f].values, loc.lon[dist.f].values,
                      loc.lat[dist.t].values, loc.lon[dist.t].values)
dist["ratio"] = dist.c / dist.h
same_road = dist[dist.ratio <= R_MAX]
C = {(f, t): c for f, t, c in zip(same_road.f, same_road.t, same_road.c)}

# ------------------------------------------- step 2: keep only the CONSECUTIVE ones
# i->j is consecutive if there is no k such that d(i,k) + d(k,j) ~= d(i,j):
# if there is one, k is in between and i->j "skips" a sensor (transitive reduction).
out = collections.defaultdict(dict)
for (f, t), c in C.items():
    out[f][t] = c
consecutive = [(i, j, c) for (i, j), c in C.items()
               if not any(k != j and j in out[k] and cik + out[k][j] <= c + TOL_M
                          for k, cik in out[i].items())]

# ------------------------------------------- step 3: separate the carriageways
# Some pairs have the same distance both ways (e.g. 401816-401817, 13 m apart): the graph is
# not enough to tell whether they are on the same carriageway. The average speed profile of the
# weekdays is used (288 values, one every 5 min): two consecutive sensors on the same carriageway
# slow down at the same times (corr ~0.9+), two sensors on opposite carriageways have their
# rush hour at different times (low corr).
wd = speed[speed.index.day_of_week < 5]
profile = wd.groupby(wd.index.hour * 12 + wd.index.minute // 5).mean()
P = profile.corr()

edges = pd.DataFrame(consecutive, columns=["from", "to", "road_m"])
edges["profile_corr"] = [P.loc[a, b] for a, b in zip(edges["from"], edges["to"])]
pairs = set(zip(edges["from"], edges["to"]))
edges["both_ways"] = [(b, a) in pairs for a, b in zip(edges["from"], edges["to"])]
edges["kept"] = edges.profile_corr >= CORR_MIN
edges.to_csv(EDGES_CSV, index=False)

G = nx.DiGraph()
for a, b, c in edges.loc[edges.kept, ["from", "to", "road_m"]].values:
    G.add_edge(int(a), int(b), w=c)


# ------------------------------------------- step 4: follow the freeway
# Start from one sensor and follow the edges forwards (downstream) and backwards (upstream).
# At the interchanges (several successors) take the one with the smallest change of direction:
# staying on the same freeway means going "straight", taking another one means turning.
def trace(seed):
    chain, seen = [seed], {seed}
    for step in ("fwd", "bwd"):
        cur, prev = seed, None
        while True:
            nbrs = G.successors(cur) if step == "fwd" else G.predecessors(cur)
            cand = [n for n in nbrs if n not in seen]
            if not cand:
                break
            if prev is not None:
                h0 = bearing(prev, cur) if step == "fwd" else bearing(cur, prev)
                key = lambda n: abs(((bearing(cur, n) if step == "fwd" else bearing(n, cur)) - h0 + 180) % 360 - 180)
                cand.sort(key=key)
            nxt = cand[0]
            if step == "fwd":
                chain.append(nxt)
            else:
                chain.insert(0, nxt)
            seen.add(nxt)
            prev, cur = cur, nxt
    return chain   # in the direction of travel


chains = {d: trace(s) for d, s in SEEDS.items()}

# ------------------------------------------- step 5: cut to 45 sensors
# Remove one sensor at a time from the west end (Mountain View), so that the two carriageways
# cover the same stretch and the corridor stays close to the SJC station.
while sum(len(c) for c in chains.values()) > N_TARGET:
    d, end = max(((d, e) for d, c in chains.items() for e in (0, -1)),
                 key=lambda x: -loc.lon[chains[x[0]][x[1]]])
    chains[d].pop(end)

# ------------------------------------------- output
rows = []
for d, ch in chains.items():
    pos = 0.0
    for k, s in enumerate(ch):
        nxt = ch[k + 1] if k + 1 < len(ch) else None
        gap = G[s][nxt]["w"] if nxt else np.nan
        v = speed[s]
        rows.append(dict(sensor_id=s, freeway="US-101", direction=d,
                         latitude=loc.lat[s], longitude=loc.lon[s],
                         order_in_direction=k + 1, position_km=round(pos / 1000, 3),
                         next_sensor=nxt, dist_to_next_m=gap,
                         missing_pct=round(v.isna().mean() * 100, 2),
                         mean_speed_mph=round(v.mean(), 1),
                         frac_below_40mph=round((v < 40).mean(), 4),
                         # same name used by sensor_simulator.sensors.TrafficSensor
                         kafka_topic=f"traffic.{s}.speed"))
        if nxt:
            pos += gap
res = pd.DataFrame(rows)
res.to_csv(OUT_CSV, index=False)
print(res.groupby("direction").agg(n=("sensor_id", "size"), km=("position_km", "max"),
                                   max_gap_m=("dist_to_next_m", "max")))

# map
fig, ax = plt.subplots(figsize=(10, 7))
ax.scatter(loc.lon, loc.lat, s=6, c="lightgrey", label="all 325 sensors")
for a, b in G.edges():
    ax.plot([loc.lon[a], loc.lon[b]], [loc.lat[a], loc.lat[b]], c="lightgrey", lw=0.6, zorder=0)
for d, col in (("NB", "tab:blue"), ("SB", "tab:red")):
    ch = chains[d]
    off = 0.0006 if d == "NB" else -0.0006     # small offset to see both carriageways
    ax.plot(loc.lon[ch], loc.lat[ch] + off, "-o", c=col, ms=3, lw=1.5, label=f"US-101 {d} ({len(ch)})")
    ax.annotate("", xy=(loc.lon[ch[-1]], loc.lat[ch[-1]] + off),
                xytext=(loc.lon[ch[-2]], loc.lat[ch[-2]] + off),
                arrowprops=dict(arrowstyle="->", color=col, lw=2))
ax.scatter([-121.929], [37.362], marker="*", s=200, c="gold", edgecolor="k", label="SJC (weather)")
ax.set_xlim(res.longitude.min() - 0.03, res.longitude.max() + 0.03)
ax.set_ylim(res.latitude.min() - 0.03, res.latitude.max() + 0.03)
ax.set_aspect(1 / np.cos(np.radians(37.37)))
ax.legend(loc="upper right"); ax.set_title("PEMS-BAY: US-101 corridor, 45 sensors (sequence from the DCRNN graph)")
fig.tight_layout(); fig.savefig(OUT_PNG, dpi=150)
print(f"Written: {OUT_CSV.relative_to(ROOT_DIR)}, {OUT_PNG.relative_to(ROOT_DIR)}, "
      f"{EDGES_CSV.relative_to(ROOT_DIR)}")
