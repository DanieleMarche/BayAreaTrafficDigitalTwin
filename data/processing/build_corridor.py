"""
Costruisce un sottoinsieme di sensori PEMS-BAY lungo un asse autostradale,
deducendo quali sensori sono CONSECUTIVI solo dai grafi del repo DCRNN
(+ i profili di velocita' per separare le due carreggiate).

Si puo' eseguire da qualsiasi cartella (i percorsi partono dalla posizione dello script):
    python data/processing/build_corridor.py

Input (percorsi relativi alla radice del repo):
    data/graph_sensor_locations_bay.csv                 id, lat, lon (dal repo DCRNN)
    data/original_datasets/distances_bay_2017.csv       from, to, distanza stradale [m] (ORIENTATA, dal repo DCRNN)
    data/original_datasets/pems-bay.h5                  velocita' ogni 5 minuti
Output:
    data/processing/pems_bay_subset_us101_45_v2.csv
    data/processing/pems_bay_subset_us101_45_v2.png
    data/processing/pems_bay_consecutive_edges.csv     (tutti gli archi "consecutivi" del grafo, per controllo)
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

ROOT_DIR = Path(__file__).resolve().parents[2]          # data/processing/ -> radice del repo
DATA_DIR = ROOT_DIR / "data"
OUT_DIR = DATA_DIR / "processing"

LOCATIONS_CSV = DATA_DIR / "graph_sensor_locations_bay.csv"
DISTANCES_CSV = DATA_DIR / "original_datasets" / "distances_bay_2017.csv"
H5 = DATA_DIR / "original_datasets" / "pems-bay.h5"

OUT_CSV = OUT_DIR / "pems_bay_subset_us101_45_v2.csv"
OUT_PNG = OUT_DIR / "pems_bay_subset_us101_45_v2.png"
EDGES_CSV = OUT_DIR / "pems_bay_consecutive_edges.csv"

R_MAX = 1.05      # passo 1: distanza stradale <= 5% in piu' della linea d'aria -> stessa strada
TOL_M = 30        # passo 2: tolleranza (m) per dire che k sta "in mezzo" tra i e j
CORR_MIN = 0.5    # passo 3: correlazione minima dei profili giornalieri -> stessa carreggiata
N_TARGET = 45
SEEDS = {"NB": 402368, "SB": 402369}   # due sensori a 23 m l'uno dall'altro, uno per carreggiata

# ---------------------------------------------------------------- dati
for p in (LOCATIONS_CSV, DISTANCES_CSV, H5):
    if not p.exists():
        raise FileNotFoundError(f"File di input mancante: {p.relative_to(ROOT_DIR)}")

loc = pd.read_csv(LOCATIONS_CSV, header=None,
                  names=["id", "lat", "lon"]).set_index("id")
dist = pd.read_csv(DISTANCES_CSV, header=None, names=["f", "t", "c"])
dist = dist[dist.f != dist.t]          # tolgo i self-loop (distanza 0)

with h5py.File(H5, "r") as f:
    g = f["speed"]
    speed = pd.DataFrame(g["block0_values"][:], index=pd.to_datetime(g["axis1"][:]),
                         columns=g["block0_items"][:].astype(int))
speed = speed.replace(0, np.nan)        # 0 = dato mancante in PEMS-BAY


def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371000 * np.arcsin(np.sqrt(a))


def bearing(a, b):
    la1, lo1, la2, lo2 = map(np.radians, (loc.lat[a], loc.lon[a], loc.lat[b], loc.lon[b]))
    x = np.sin(lo2 - lo1) * np.cos(la2)
    y = np.cos(la1) * np.sin(la2) - np.sin(la1) * np.cos(la2) * np.cos(lo2 - lo1)
    return np.degrees(np.arctan2(x, y)) % 360


# ------------------------------------------- passo 1: archi "stessa strada"
# distances_bay_2017.csv e' la distanza di GUIDA da i a j. Se e' quasi uguale alla
# linea d'aria (rapporto ~1), da i si arriva a j andando dritti: stessa strada, j a valle di i.
# Se il rapporto e' alto, per andare da i a j serve una deviazione (uscita, inversione,
# cambio di autostrada): non sono sulla stessa carreggiata in sequenza.
dist["h"] = haversine(loc.lat[dist.f].values, loc.lon[dist.f].values,
                      loc.lat[dist.t].values, loc.lon[dist.t].values)
dist["ratio"] = dist.c / dist.h
same_road = dist[dist.ratio <= R_MAX]
C = {(f, t): c for f, t, c in zip(same_road.f, same_road.t, same_road.c)}

# ------------------------------------------- passo 2: tenere solo i CONSECUTIVI
# i->j e' consecutivo se non esiste un k tale che d(i,k) + d(k,j) ~= d(i,j):
# se esiste, k sta in mezzo e i->j "salta" un sensore (riduzione transitiva).
out = collections.defaultdict(dict)
for (f, t), c in C.items():
    out[f][t] = c
consecutive = [(i, j, c) for (i, j), c in C.items()
               if not any(k != j and j in out[k] and cik + out[k][j] <= c + TOL_M
                          for k, cik in out[i].items())]

# ------------------------------------------- passo 3: separare le carreggiate
# Alcune coppie hanno distanza uguale nei due versi (es. 401816-401817, a 13 m):
# il grafo non basta a dire se sono sulla stessa carreggiata. Uso il profilo medio
# della velocita' nei giorni feriali (288 valori, uno ogni 5 min): due sensori
# consecutivi sulla stessa carreggiata rallentano alle stesse ore (corr ~0.9+),
# due sensori su carreggiate opposte hanno l'ora di punta in momenti diversi (corr bassa).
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


# ------------------------------------------- passo 4: seguire l'autostrada
# Parto da un sensore e seguo gli archi in avanti (a valle) e all'indietro (a monte).
# Agli svincoli (piu' successori) scelgo quello con il minimo cambio di direzione:
# chi resta sulla stessa autostrada va "dritto", chi prende un'altra autostrada gira.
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
    return chain   # in ordine di percorrenza


chains = {d: trace(s) for d, s in SEEDS.items()}

# ------------------------------------------- passo 5: tagliare a 45 sensori
# Tolgo un sensore alla volta dall'estremo ovest (Mountain View), cosi' le due
# carreggiate coprono lo stesso tratto e il corridoio resta vicino alla stazione SJC.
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
                         # stesso nome usato da sensor_simulator.sensors.TrafficSensor
                         kafka_topic=f"traffic.{s}.speed"))
        if nxt:
            pos += gap
res = pd.DataFrame(rows)
res.to_csv(OUT_CSV, index=False)
print(res.groupby("direction").agg(n=("sensor_id", "size"), km=("position_km", "max"),
                                   max_gap_m=("dist_to_next_m", "max")))

# mappa
fig, ax = plt.subplots(figsize=(10, 7))
ax.scatter(loc.lon, loc.lat, s=6, c="lightgrey", label="tutti i 325 sensori")
for a, b in G.edges():
    ax.plot([loc.lon[a], loc.lon[b]], [loc.lat[a], loc.lat[b]], c="lightgrey", lw=0.6, zorder=0)
for d, col in (("NB", "tab:blue"), ("SB", "tab:red")):
    ch = chains[d]
    off = 0.0006 if d == "NB" else -0.0006     # piccolo offset per vedere le due carreggiate
    ax.plot(loc.lon[ch], loc.lat[ch] + off, "-o", c=col, ms=3, lw=1.5, label=f"US-101 {d} ({len(ch)})")
    ax.annotate("", xy=(loc.lon[ch[-1]], loc.lat[ch[-1]] + off),
                xytext=(loc.lon[ch[-2]], loc.lat[ch[-2]] + off),
                arrowprops=dict(arrowstyle="->", color=col, lw=2))
ax.scatter([-121.929], [37.362], marker="*", s=200, c="gold", edgecolor="k", label="SJC (meteo)")
ax.set_xlim(res.longitude.min() - 0.03, res.longitude.max() + 0.03)
ax.set_ylim(res.latitude.min() - 0.03, res.latitude.max() + 0.03)
ax.set_aspect(1 / np.cos(np.radians(37.37)))
ax.legend(loc="upper right"); ax.set_title("PEMS-BAY: corridoio US-101, 45 sensori (sequenza dal grafo DCRNN)")
fig.tight_layout(); fig.savefig(OUT_PNG, dpi=150)
print(f"Scritti: {OUT_CSV.relative_to(ROOT_DIR)}, {OUT_PNG.relative_to(ROOT_DIR)}, "
      f"{EDGES_CSV.relative_to(ROOT_DIR)}")
