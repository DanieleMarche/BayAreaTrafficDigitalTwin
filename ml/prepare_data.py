#some notes on the model itself: 
#- the speed-only and speed + weather models will behave almost identically in the replay, because the replay is dry


import numpy as np
from pathlib import Path
import h5py
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
TRAFFIC_H5 = ROOT_DIR / "data" / "original_datasets" / "pems-bay.h5"
SENSORS_SUBSET = ROOT_DIR / "data" / "processing" / "pems-bay-sensors-subset.csv"
WEATHER_CSV = ROOT_DIR / "data" / "original_datasets" / "SJC.csv"
LOW_VISIBILITY_MILES = 3.0   # same threshold as the twin (rep_consumer.py)
DISTANCES_CSV = ROOT_DIR / "data" / "original_datasets" / "distances_bay_2017.csv"
LOCATIONS_CSV = ROOT_DIR / "data" / "graph_sensor_locations_bay.csv"
N_NEIGHBOURS = 2   # how many neighbouring sensors each sensor looks at
FREE_FLOW_CSV = ROOT_DIR / "data" / "processing" / "free_flow_speeds.csv"
HORIZONS = {"15min": 3, "30min": 6}   # how far ahead to predict, in 5-minute steps
N_LAGS = 6                            # how much history each row sees: 6 steps = 30 minutes
WEATHER_FEATURES = ["rain_mm", "is_raining", "visibility_miles", "low_visibility"]
DATA_TZ = "America/Los_Angeles"

#80/20 split train on the first 80% of timestamps, replay the last 20%
TRAIN_FRACTION = 0.8


def split_time(index: pd.DatetimeIndex) -> pd.Timestamp:
    """First timestamp of the replay period (everything before it is training data)."""
    return index[int(len(index) * TRAIN_FRACTION)].ceil("D")


def load_traffic() -> pd.DataFrame:
    """Speeds (mph), one column per selected sensor, one row per 5-minute timestamp."""
    sensors = pd.read_csv(SENSORS_SUBSET)["sensor_id"].tolist()
    # Same loading trick as stream/producer.py (pd.read_hdf fails on this old file)
    with h5py.File(TRAFFIC_H5, "r") as f:
        g = f["speed"]
        df = pd.DataFrame(
            g["block0_values"][:],
            index=pd.to_datetime(g["axis1"][:]),
            columns=g["block0_items"][:],
        )[sensors]
    df.index = df.index.tz_localize(DATA_TZ, ambiguous="infer", nonexistent="raise")
    # In PEMS-BAY a speed of 0 means 'no reading', not a standstill
    df = df.replace(0.0, float("nan"))
    return df

def load_weather(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Weather features for every traffic timestamp, using only observations made before it."""
    w = pd.read_csv(WEATHER_CSV, na_values=["M"])
    w["valid"] = pd.to_datetime(w["valid"]).dt.tz_localize("UTC").dt.tz_convert(DATA_TZ).dt.as_unit("ns")
    w = w.sort_values("valid")
    w["p01m"] = pd.to_numeric(w["p01m"], errors="coerce")
    w["vsby"] = pd.to_numeric(w["vsby"], errors="coerce")

    grid = pd.DataFrame({"ts": index})
    aligned = pd.merge_asof(
        grid, w[["valid", "p01m", "vsby"]],
        left_on="ts", right_on="valid", direction="backward",
    ).set_index("ts")

    aligned["p01m"] = aligned["p01m"].fillna(0.0)
    aligned["vsby"] = aligned["vsby"].ffill().fillna(10.0)

    features = pd.DataFrame(index=index)
    features["rain_mm"] = aligned["p01m"]
    features["is_raining"] = (aligned["p01m"] > 0).astype(int)
    features["visibility_miles"] = aligned["vsby"]
    features["low_visibility"] = (aligned["vsby"] < LOW_VISIBILITY_MILES).astype(int)
    return features

def load_neighbours(sensors: list, k: int = N_NEIGHBOURS) -> dict:
    """For every sensor, the k closest other sensors along the road (in metres)."""
    d = pd.read_csv(DISTANCES_CSV, header=None, names=["from", "to", "metres"])
    d = d[d["from"].isin(sensors) & d["to"].isin(sensors) & (d["from"] != d["to"])]

    both = pd.concat([
        d.rename(columns={"from": "sensor", "to": "neighbour"}),
        d.rename(columns={"to": "sensor", "from": "neighbour"}),
    ])
    both = both.sort_values("metres").drop_duplicates(["sensor", "neighbour"])
    nearest = both.groupby("sensor").head(k)
    neighbours = {s: nearest.loc[nearest["sensor"] == s, "neighbour"].tolist() for s in sensors}

    # Fallback: a sensor with no road neighbour uses the closest sensors in a straight line
    locs = pd.read_csv(LOCATIONS_CSV, header=None, names=["sensor_id", "lat", "lon"])
    locs = locs.set_index("sensor_id").loc[sensors]
    for s in sensors:
        if not neighbours[s]:
            dist = ((locs["lat"] - locs.loc[s, "lat"]) ** 2
                    + (locs["lon"] - locs.loc[s, "lon"]) ** 2).drop(s)
            neighbours[s] = dist.nsmallest(k).index.tolist()
    return neighbours

def free_flow_speeds(traffic: pd.DataFrame, t_split: pd.Timestamp) -> pd.Series:
    """Each sensor's 'normal' uncongested speed: 85th percentile, training period only."""
    return traffic[traffic.index < t_split].quantile(0.85)


def build_features(traffic, weather, neighbours, free_flow, with_targets=True) -> pd.DataFrame:
    """One row per (timestamp, sensor). Used for training AND by the live twin."""
    idx = traffic.index
    hour = idx.hour + idx.minute / 60
    time_feats = pd.DataFrame({
        "hour_sin": np.sin(2 * np.pi * hour / 24),
        "hour_cos": np.cos(2 * np.pi * hour / 24),
        "day_of_week": idx.dayofweek,
        "is_weekend": (idx.dayofweek >= 5).astype(int),
    }, index=idx)

    parts = []
    for s in traffic.columns:
        v = traffic[s]
        nb = traffic[neighbours[s]].mean(axis=1)

        f = pd.DataFrame(index=idx)
        f["sensor_id"] = s
        f["free_flow"] = free_flow[s]
        for lag in range(N_LAGS + 1):
            f[f"speed_lag{lag}"] = v.shift(lag)
        f["speed_change"] = v - v.shift(1)
        f["rel_speed"] = v / free_flow[s]
        f["nb_speed"] = nb
        f["nb_speed_lag1"] = nb.shift(1)
        f["nb_change"] = nb - nb.shift(1)
        f["nb_minus_own"] = nb - v
        if with_targets:
            for name, steps in HORIZONS.items():
                f[f"target_{name}"] = v.shift(-steps)

        parts.append(pd.concat([f, time_feats, weather[WEATHER_FEATURES]], axis=1))

    return pd.concat(parts).astype("float32")

if __name__ == "__main__":
    traffic = load_traffic()
    print("Shape (timestamps, sensors):", traffic.shape)
    print("From", traffic.index[0], "to", traffic.index[-1])
    print("Missing readings per month:")
    print(traffic.isna().sum(axis=1).groupby(traffic.index.month).sum())
    print("Speed summary over all sensors:")
    print(traffic.stack().describe().round(1))
    t_split = split_time(traffic.index)
    print("Replay (last 20%) starts at:", t_split)
    print("Rows per split: train", (traffic.index < t_split).sum(),
        "| replay", (traffic.index >= t_split).sum())
    
    weather = load_weather(traffic.index)
    in_train = weather.index < t_split
    print("\nWeather features:", list(weather.columns))
    print("Share of time raining   -> train: %.1f%% | replay: %.1f%%"
          % (100 * weather.loc[in_train, "is_raining"].mean(),
             100 * weather.loc[~in_train, "is_raining"].mean()))
    print("Share of low visibility -> train: %.1f%% | replay: %.1f%%"
          % (100 * weather.loc[in_train, "low_visibility"].mean(),
             100 * weather.loc[~in_train, "low_visibility"].mean()))

    neighbours = load_neighbours(list(traffic.columns))
    print("\nNeighbours found for", sum(1 for v in neighbours.values() if v), "of", len(neighbours), "sensors")
    for s in list(neighbours)[:5]:
        print(f"  {s} -> {neighbours[s]}")
    print("  400001 (straight-line fallback) ->", neighbours[400001])

    free_flow = free_flow_speeds(traffic, t_split)
    free_flow.rename("free_flow_mph").to_csv(FREE_FLOW_CSV, index_label="sensor_id")
    print("\nFree-flow speeds saved to", FREE_FLOW_CSV.name, "| range:",
        round(free_flow.min(), 1), "-", round(free_flow.max(), 1), "mph")

    table = build_features(traffic, weather, neighbours, free_flow)
    print("Training table shape (rows, columns):", table.shape)
    print("Columns:", list(table.columns))
    print("Memory used: %.0f MB" % (table.memory_usage().sum() / 1e6))
    print("Example row (sensor 400069, 2017-03-01 08:00):")
    print(table[(table.index == pd.Timestamp("2017-03-01 08:00", tz=DATA_TZ))
                & (table["sensor_id"] == 400069)].T)