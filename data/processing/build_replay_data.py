"""
build_replay_data.py — Extracts from PEMS-BAY the speeds of the 45 sensors of the twin.

pems-bay.h5 (325 sensors, 136 MB) is too big for the repository; the replay needs only these sensors.
The values are copied as they are: same 5-minute timestamps (Bay Area local time), 0 = no reading.

    python data/processing/build_replay_data.py      # rewrites pems_bay_us101_45.csv.gz (3 MB)
"""
from pathlib import Path

import h5py
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent
TRAFFIC_H5 = DATA_DIR / "original_datasets" / "pems-bay.h5"
SENSORS_SUBSET = DATA_DIR / "processing" / "pems_bay_subset_us101_45_v2.csv"
TRAFFIC_CSV = DATA_DIR / "processing" / "pems_bay_us101_45.csv.gz"

sensors = pd.read_csv(SENSORS_SUBSET)["sensor_id"].tolist()

# pems-bay.h5 was written by pandas 0.15 and pd.read_hdf fails on it with pandas >= 3,
# so the frame is rebuilt directly from the HDF5 arrays
with h5py.File(TRAFFIC_H5, "r") as f:
    g = f["speed"]
    df = pd.DataFrame(
        g["block0_values"][:],
        index=pd.to_datetime(g["axis1"][:]),
        columns=g["block0_items"][:],
    )[sensors]

# mtime: the same data always gives the same file
df.to_csv(TRAFFIC_CSV, index_label="timestamp", compression={"method": "gzip", "mtime": 1})
print(f"{TRAFFIC_CSV.name}: {df.shape[0]} timestamps x {df.shape[1]} sensors, "
      f"{TRAFFIC_CSV.stat().st_size / 1e6:.1f} MB")
