"""
osm_mapping.py — Places the corridor sensors on the OpenStreetMap road network.

Standalone tool (formerly the first part of rep_consumer.py): it downloads the
drivable road network around the US-101 corridor, maps every sensor to its
closest intersection and road segment, and prints the result for inspection.
The representation model itself (twin/twin_model.py) uses the corridor graph,
not this OSM graph.

    python stream/osm_mapping.py
"""
from pathlib import Path

import networkx as nx
import osmnx as ox
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
# US-101 corridor (45 consecutive sensors, NB + SB), built by data/processing/build_corridor.py
CORRIDOR_CSV = ROOT_DIR / "data" / "processing" / "pems_bay_subset_us101_45_v2.csv"
# Local cache of the OSM road network around the corridor, so it is downloaded only once
ROAD_GRAPH_CACHE = ROOT_DIR / "data" / "processing" / "us101_corridor_road_network.graphml"
# Set to True to print the road distance between every pair of sensors (slow)
PRINT_SENSOR_DISTANCES = False

# 1. Corridor sensors
sensors = (
    pd.read_csv(CORRIDOR_CSV)
      .rename(columns={"latitude": "lat", "longitude": "lon"})
      .reset_index(drop=True)
)
sensor_ids = sensors["sensor_id"].tolist()

# Bounding box around the corridor, with ~1 km of padding
padding = 0.01
bbox = (sensors["lon"].min() - padding, sensors["lat"].min() - padding,
        sensors["lon"].max() + padding, sensors["lat"].max() + padding)  # (left, bottom, right, top)

# 2. Road network (OpenStreetMap)
if ROAD_GRAPH_CACHE.exists():
    print(f"Loading cached road network from {ROAD_GRAPH_CACHE.name}...")
    road_graph = ox.load_graphml(ROAD_GRAPH_CACHE)
else:
    print("Downloading road network...")
    road_graph = ox.graph_from_bbox(bbox, network_type="drive", retain_all=True)
    ox.save_graphml(road_graph, ROAD_GRAPH_CACHE)
    print("Road network downloaded and cached.")

print(f"Road intersections: {len(road_graph.nodes)}")
print(f"Road segments: {len(road_graph.edges)}")

# 3. Map each sensor to its closest intersection and road segment
lons, lats = sensors["lon"].tolist(), sensors["lat"].tolist()
nearest_nodes = ox.distance.nearest_nodes(road_graph, X=lons, Y=lats)
nearest_edges = ox.distance.nearest_edges(road_graph, X=lons, Y=lats)
sensor_to_road_node = dict(zip(sensor_ids, nearest_nodes))
sensor_to_road_edge = {s: tuple(e) for s, e in zip(sensor_ids, nearest_edges)}

print("\nSensor to road node mapping:")
for sensor_id, road_node in sensor_to_road_node.items():
    print(f"{sensor_id} -> {road_node}")
print("Unique road nodes:", len(set(sensor_to_road_node.values())))

if PRINT_SENSOR_DISTANCES:
    print("\nDistances between sensor road nodes:")
    for sensor_id, road_node in sensor_to_road_node.items():
        for other_sensor_id, other_road_node in sensor_to_road_node.items():
            if sensor_id < other_sensor_id:
                try:
                    distance = nx.shortest_path_length(
                        road_graph, source=road_node, target=other_road_node, weight="length"
                    )
                    print(f"{sensor_id} -> {other_sensor_id}: {distance:.2f} metres")
                except nx.NetworkXNoPath:
                    print(f"{sensor_id} -> {other_sensor_id}: no road path")

print("\nMapped road segment information:")
direction = dict(zip(sensors["sensor_id"], sensors["direction"]))
for sensor_id, (u, v, key) in sensor_to_road_edge.items():
    edge_data = road_graph.edges[u, v, key]
    print(
        f"Sensor {sensor_id} ({direction[sensor_id]}) -> edge {(u, v, key)}: "
        f"length={float(edge_data['length']):.2f} metres, "
        f"name={edge_data.get('name', 'Unknown')}, "
        f"highway={edge_data.get('highway', 'Unknown')}"
    )
print(f"\nRoad segments with a sensor: {len(set(sensor_to_road_edge.values()))}")
