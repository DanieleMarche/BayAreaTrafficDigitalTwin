import json
import time
from pathlib import Path

import networkx as nx
import osmnx as ox
import pandas as pd
from confluent_kafka import Consumer, KafkaError, TopicPartition, OFFSET_END

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ml"))
sys.path.insert(0, str(Path(__file__).resolve().parent))   # stream/ (states.py, influx_writer.py)
from predictor import SpeedForecaster  # noqa: E402
from states import TwinStates, load_free_flow  # noqa: E402  (stream/states.py)
from influx_writer import InfluxWriter  # noqa: E402  (stream/influx_writer.py)

# 1. Configuration
BOOTSTRAP_SERVERS = 'localhost:9092'
ROOT_DIR = Path(__file__).resolve().parent.parent
SENSORS_SUBSET = ROOT_DIR / "data" / "processing" / "pems_bay_subset_us101_45_v2.csv"
# PEMS-BAY sensor coordinates (no header: sensor_id, lat, lon)
SENSOR_LOCATIONS_FILE = ROOT_DIR / "data" / "graph_sensor_locations_bay.csv"
# Local cache of the OSM road network, so it is downloaded only once
ROAD_GRAPH_CACHE = ROOT_DIR / "data" / "processing" / "bay_road_network.graphml"
# Set to True to print the road distance between every pair of sensors (slow)
PRINT_SENSOR_DISTANCES = False

# Same sensor subset replayed by stream/producer.py
SELECTED_SENSORS = pd.read_csv(SENSORS_SUBSET)['sensor_id'].tolist()
# Topics written by sensor_simulator.sensors.TrafficSensor: traffic.<sensor_id>.speed
SENSOR_TOPICS = [f"traffic.{s}.speed" for s in SELECTED_SENSORS]

# Weather topics written by sensor_simulator.sensors.WeatherSensor: weather.<station>.<variable>
# (the producer replaces '_' with '-' in variable names)
WEATHER_STATION = "SJC"
WEATHER_VARIABLES = ["tmpc", "dwpc", "relh", "drct", "sped", "p01m", "vsby", "gust", "peak_wind_gust"]
WEATHER_TOPICS = [f"weather.{WEATHER_STATION}.{v.replace('_', '-')}" for v in WEATHER_VARIABLES]

# 2. Sensor locations
sensor_locations = pd.read_csv(
    SENSOR_LOCATIONS_FILE,
    header=None,
    names=["sensor_id", "lat", "lon"]
)

# Only use the selected sensors
selected_locations = sensor_locations[
    sensor_locations["sensor_id"].isin(SELECTED_SENSORS)
].reset_index(drop=True)

missing = set(SELECTED_SENSORS) - set(selected_locations["sensor_id"])
if missing:
    print(f"Warning: no location found for sensors {sorted(missing)}; their messages will be ignored.")

# Bounding box around the selected sensors only
north = selected_locations['lat'].max()
south = selected_locations['lat'].min()
east = selected_locations['lon'].max()
west = selected_locations['lon'].min()

print("Sensor boundaries:")
print(f"north: {north}, south: {south}, east: {east}, west: {west}")

# Add approximately 1 km of padding around the sensor boundaries
padding = 0.01
bbox = (west - padding, south - padding, east + padding, north + padding)  # (left, bottom, right, top)

# 3. Road network (OpenStreetMap)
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

# 4. Map each sensor to its closest intersection and road segment
lons = selected_locations["lon"].tolist()
lats = selected_locations["lat"].tolist()
nearest_nodes = ox.distance.nearest_nodes(road_graph, X=lons, Y=lats)
nearest_edges = ox.distance.nearest_edges(road_graph, X=lons, Y=lats)

sensor_ids = selected_locations["sensor_id"].tolist()
sensor_to_road_node = dict(zip(sensor_ids, nearest_nodes))
sensor_to_road_edge = {s: tuple(e) for s, e in zip(sensor_ids, nearest_edges)}

# 5. Build sensor connectivity graph
sensor_graph = nx.Graph()
sensor_graph.add_nodes_from(sensor_to_road_edge.keys())

for i, sensor_a in enumerate(sensor_ids):
    u1, v1, key1 = sensor_to_road_edge[sensor_a]

    for sensor_b in sensor_ids[i + 1:]:
        u2, v2, key2 = sensor_to_road_edge[sensor_b]

        # Connect sensors if their road segments share an endpoint
        if {u1, v1} & {u2, v2}:
            sensor_graph.add_edge(sensor_a, sensor_b)

clusters = sorted(nx.connected_components(sensor_graph), key=len, reverse=True)

print("\n--- SENSOR CONNECTIVITY ---")
print(f"Total sensors: {len(sensor_ids)}")
print(f"Connected clusters: {len(clusters)}")

for i, cluster in enumerate(clusters, 1):
    print(f"Cluster {i}: {len(cluster)} sensors")
    print(sorted(cluster))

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

# Example: shortest road path between the first two mapped sensors
if len(sensor_ids) >= 2:
    a, b = sensor_ids[0], sensor_ids[1]
    print(f"\nShortest road path between {a} and {b}:")
    try:
        path = nx.shortest_path(
            road_graph, source=sensor_to_road_node[a], target=sensor_to_road_node[b], weight="length"
        )
        print(f"Road nodes in path: {len(path)}")
        print(f"Path: {path}")
    except nx.NetworkXNoPath:
        print("No road path found.")

print("\nMapped road segment information:")
for sensor_id, (u, v, key) in sensor_to_road_edge.items():
    edge_data = road_graph.edges[u, v, key]
    print(
        f"Sensor {sensor_id} -> edge {(u, v, key)}: "
        f"length={float(edge_data['length']):.2f} metres, "
        f"name={edge_data.get('name', 'Unknown')}, "
        f"highway={edge_data.get('highway', 'Unknown')}"
    )

# 5. Twin state model (stream/states.py): one traffic state machine per sensor
#    + the weather station (rain and visibility machines, derived condition)
twin = TwinStates(SELECTED_SENSORS, load_free_flow())
print(f"\nTwin state model initialised: {len(twin.traffic)} traffic sensors + weather station {WEATHER_STATION}")

# Output to InfluxDB, read by the Streamlit dashboard (the twin keeps running if InfluxDB is down)
writer = InfluxWriter()

# 6. Setup Kafka Consumer
consumer_config = {
    'bootstrap.servers': BOOTSTRAP_SERVERS,
    'group.id': 'traffic-representation-group-v2',
    'auto.offset.reset': 'earliest'
}
consumer = Consumer(consumer_config)
# Automatic partition assignment wasn't working, so partition 0 of each topic is assigned manually.
# Start from the END of every topic: Kafka keeps all the old replays forever
# (KAFKA_LOG_RETENTION_MS=-1), so only a replay started AFTER this consumer is followed.
partitions = [TopicPartition(topic, 0, OFFSET_END) for topic in SENSOR_TOPICS + WEATHER_TOPICS]
consumer.assign(partitions)

active_run = None   # run_id of the replay being followed; messages of other runs are ignored

# 7. ML enrichment: speed forecasts, turned into forecast states by the twin
forecaster = SpeedForecaster()
speed_history = {}        # timestamp -> {sensor_id: speed}, the last hour of readings
last_forecast_ts = None   # latest 5-minute step that already has forecasts
N_SENSORS = len(SELECTED_SENSORS)


def run_forecast(step_ts):
    """Forecast all sensors from the readings up to step_ts. Returns False if not enough history yet."""
    window = pd.DataFrame.from_dict(speed_history, orient="index").sort_index()
    window.index = pd.DatetimeIndex(window.index)
    window = window[window.index <= step_ts].tail(forecaster.history_needed)
    window = window.reindex(columns=forecaster.sensors)
    if len(window) < forecaster.history_needed:
        return False

    # Weather input of the speed+weather model, from the twin's weather machines
    rain = twin.weather.rain.mm
    visibility = twin.weather.visibility.miles if twin.weather.visibility.miles is not None else 10.0
    forecasts = forecaster.predict(window, rain_mm=rain, visibility_miles=visibility)

    for s, f in forecasts.items():
        if s in twin.traffic:
            # the speed-only model is used for the states (same accuracy, see ml/models/results.csv)
            speeds = {"15min": f["speed_15min"], "30min": f["speed_30min"]}
            twin.traffic[s].set_forecast(speeds)
            writer.forecast(s, step_ts, speeds, twin.traffic[s].forecast)

    example = next(iter(forecasts))
    print(f"FORECAST [{step_ts}] {len(forecasts)} sensors | e.g. {example}: "
        f"now {window[example].iloc[-1]:.1f} -> +15 {forecasts[example]['speed_15min']} "
        f"/ +30 {forecasts[example]['speed_30min']} mph | {twin.traffic[example].forecast}")
    return True


print("\nListening for live streaming traffic updates from Kafka (start stream/producer.py now)...")

WAIT_LOG_EVERY_S = 10.0
last_log = time.monotonic()
last_flush_ts = None   # timestamp of the last InfluxDB write
try:
    while True:
        msg = consumer.poll(1.0)  # Wait up to 1 second for a message

        if msg is None:
            if time.monotonic() - last_log > WAIT_LOG_EVERY_S:
                print("Waiting for messages...")
                last_log = time.monotonic()
            continue
        if msg.error():
            if msg.error().code() == KafkaError._PARTITION_EOF:
                continue
            print(f"Kafka Error: {msg.error()}")
            break
        last_log = time.monotonic()

        # Parse the incoming sensor message
        data = json.loads(msg.value().decode('utf-8'))
        run_id = data.get("run_id", "unknown")
        if active_run is None:
            active_run = run_id
            writer.run_id = run_id
            print(f"Following replay run {run_id}")
        elif run_id != active_run:
            continue   # message of another replay
        ts = pd.Timestamp(data["ts"])

        # One write to InfluxDB per time step: flush when the first message of a newer timestamp arrives
        if last_flush_ts is None or ts > last_flush_ts:
            writer.flush()
            last_flush_ts = ts

        if msg.topic().startswith("weather."):
            variable = data["variable"].replace("-", "_")   # back to the SJC.csv column name
            value = float(data["value"])
            events = twin.on_weather(variable, ts, value)
            writer.weather(twin, ts)
            print(f"[{ts}] Weather {variable} = {value} {data.get('unit') or ''} | "
                f"condition={twin.weather.condition} rain={twin.weather.rain.state} "
                f"visibility={twin.weather.visibility.state}")
        else:
            # TrafficSensor payload: sensor_id is a string, the reading is in 'value', time in 'ts'
            sensor_id = int(data['sensor_id'])
            speed = float(data['value'])
            if sensor_id not in twin.traffic:
                continue
            events = twin.on_traffic(sensor_id, ts, speed)
            writer.sensor(twin, sensor_id, ts)

            # Remember the reading (0 = missing in PEMS-BAY, NaN as in training),
            # then forecast every 5-minute step that is complete
            speed_history.setdefault(ts, {})[sensor_id] = speed if speed > 0 else float("nan")
            complete = [t for t in speed_history
                        if (last_forecast_ts is None or t > last_forecast_ts)
                        and (len(speed_history[t]) == N_SENSORS or t < ts)]
            for step_ts in sorted(complete):
                if run_forecast(step_ts):
                    last_forecast_ts = step_ts
            for old in [t for t in speed_history if t < ts - pd.Timedelta(hours=1)]:
                del speed_history[old]

        for event in events:
            print(f"EVENT [{twin.clock}] {event}")
            writer.event(twin.clock, event)

except KeyboardInterrupt:
    print("\nStopping Consumer...")
finally:
    consumer.close()
    writer.close()
