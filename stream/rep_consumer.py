import json
import os
import time
from pathlib import Path

import pandas as pd
from confluent_kafka import Consumer, KafkaError, KafkaException, TopicPartition
from confluent_kafka.admin import AdminClient, NewTopic

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ml"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # repo root, for the twin/ package
from predictor import SpeedForecaster  # noqa: E402
from twin.states import UNKNOWN, TwinStates, load_free_flow  # noqa: E402
from twin.corridor import load_corridor  # noqa: E402
from twin.influx_writer import InfluxWriter  # noqa: E402

# 1. Configuration
BOOTSTRAP_SERVERS = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")   # kafka:29092 inside Docker
# File created when the consumer is ready to follow a replay (used by docker-compose.yml to start the producer)
READY_FILE = os.getenv("TWIN_READY_FILE")
ROOT_DIR = Path(__file__).resolve().parent.parent
SENSORS_SUBSET = ROOT_DIR / "data" / "processing" / "pems_bay_subset_us101_45_v2.csv"

# Same sensor subset replayed by stream/producer.py
SELECTED_SENSORS = pd.read_csv(SENSORS_SUBSET)['sensor_id'].tolist()
# Topics written by sensor_simulator.sensors.TrafficSensor: traffic.<sensor_id>.speed
SENSOR_TOPICS = [f"traffic.{s}.speed" for s in SELECTED_SENSORS]

# Weather topics written by sensor_simulator.sensors.WeatherSensor: weather.<station>.<variable>
# (the producer replaces '_' with '-' in variable names)
WEATHER_STATION = "SJC"
WEATHER_VARIABLES = ["tmpc", "dwpc", "relh", "drct", "sped", "p01m", "vsby", "gust", "peak_wind_gust"]
WEATHER_TOPICS = [f"weather.{WEATHER_STATION}.{v.replace('_', '-')}" for v in WEATHER_VARIABLES]

# One message per replay, sent by the producer before the sensor streams
INITIAL_SITUATION_TOPIC = "twin.initial-situation"

# 2. Twin state model (twin/states.py): one traffic state machine per sensor
#    + the weather station (rain and visibility machines, derived condition)
#    + the corridor (twin/corridor.py): state of the two directions, queues
#    Every replay starts from a new twin, see start_run()
FREE_FLOW_SPEEDS = load_free_flow()
twin = TwinStates(SELECTED_SENSORS, FREE_FLOW_SPEEDS, corridor=load_corridor())
print(f"\nTwin state model initialised: {len(twin.traffic)} traffic sensors + weather station {WEATHER_STATION}")

# Output to InfluxDB, read by the Streamlit dashboard (the twin keeps running if InfluxDB is down)
writer = InfluxWriter()

# 3. Setup Kafka Consumer
consumer_config = {
    'bootstrap.servers': BOOTSTRAP_SERVERS,
    'group.id': 'traffic-representation-group-v2',
    'auto.offset.reset': 'earliest'
}
consumer = Consumer(consumer_config)
# Automatic partition assignment wasn't working, so partition 0 of each topic is assigned manually.
# Start from the END of every topic: Kafka keeps all the old replays forever
# (KAFKA_LOG_RETENTION_MS=-1), so only a replay started AFTER this consumer is followed.
ALL_TOPICS = SENSOR_TOPICS + WEATHER_TOPICS + [INITIAL_SITUATION_TOPIC]
# The topics must exist before "the end" is looked up: on a new broker the first messages would be lost
admin = AdminClient({'bootstrap.servers': BOOTSTRAP_SERVERS})
for created in admin.create_topics([NewTopic(t, num_partitions=1, replication_factor=1) for t in ALL_TOPICS]).values():
    try:
        created.result()
    except KafkaException as e:
        if e.args[0].code() != KafkaError.TOPIC_ALREADY_EXISTS:
            raise


def end_of(topic, attempts=60):
    """Position after the last message of a topic. A topic that was just created may need a moment to answer."""
    for attempt in range(1, attempts + 1):
        try:
            return consumer.get_watermark_offsets(TopicPartition(topic, 0), timeout=10)[1]
        except KafkaException:
            if attempt == attempts:
                raise
            time.sleep(0.5)


# The end is looked up now: OFFSET_END would be resolved later, when messages may already be arriving
consumer.assign([TopicPartition(topic, 0, end_of(topic)) for topic in ALL_TOPICS])

active_run = None   # run_id of the replay being followed; messages of other runs are ignored

# 4. ML enrichment: speed forecasts, turned into forecast states by the twin
forecaster = SpeedForecaster()
speed_history = {}        # timestamp -> {sensor_id: speed}, the last hour of readings
last_forecast_ts = None   # latest 5-minute step that already has forecasts
N_SENSORS = len(SELECTED_SENSORS)


def write_road_state():
    """Directions and queues at the latest complete step, and the sensors that are UNKNOWN:
    a silent sensor sends no reading, so nothing else would tell the dashboard."""
    writer.corridor(twin.corridor)
    for s, t in twin.traffic.items():
        if t.state == UNKNOWN:
            writer.sensor(twin, s, twin.corridor.last_ts)


def start_run(run_id, start, traffic=None, weather=None):
    """Follow a new replay: new twin, put in the initial situation given by the readings before the start.
    Without those readings every state is UNKNOWN until its first reading."""
    global twin, active_run, speed_history, last_forecast_ts, last_flush_ts
    active_run = run_id
    twin = TwinStates(SELECTED_SENSORS, FREE_FLOW_SPEEDS, corridor=load_corridor())
    speed_history, last_forecast_ts, last_flush_ts = {}, None, None
    writer.start_run(run_id, start, forecaster.train_end)
    print(f"Following replay run {run_id}, from {start}")

    traffic = {int(s): [(pd.Timestamp(t), v) for t, v in rows] for s, rows in (traffic or {}).items()}
    weather = {var.replace("-", "_"): [(pd.Timestamp(t), v) for t, v in rows]
               for var, rows in (weather or {}).items()}
    twin.initialise(traffic, weather)
    if twin.clock is None:
        print("Initial situation: no earlier readings, every state is UNKNOWN")
        return

    # The same readings are the history of the first forecasts
    for s, rows in traffic.items():
        for t, speed in rows:
            speed_history.setdefault(t, {})[s] = speed if speed > 0 else float("nan")
    last_forecast_ts = max(speed_history, default=None)   # forecasts start with the replay

    # Show the initial situation in the dashboard, at the time of its latest readings
    if last_forecast_ts is not None:
        for s in twin.traffic:
            writer.sensor(twin, s, last_forecast_ts)
    if twin.corridor.last_ts is not None:
        write_road_state()
    last_weather_ts = max((t for rows in weather.values() for t, _ in rows), default=None)
    if last_weather_ts is not None:
        writer.weather(twin, last_weather_ts)
    writer.flush()
    counts = {state: n for state, n in twin.snapshot()["counts"].items() if n}
    directions = {name: d.state for name, d in twin.corridor.directions.items()}
    print(f"Initial situation at {twin.clock}: traffic {counts} | directions {directions} | "
          f"queues {list(twin.corridor.queues.values())} | weather condition={twin.weather.condition} "
          f"rain={twin.weather.rain.state} visibility={twin.weather.visibility.state}")


def run_forecast(step_ts):
    """Forecast all sensors from the readings up to step_ts. Returns False if not enough history yet."""
    if step_ts < forecaster.train_end:
        return True    # training period: the models have already seen this data, no forecast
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
if READY_FILE:
    Path(READY_FILE).touch()

WAIT_LOG_EVERY_S = 10.0
last_log = time.monotonic()
last_flush_ts = None   # timestamp of the last InfluxDB write
try:
    while True:
        msg = consumer.poll(1.0)  # Wait up to 1 second for a message

        if msg is None:
            writer.flush()    # the step is complete: do not wait for the next one (there is none after the last)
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
        if msg.topic() == INITIAL_SITUATION_TOPIC:
            start_run(run_id, data["start"], data["traffic"], data["weather"])
            continue
        if active_run is None:
            start_run(run_id, data["ts"])    # consumer started in the middle of a replay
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
            previous_step = twin.corridor.last_ts
            events = twin.on_traffic(sensor_id, ts, speed)
            writer.sensor(twin, sensor_id, ts)
            if twin.corridor.last_ts != previous_step:     # a step is complete: new directions and queues
                write_road_state()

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
