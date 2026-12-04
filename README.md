# BayAreaTrafficDigitalTwin

Digital twin of a 45-sensor corridor of US-101 (San José, both directions), built from the
PEMS-BAY traffic dataset (2017) and the SJC airport weather station. Historical data is replayed
as live sensor streams through Kafka; a consumer keeps the twin state (traffic and weather state
machines), forecasts speeds 15/30 minutes ahead and writes everything to InfluxDB, where a
Streamlit dashboard reads it.

```
producer.py ──Kafka──▶ rep_consumer.py ──▶ InfluxDB ──▶ visualization/dash.py (Streamlit)
                          │  twin/states.py (sensors and weather), twin/corridor.py (directions and queues)
                          └─ ml/predictor.py (speed forecasts)
```

## Run

Only [Docker](https://docs.docker.com/get-docker/) is needed. From the root of the repository:

```bash
docker compose up --build
```

Then open the dashboard on **http://localhost:8501**. The first time takes a few minutes, to download and
build the images. The replay starts by itself on Wednesday 7 June 2017 at 06:00, just before the morning
rush hour, at 60x: 5 minutes of data every 5 seconds.

| Service | What it does | Address |
|---|---|---|
| `producer` | Replays the historical data as live sensors | |
| `kafka` | Message broker, one topic per sensor | `localhost:9092` |
| `consumer` | The twin: states, queues and forecasts | |
| `influxdb` | Stores the states of the twin, in memory | `localhost:8181` |
| `dashboard` | Streamlit dashboard | http://localhost:8501 |
| `kafka-ui` | Shows the topics and their messages | http://localhost:8080 |

**Another period or speed** (options below), while the rest is running:

```bash
docker compose stop producer
docker compose run --rm producer --start "2017-06-14 15:00" --end "2017-06-14 20:00" --speed 120
```

The twin and the dashboard switch to the new replay by themselves.

```bash
docker compose logs -f consumer         # what the twin is doing: events and forecasts
docker compose down -v                  # stop and remove everything
```

If a port is already in use, stop the program that uses it: usually a dashboard started by hand (8501).

### Run without Docker (development)

Kafka and InfluxDB stay in Docker, the three programs run on your computer. Python 3.12 or later is needed.

```bash
pip install -r requirements.txt
docker compose up -d kafka kafka-ui influxdb      # not the other services, or there would be two twins

python stream/rep_consumer.py           # terminal 1: start the consumer FIRST
python stream/producer.py               # terminal 2: replay (60x speed)
streamlit run visualization/dash.py     # terminal 3: dashboard on http://localhost:8501
```

The consumer follows the replays started after it (it reads from the end of the topics). When a new
replay starts, it switches to it with a new twin: there is no need to restart it.

The addresses can be changed with the environment variables `KAFKA_BOOTSTRAP_SERVERS` (default
`localhost:9092`) and `INFLUX_HOST` (default `http://localhost:8181`).

### Producer options

Without options (`python stream/producer.py`) the producer replays the data the ML models were not trained on (2017-05-26 00:00 →
2017-06-30 23:55) at 60x. An earlier `--start` is possible, but the twin makes no forecasts before
2017-05-26: the models have already seen that data. The options used by `docker compose up` are in
`docker-compose.yml`, under `producer`.

| Option | Default | Description |
|---|---|---|
| `--speed` | `60` | Replay multiplier: 60 = 5 minutes of data every 5 seconds. Must be > 0 |
| `--start` | `2017-05-26`, end of the ML training period | First timestamp to replay, Bay Area local time (`2017-05-26` or `'2017-06-07 06:00'`) |
| `--end` | last timestamp of the dataset | Last timestamp to replay (included), same format. A date without time includes the whole day |
| `--init-hours` | `2` | Hours of data before `--start` that define the initial situation. `0` = every state starts `UNKNOWN` |

```bash
python stream/producer.py --start 2017-06-07 --end 2017-06-07              # one day at 60x (~24 min)
python stream/producer.py --start '2017-06-07 06:00' --end '2017-06-07 10:00' --speed 120
```

At startup the producer prints the replay window and roughly how long it will take in real time.

### Initial situation

Before the sensor streams start, the producer sends one message on the topic `twin.initial-situation`
with the readings of the 2 hours before `--start`. The consumer runs its state machines on them, so the
replay begins with the traffic and weather states of that moment, and with forecasts from the first step.
Two hours cover the longest timeout of the state machines (visibility) and the 30 minutes of history the
models need.

## State of the road

The twin works out the state of the road from the states of the sensors, once per 5-minute step:

- **Direction** (NB, SB): `FREE_FLOW` / `SLOW` / `CONGESTED` / `UNKNOWN`, from the time needed to drive the
  whole direction compared with free flow. Same thresholds as a sensor (0.75 and 0.50).
- **Queue**: at least 2 congested sensors in a row, with at most 1 sensor in another state between them.
  It has a tail, a head, a length in km and a trend: `FORMED` → `GROWING` / `STABLE` / `SHRINKING` →
  dissolved, or merged into another queue.

Each sensor stands for the stretch of road from halfway to the previous sensor to halfway to the next one,
so lengths are approximate: sensors are 0.8 km apart on average, 3 km at most. Definitions and thresholds are in
`twin/corridor.py`; `python -m twin.corridor` runs a small example.

## Folders

| Path | Content |
|---|---|
| `sensor_simulator/sensors.py` | Virtual traffic / weather sensors: one thread and one Kafka topic per sensor |
| `stream/producer.py` | Loads the traffic and weather data and replays them through the sensors |
| `stream/rep_consumer.py` | Reads the topics, updates the twin states (`twin/`), runs the forecasts, writes to InfluxDB |
| `twin/states.py` | State machines: traffic per sensor (FREE_FLOW / SLOW / CONGESTED / UNKNOWN), rain, visibility, weather condition |
| `twin/corridor.py` | The road above the sensors: state and travel time of the two directions, queues |
| `twin/influx_writer.py` | Writes the twin states to InfluxDB |
| `visualization/dash.py` | Streamlit dashboard, redraws itself when the twin state changes (theme in `.streamlit/config.toml`) |
| `ml/` | Speed forecasting: `prepare_data.py` (features), `train.py` (training), `predictor.py` (live use) |
| `data/processing/build_replay_data.py` | Extracts the speeds of the 45 sensors from PEMS-BAY (`pems_bay_us101_45.csv.gz`, read by the producer) |
| `data/processing/build_corridor.py` | Builds the US-101 corridor of consecutive sensors (`pems_bay_subset_us101_45_v2.csv`) |

The full PEMS-BAY dataset (`data/original_datasets/pems-bay.h5`, 136 MB) is not in the repository. It is **not
needed to run the twin**, only to retrain the models or to run the scripts in `data/processing/`: download it and
put it there. `build_corridor.py` and `stream/osm_mapping.py` also need `pip install -r requirements-tools.txt`.

## Retrain the forecasting models

```bash
cd ml
python prepare_data.py   # rewrites data/processing/free_flow_speeds.csv
python train.py          # rewrites ml/models/*.joblib and results.csv (~30 s)
```
