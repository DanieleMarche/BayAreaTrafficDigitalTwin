"""
influx_writer.py — Writes the twin states (stream/states.py) to InfluxDB 3,
where the Streamlit dashboard (visualization/app.py) reads them.

Tables in the database (default 'traffic_twin'). Every row is tagged with the
run_id of the replay; its time is the EVENT time of the dataset (2017), in UTC.

    sensor_state    one row per traffic reading       tags: sensor_id, run_id
    forecast        one row per sensor per 5-min step  tags: sensor_id, run_id  (time = when it was made)
    weather_state   one row per weather reading        tags: station, run_id
    events          one row per state transition       tags: kind (sensor/weather), run_id

Points are buffered and written in batches (flush()). If InfluxDB cannot be
reached, a warning is printed and the writer disables itself: the twin keeps running.

Configuration (environment variables): INFLUX_HOST, INFLUX_DATABASE, INFLUX_TOKEN.
"""
from __future__ import annotations

import os

import pandas as pd
from influxdb_client_3 import InfluxDBClient3, Point

INFLUX_HOST = os.getenv("INFLUX_HOST", "http://localhost:8181")
INFLUX_DATABASE = os.getenv("INFLUX_DATABASE", "traffic_twin")
INFLUX_TOKEN = os.getenv("INFLUX_TOKEN", "none")   # the docker-compose InfluxDB runs --without-auth
MAX_BUFFER = 5000


def utc(ts):
    """Timezone-aware timestamp -> UTC datetime for InfluxDB."""
    return pd.Timestamp(ts).tz_convert("UTC").to_pydatetime()


class InfluxWriter:
    def __init__(self, host: str = INFLUX_HOST, database: str = INFLUX_DATABASE, token: str = INFLUX_TOKEN):
        self.run_id = "unknown"   # set by the consumer when the first message arrives
        self.buffer: list[Point] = []
        self._event_count: dict = {}   # (source, time) -> events already written at that time
        try:
            # write_no_sync: InfluxDB 3 answers immediately instead of waiting for its WAL flush
            # (~1 s per write), so the consumer keeps up with the replay; no_sync needs the v3 write API.
            # Data becomes queryable ~1 s later.
            self.client = InfluxDBClient3(host=host, database=database, token=token,
                                          write_no_sync=True, write_use_v2_api=False)
            self.enabled = True
            print(f"InfluxDB output: {host}, database '{database}'")
        except Exception as e:
            self.client, self.enabled = None, False
            print(f"WARNING: InfluxDB output disabled ({e})")

    def _add(self, point: Point) -> None:
        if self.enabled:
            self.buffer.append(point)
            if len(self.buffer) >= MAX_BUFFER:
                self.flush()

    def sensor(self, twin, sensor_id: int, ts) -> None:
        t = twin.traffic[sensor_id]
        p = (Point("sensor_state").tag("sensor_id", str(sensor_id)).tag("run_id", self.run_id)
             .field("state", t.state).field("state_code", t.code).time(utc(ts)))
        if t.speed is not None:
            p = p.field("speed", t.speed)
        self._add(p)

    def forecast(self, sensor_id: int, ts, speeds: dict, states: dict) -> None:
        p = Point("forecast").tag("sensor_id", str(sensor_id)).tag("run_id", self.run_id).time(utc(ts))
        for h, v in speeds.items():
            p = p.field(f"speed_{h}", float(v)).field(f"state_{h}", states[h])
        self._add(p)

    def weather(self, twin, ts) -> None:
        w = twin.weather
        p = (Point("weather_state").tag("station", w.station).tag("run_id", self.run_id)
             .field("condition", w.condition).field("condition_code", w.code)
             .field("rain_state", w.rain.state).field("rain_mm", float(w.rain.mm))
             .field("visibility_state", w.visibility.state).time(utc(ts)))
        if w.visibility.miles is not None:
            p = p.field("visibility_miles", float(w.visibility.miles))
        self._add(p)

    def event(self, ts, text: str) -> None:
        """text as produced by TwinStates, e.g. 'sensor 402359: SLOW -> CONGESTED'
        or 'weather SJC rain: DRY -> RAIN'."""
        words = text.split()
        kind = words[0]                                                  # 'sensor' or 'weather'
        source = words[1].rstrip(":") if kind == "sensor" else words[2].rstrip(":")   # sensor id / machine
        # InfluxDB keeps ONE row per (table, tags, time): events with the same source and time
        # (e.g. A -> UNKNOWN -> B in the same step) get a 1 ns offset so none is overwritten
        key = (source, pd.Timestamp(ts))
        n = self._event_count.get(key, 0)
        self._event_count[key] = n + 1
        self._add(Point("events").tag("kind", kind).tag("source", source).tag("run_id", self.run_id)
                  .field("text", text).time(pd.Timestamp(ts).value + n))   # int = ns since epoch (UTC)

    def flush(self) -> None:
        if not (self.enabled and self.buffer):
            return
        try:
            self.client.write(record=self.buffer)
        except Exception as e:
            self.enabled = False
            print(f"WARNING: InfluxDB write failed, output disabled for this run ({e})")
        self.buffer = []
        self._event_count = {}   # events of older steps can no longer collide

    def close(self) -> None:
        self.flush()
        if self.client is not None:
            self.client.close()
