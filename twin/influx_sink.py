"""
influx_sink.py — Writes the state of the Twin (twin_model.py) to InfluxDB 3.

Tables written in the database (default 'dt'). Every row is tagged with the
run_id of the replay, and its time is the EVENT time of the dataset (2017), in UTC:

    sensor_state    one row per traffic reading         (tags: sensor_id, direction, run_id)
    edge_state      one row per traffic reading, for the
                    segment that starts at that sensor   (tags: edge_id, direction, run_id)
    weather_state   one row per closed weather hour      (tags: station, run_id)
    corridor_kpi    one row per direction every 5 dataset minutes (tags: direction, run_id)
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from influxdb_client_3 import InfluxDBClient3, Point

from twin.twin_model import CONDITIONS, TRAFFIC_CODE, Twin

# The model works in naive Bay Area local time; InfluxDB stores UTC
LOCAL = ZoneInfo("America/Los_Angeles")


def to_utc(ts: datetime) -> datetime:
    return ts.replace(tzinfo=LOCAL).astimezone(timezone.utc)


class InfluxSink:
    def __init__(self, host: str, token: str, database: str, station: str = "SJC"):
        self.client = InfluxDBClient3(host=host, token=token, database=database)
        self.station = station
        self.buffer: list[Point] = []

    def sensor(self, twin: Twin, sid: str, ts: datetime, run_id: str) -> None:
        """State of one sensor (and of the segment that starts at it) after a reading."""
        info, fsm = twin.corridor[sid], twin.sensors[sid]
        p = (Point("sensor_state")
             .tag("sensor_id", sid).tag("direction", info.direction).tag("run_id", run_id)
             .field("state", fsm.state.value).field("state_code", TRAFFIC_CODE[fsm.state])
             .field("alert", twin.alert(sid)).field("position_km", info.position_km)
             .field("seq", info.order).field("lat", info.lat).field("lon", info.lon)
             .time(to_utc(ts)))
        if fsm.speed is not None:
            p = p.field("speed", float(fsm.speed))
        self.buffer.append(p)

        for e in twin.edges():
            if e["source"] == sid:
                self.buffer.append(
                    Point("edge_state")
                    .tag("edge_id", e["edge_id"]).tag("direction", e["direction"]).tag("run_id", run_id)
                    .field("source", e["source"]).field("target", e["target"])
                    .field("state", e["state"]).field("state_code", e["state_code"])
                    .field("alert", e["alert"]).field("length_m", e["length_m"])
                    .time(to_utc(ts)))

    def weather(self, twin: Twin, hour: datetime, r, u, cond: str, run_id: str) -> None:
        """Weather state after one hour has been closed (time = end of the hour)."""
        p = (Point("weather_state").tag("station", self.station).tag("run_id", run_id)
             .field("road", twin.weather.road.state).field("condition", cond)
             .field("condition_code", CONDITIONS.index(cond))
             .field("hours_since_valid", twin.weather.hours_since_valid)
             .time(to_utc(hour + timedelta(hours=1))))
        if r is not None:
            p = p.field("precip_mm", float(r))
        if u is not None:
            p = p.field("visibility_mi", float(u))
        self.buffer.append(p)

    def kpis(self, twin: Twin, ts: datetime, run_id: str) -> None:
        """Corridor KPIs per direction: travel time, share of km in red, active alerts."""
        alerts = sum(twin.alert(s) for s in twin.sensors)
        for d, k in twin.travel_times().items():
            self.buffer.append(
                Point("corridor_kpi").tag("direction", d).tag("run_id", run_id)
                .field("travel_time_min", k["travel_time_min"])
                .field("free_flow_min", k["free_flow_min"])
                .field("pct_km_red", k["pct_km_red"]).field("alerts", alerts)
                .time(to_utc(ts)))

    def flush(self) -> None:
        if self.buffer:
            self.client.write(record=self.buffer)
            self.buffer = []

    def close(self) -> None:
        self.flush()
        self.client.close()
