"""
states.py — Simple state machines for the traffic sensors and the weather station.

Pure Python (no Kafka, no plotting): rep_consumer.py feeds the readings in,
the visualisation reads the states out.

Traffic (one TrafficState per sensor), based on speed / free-flow speed:
    FREE_FLOW   ratio >= 0.75   (not congested, same 0.75 threshold as ml/train.py)
    SLOW        0.50 <= ratio < 0.75
    CONGESTED   ratio < 0.50
    UNKNOWN     no valid reading yet, or no reading for SENSOR_TIMEOUT
                (speed 0 means 'missing' in PEMS-BAY and is ignored)

Weather (SJC station): two separate machines + one derived condition.
    RainState        from p01m (EVENT mode: a message only when it rains)
        DRY          no p01m for RAIN_TIMEOUT
        RAIN         0 < p01m < 2.5 mm/h
        HEAVY_RAIN   p01m >= 2.5 mm/h
        UNKNOWN      start of the replay, until RAIN_TIMEOUT has passed without rain
    VisibilityState  from vsby (PERIODIC: about one message per hour)
        GOOD         vsby >= 3 miles
        REDUCED      1 <= vsby < 3 miles
        POOR         vsby < 1 mile
        UNKNOWN      no observation yet, or the last one is older than VISIBILITY_STALE
    Condition (output function of the two machines, not a machine itself)
        SEVERE       HEAVY_RAIN or POOR
        ADVERSE      RAIN or REDUCED
        GOOD         otherwise
        UNKNOWN      only when BOTH rain and visibility are UNKNOWN

The states of the road above the single sensors (directions and queues) are in corridor.py.

All machines are driven by EVENT time (the 'ts' of the messages), not by the
wall clock, so a replay at any speed gives the same states.
"""
from __future__ import annotations

import csv
from datetime import timedelta
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
FREE_FLOW_CSV = ROOT_DIR / "data" / "processing" / "free_flow_speeds.csv"   # written by ml/prepare_data.py

UNKNOWN = "UNKNOWN"

# --- Traffic ---------------------------------------------------------------- #
FREE_FLOW, SLOW, CONGESTED = "FREE_FLOW", "SLOW", "CONGESTED"
SLOW_BELOW = 0.75            # fraction of free-flow speed; same 'congested' definition as ml/train.py
CONGESTED_BELOW = 0.50
SENSOR_TIMEOUT = timedelta(minutes=15)   # 3 missed 5-minute readings
DEFAULT_FREE_FLOW_MPH = 65.0

# --- Weather ---------------------------------------------------------------- #
DRY, RAIN, HEAVY_RAIN = "DRY", "RAIN", "HEAVY_RAIN"
GOOD, REDUCED, POOR = "GOOD", "REDUCED", "POOR"
ADVERSE, SEVERE = "ADVERSE", "SEVERE"     # (+ GOOD, UNKNOWN) for the condition
HEAVY_RAIN_MM = 2.5             # mm in one hour
LOW_VISIBILITY_MILES = 3.0      # same threshold as ml/prepare_data.py and rep_consumer.py
POOR_VISIBILITY_MILES = 1.0
RAIN_TIMEOUT = timedelta(hours=1)        # p01m is a 1-hour total, published only when it rains
VISIBILITY_STALE = timedelta(hours=2)    # vsby arrives roughly every hour

# Numeric codes (e.g. for colours in a dashboard); new states get new codes, never renumber
TRAFFIC_CODE = {UNKNOWN: 0, FREE_FLOW: 1, SLOW: 2, CONGESTED: 3}
RAIN_CODE = {UNKNOWN: 0, DRY: 1, RAIN: 2, HEAVY_RAIN: 3}
VISIBILITY_CODE = {UNKNOWN: 0, GOOD: 1, REDUCED: 2, POOR: 3}
CONDITION_CODE = {UNKNOWN: 0, GOOD: 1, ADVERSE: 2, SEVERE: 3}


def load_free_flow(path: Path = FREE_FLOW_CSV) -> dict[int, float]:
    """{sensor_id: free-flow speed in mph}."""
    with open(path, newline="") as f:
        return {int(r["sensor_id"]): float(r["free_flow_mph"]) for r in csv.DictReader(f)}


def classify_speed(speed: float | None, free_flow: float) -> str:
    """Speed -> traffic state. Also used for forecasts (e.g. the ML speed in 30 minutes)."""
    if speed is None or speed <= 0:          # 0 means 'no reading' in PEMS-BAY
        return UNKNOWN
    ratio = speed / free_flow
    if ratio < CONGESTED_BELOW:
        return CONGESTED
    if ratio < SLOW_BELOW:
        return SLOW
    return FREE_FLOW


def classify_rain(mm: float) -> str:
    if mm >= HEAVY_RAIN_MM:
        return HEAVY_RAIN
    return RAIN if mm > 0 else DRY


def classify_visibility(miles: float) -> str:
    if miles < POOR_VISIBILITY_MILES:
        return POOR
    return REDUCED if miles < LOW_VISIBILITY_MILES else GOOD


def weather_condition(rain: str, visibility: str) -> str:
    """Output function: (rain state, visibility state) -> overall weather condition."""
    if rain == UNKNOWN and visibility == UNKNOWN:
        return UNKNOWN
    if rain == HEAVY_RAIN or visibility == POOR:
        return SEVERE
    if rain == RAIN or visibility == REDUCED:
        return ADVERSE
    return GOOD


class Machine:
    """Base: holds a state and reports (old, new) when it changes."""

    def __init__(self):
        self.state = UNKNOWN

    def _set(self, new: str):
        old, self.state = self.state, new
        return (old, new) if old != new else None


# --------------------------------------------------------------------------- #
# Traffic
# --------------------------------------------------------------------------- #
class TrafficState(Machine):
    """State of one traffic sensor (= the road section where it is installed)."""

    def __init__(self, sensor_id: int, free_flow: float = DEFAULT_FREE_FLOW_MPH):
        super().__init__()
        self.sensor_id = sensor_id
        self.free_flow = free_flow
        self.speed: float | None = None
        self.last_ts = None
        self.forecast: dict[str, str] = {}   # e.g. {'15min': 'SLOW', '30min': 'CONGESTED'}

    def update(self, ts, speed: float):
        """New reading. Returns (old, new) if the state changed, else None."""
        new = classify_speed(speed, self.free_flow)
        if new == UNKNOWN:                    # missing reading: keep the last state until the timeout
            return None
        self.speed, self.last_ts = float(speed), ts
        return self._set(new)

    def check_timeout(self, now):
        """No reading for SENSOR_TIMEOUT -> UNKNOWN."""
        if self.state != UNKNOWN and self.last_ts is not None and now - self.last_ts > SENSOR_TIMEOUT:
            self.speed = None
            return self._set(UNKNOWN)
        return None

    def set_forecast(self, speeds: dict[str, float]) -> None:
        """speeds: {'15min': mph, '30min': mph} from the ML model -> forecast states."""
        self.forecast = {h: classify_speed(v, self.free_flow) for h, v in speeds.items()}

    @property
    def code(self) -> int:
        return TRAFFIC_CODE[self.state]

    def __repr__(self):
        return f"TrafficState({self.sensor_id}: {self.state}, speed={self.speed})"


# --------------------------------------------------------------------------- #
# Weather
# --------------------------------------------------------------------------- #
class RainState(Machine):
    """Rain from p01m. p01m arrives only when it rains, so rain ends by timeout."""

    def __init__(self):
        super().__init__()
        self.mm = 0.0
        self.last_ts = None     # last p01m message
        self.start_ts = None    # first time the twin clock was seen

    def update(self, ts, mm: float):
        self.mm, self.last_ts = float(mm), ts
        return self._set(classify_rain(self.mm))

    def check_timeout(self, now):
        if self.start_ts is None:
            self.start_ts = now
        if self.state in (RAIN, HEAVY_RAIN) and now - self.last_ts > RAIN_TIMEOUT:
            self.mm = 0.0
            return self._set(DRY)
        if self.state == UNKNOWN and now - self.start_ts > RAIN_TIMEOUT:
            return self._set(DRY)     # no rain seen during the first hour: it is dry
        return None

    @property
    def code(self) -> int:
        return RAIN_CODE[self.state]


class VisibilityState(Machine):
    """Visibility from vsby (periodic). Too old -> UNKNOWN."""

    def __init__(self):
        super().__init__()
        self.miles: float | None = None
        self.last_ts = None

    def update(self, ts, miles: float):
        self.miles, self.last_ts = float(miles), ts
        return self._set(classify_visibility(self.miles))

    def check_timeout(self, now):
        if self.state != UNKNOWN and now - self.last_ts > VISIBILITY_STALE:
            self.miles = None
            return self._set(UNKNOWN)
        return None

    @property
    def code(self) -> int:
        return VISIBILITY_CODE[self.state]


class WeatherState:
    """The weather station: a RainState, a VisibilityState and the derived condition."""

    def __init__(self, station: str = "SJC"):
        self.station = station
        self.rain = RainState()
        self.visibility = VisibilityState()
        self.condition = UNKNOWN

    def _collect(self, changes: dict) -> list[tuple[str, str, str]]:
        """changes: {machine name: (old, new) or None}. Adds the condition change, if any."""
        events = [(name, *t) for name, t in changes.items() if t]
        new = weather_condition(self.rain.state, self.visibility.state)
        if new != self.condition:
            events.append(("condition", self.condition, new))
            self.condition = new
        return events

    def update(self, variable: str, ts, value: float) -> list[tuple[str, str, str]]:
        """New reading (variable as in SJC.csv). Other variables are ignored.
        Returns a list of (machine, old, new)."""
        if variable == "p01m":
            return self._collect({"rain": self.rain.update(ts, value)})
        if variable == "vsby":
            return self._collect({"visibility": self.visibility.update(ts, value)})
        return []

    def check_timeout(self, now) -> list[tuple[str, str, str]]:
        return self._collect({"rain": self.rain.check_timeout(now),
                              "visibility": self.visibility.check_timeout(now)})

    @property
    def code(self) -> int:
        return CONDITION_CODE[self.condition]

    def __repr__(self):
        return (f"WeatherState({self.station}: {self.condition}, rain={self.rain.state} {self.rain.mm} mm, "
                f"visibility={self.visibility.state} {self.visibility.miles} mi)")


# --------------------------------------------------------------------------- #
# Container: all sensors + the weather station
# --------------------------------------------------------------------------- #
class TwinStates:
    """All the states of the twin. Feed it with on_traffic / on_weather, read snapshot().

    corridor (twin/corridor.py, optional): directions and queues, updated once per time step:
    when all the sensors have reported, or when the next step begins if some of them are silent."""

    def __init__(self, sensor_ids, free_flow: dict[int, float] | None = None, station: str = "SJC",
                 corridor=None):
        free_flow = free_flow or {}
        self.traffic = {s: TrafficState(s, free_flow.get(s, DEFAULT_FREE_FLOW_MPH)) for s in sensor_ids}
        self.weather = WeatherState(station)
        self.corridor = corridor
        self.clock = None   # latest event time seen
        self._step_ts = None            # traffic step being received...
        self._reported: set = set()     # ...and the sensors that have already reported in it

    def _weather_events(self, changes) -> list[str]:
        return [f"weather {self.weather.station} {name}: {old} -> {new}" for name, old, new in changes]

    def _tick(self, ts) -> list[str]:
        """Advance the twin clock and apply the time-based rules."""
        if self.clock is None or ts > self.clock:
            self.clock = ts
        events = []
        for s in self.traffic.values():
            if (t := s.check_timeout(self.clock)):
                events.append(f"sensor {s.sensor_id}: {t[0]} -> {t[1]}")
        return events + self._weather_events(self.weather.check_timeout(self.clock))

    def initialise(self, traffic: dict, weather: dict) -> None:
        """Initial situation: run the state machines on the readings just before the replay, so
        the twin starts in the state it would be in if it had already been running.
        traffic: {sensor_id: [(ts, speed), ...]}, weather: {variable: [(ts, value), ...]}.
        The transitions are not returned: they happened before the replay."""
        readings = [(ts, self.on_traffic, s, v) for s, rows in traffic.items() for ts, v in rows]
        readings += [(ts, self.on_weather, var, v) for var, rows in weather.items() for ts, v in rows]
        for ts, handler, source, value in sorted(readings, key=lambda r: r[0]):
            handler(source, ts, value)

    def _close_step(self) -> list[str]:
        """The sensor states describe one whole step: work out directions and queues from them."""
        if self.corridor is None or not self._reported:
            return []
        self._reported = set()
        return self.corridor.update(self._step_ts, self.traffic)

    def on_traffic(self, sensor_id: int, ts, speed: float) -> list[str]:
        if sensor_id not in self.traffic:
            return self._tick(ts)
        events = []
        if self._step_ts is None or ts > self._step_ts:
            events += self._close_step()      # some sensors were silent in the previous step
            self._step_ts = ts
        events += self._tick(ts)
        if (t := self.traffic[sensor_id].update(ts, speed)):
            events.append(f"sensor {sensor_id}: {t[0]} -> {t[1]}")
        if ts == self._step_ts:
            self._reported.add(sensor_id)
            if len(self._reported) == len(self.traffic):
                events += self._close_step()
        return events

    def on_weather(self, variable: str, ts, value: float) -> list[str]:
        events = self._tick(ts)
        return events + self._weather_events(self.weather.update(variable, ts, value))

    def snapshot(self) -> dict:
        """Current states, ready for a visualisation."""
        w = self.weather
        return {
            "clock": self.clock,
            "weather": {
                "condition": w.condition, "code": w.code,
                "rain": {"state": w.rain.state, "code": w.rain.code, "mm": w.rain.mm},
                "visibility": {"state": w.visibility.state, "code": w.visibility.code,
                               "miles": w.visibility.miles},
            },
            "sensors": {s: {"state": t.state, "code": t.code, "speed": t.speed, "forecast": t.forecast}
                        for s, t in self.traffic.items()},
            "directions": self.corridor.snapshot() if self.corridor else {},
            "counts": {st: sum(t.state == st for t in self.traffic.values()) for st in TRAFFIC_CODE},
        }


if __name__ == "__main__":
    # Small self-test with made-up readings
    from datetime import datetime

    free_flow = load_free_flow()
    sid = next(iter(free_flow))
    twin = TwinStates([sid], free_flow)
    t0 = datetime(2017, 6, 1, 8, 0)
    m = lambda k: t0 + timedelta(minutes=k)

    print(f"Sensor {sid}, free flow {free_flow[sid]} mph")
    for k, v in [(0, 66), (5, 45), (10, 25), (15, 0), (20, 60)]:
        print(f"  t+{k:>2} speed {v:>2} ->", twin.on_traffic(sid, m(k), v) or "-", "|", twin.traffic[sid].state)
    print("  t+40 no data   ->", twin._tick(m(40)), "|", twin.traffic[sid].state)

    print("Weather")
    for k, var, v in [(45, "vsby", 10), (105, "vsby", 10), (110, "p01m", 0.5), (165, "vsby", 2.0),
                      (170, "p01m", 4.0), (225, "vsby", 8), (285, "vsby", 9)]:
        print(f"  t+{k:>3} {var}={v:<4} ->", twin.on_weather(var, m(k), v) or "-", "|", twin.weather)
    print("  t+500 no data   ->", twin._tick(m(500)), "|", twin.weather)

    twin.traffic[sid].set_forecast({"15min": 50.0, "30min": 30.0})
    print("Forecast states:", twin.traffic[sid].forecast)
