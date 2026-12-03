"""
corridor.py — The road above the single sensors: directions, road sections and queues.

Pure Python, like states.py. A sensor state says how ONE point of the road is doing; this
module uses the order of the sensors along the road to say how the road as a whole is doing.

Entities
    Section     the stretch of road one sensor stands for: from halfway to the previous
                sensor to halfway to the next one (km from the start of the direction)
    Direction   the ordered sections of one direction (NB or SB), with a state of its own
    Queue       consecutive congested sections of one direction
    Corridor    the two directions and the queues that are active now

Relations
    sensor --observes--> section --part of--> direction
    section --next--> section        (order_in_direction = direction of travel)
    queue --covers--> sections       tail = upstream end, where drivers meet the queue
                                     head = downstream end, where traffic speeds up again

Direction state machine: FREE_FLOW / SLOW / CONGESTED / UNKNOWN
    The same thresholds as a sensor, applied to the time needed to drive the whole direction:
    ratio = free-flow travel time / current travel time (>= 0.75 free flow, < 0.50 congested).
    UNKNOWN when the sensors with a known state cover less than MIN_COVERAGE of the road.

Queue state machine: FORMED -> GROWING / STABLE / SHRINKING -> DISSOLVED, or MERGED into another
    A queue is at least MIN_CONGESTED sensors in state CONGESTED, with at most MAX_GAP sensors in
    a different state between two of them. On the replay period this gives ~6 queues per day;
    counting every congested sensor as a queue gives ~24, mostly one sensor flickering.
    The trend compares the length with the one TREND_WINDOW ago.
    A queue keeps its id while it shares sections with itself at the previous step. If two queues
    join, the one with the larger overlap survives; if one splits, the larger part keeps the id.

The corridor is updated once per 5-minute step, when all the sensors have reported (see
TwinStates): updating it at every message would mix two steps and create queues that never existed.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

from twin.states import CONGESTED, TRAFFIC_CODE, UNKNOWN, Machine, TrafficState, classify_speed

ROOT_DIR = Path(__file__).resolve().parent.parent
CORRIDOR_CSV = ROOT_DIR / "data" / "processing" / "pems_bay_subset_us101_45_v2.csv"
KM_PER_MILE = 1.609344

FORMED, GROWING, STABLE, SHRINKING = "FORMED", "GROWING", "STABLE", "SHRINKING"

MIN_COVERAGE = 0.5                       # share of the road with a known state
MIN_CONGESTED = 2                        # congested sensors needed to call it a queue
MAX_GAP = 1                              # sensors in another state tolerated inside a queue
TREND_WINDOW = timedelta(minutes=15)
TREND_KM = 1.0                           # about one section; smaller length changes count as STABLE


@dataclass(frozen=True)
class Section:
    sensor_id: int
    start_km: float
    end_km: float

    @property
    def km(self) -> float:
        return self.end_km - self.start_km


class Direction(Machine):
    """One direction of the road. Its state comes from the travel time over all its sections."""

    def __init__(self, name: str, sensors: list[tuple[int, float]]):
        """sensors: (sensor_id, position_km), in the direction of travel."""
        super().__init__()
        self.name = name
        km = [position for _, position in sensors]
        borders = [km[0]] + [(a + b) / 2 for a, b in zip(km, km[1:])] + [km[-1]]
        self.sections = [Section(s, borders[i], borders[i + 1]) for i, (s, _) in enumerate(sensors)]
        self.km = sum(s.km for s in self.sections)
        self.travel_min: float | None = None       # minutes to drive the whole direction now
        self.free_flow_min: float | None = None    # the same without traffic

    def update(self, sensors: dict[int, TrafficState]):
        """Returns (old, new) if the state changed, else None."""
        known = [(s.km, sensors[s.sensor_id]) for s in self.sections if sensors[s.sensor_id].state != UNKNOWN]
        known_km = sum(km for km, _ in known)
        if known_km < MIN_COVERAGE * self.km:
            self.travel_min = self.free_flow_min = None
            return self._set(UNKNOWN)
        # Sections without a reading are assumed to be like the average of the others
        minutes = 60 / KM_PER_MILE * self.km / known_km
        self.travel_min = minutes * sum(km / t.speed for km, t in known)
        self.free_flow_min = minutes * sum(km / t.free_flow for km, t in known)
        return self._set(classify_speed(1 / self.travel_min, 1 / self.free_flow_min))

    @property
    def delay_min(self) -> float | None:
        return None if self.travel_min is None else max(0.0, self.travel_min - self.free_flow_min)

    @property
    def code(self) -> int:
        return TRAFFIC_CODE[self.state]

    def find_queues(self, sensors: dict[int, TrafficState]) -> list[list[Section]]:
        """The stretches of road that are queues now."""
        groups: list[list[int]] = []
        for i, section in enumerate(self.sections):
            if sensors[section.sensor_id].state != CONGESTED:
                continue
            if groups and i - groups[-1][-1] <= MAX_GAP + 1:
                groups[-1].append(i)
            else:
                groups.append([i])
        return [self.sections[g[0]:g[-1] + 1] for g in groups if len(g) >= MIN_CONGESTED]


class Queue(Machine):
    """A queue followed over time. Its state is the trend of its length."""

    def __init__(self, queue_id: str, direction: str, ts, sections: list[Section]):
        super().__init__()
        self.state = FORMED
        self.queue_id = queue_id
        self.direction = direction
        self.started = ts
        self.sections = sections
        self.max_km = self.km
        self._history = [(ts, self.km)]       # the last TREND_WINDOW

    def move(self, ts, sections: list[Section]):
        """New position of the queue. Returns (old, new) if the trend changed, else None."""
        self.sections = sections
        self.max_km = max(self.max_km, self.km)
        self._history = [(t, km) for t, km in self._history if ts - t <= TREND_WINDOW] + [(ts, self.km)]
        if ts - self.started < TREND_WINDOW:  # too young to have a trend
            return None
        change = self.km - self.km_before
        return self._set(GROWING if change >= TREND_KM else SHRINKING if change <= -TREND_KM else STABLE)

    @property
    def km(self) -> float:
        return self.sections[-1].end_km - self.sections[0].start_km

    @property
    def km_before(self) -> float:
        """Length TREND_WINDOW ago."""
        return self._history[0][1]

    @property
    def tail(self) -> Section:
        return self.sections[0]

    @property
    def head(self) -> Section:
        return self.sections[-1]

    def __repr__(self):
        return (f"Queue({self.queue_id}: {self.state}, {self.km:.1f} km, "
                f"tail {self.tail.sensor_id} -> head {self.head.sensor_id})")


class Corridor:
    """The directions and the active queues. Feed it with update(), once per time step."""

    def __init__(self, sensors: dict[str, list[tuple[int, float]]]):
        """sensors: {direction: [(sensor_id, position_km), ...] in the direction of travel}."""
        self.directions = {name: Direction(name, s) for name, s in sensors.items()}
        self.queues: dict[str, Queue] = {}                   # active queues, by id
        self.last_ts = None                                  # latest step the corridor describes
        self._created = dict.fromkeys(sensors, 0)

    def queues_of(self, direction: str) -> list[Queue]:
        """Active queues of one direction, in the direction of travel."""
        return sorted((q for q in self.queues.values() if q.direction == direction),
                      key=lambda q: q.tail.start_km)

    def queue_km(self, direction: str) -> float:
        return sum(q.km for q in self.queues_of(direction))

    def update(self, ts, sensors: dict[int, TrafficState]) -> list[str]:
        """sensors: the sensor states at the end of step ts. Returns the direction and queue events."""
        self.last_ts = ts
        events = []
        for name, direction in self.directions.items():
            if (t := direction.update(sensors)):
                events.append(f"direction {name}: {t[0]} -> {t[1]}")
            events += self._follow_queues(ts, name, direction.find_queues(sensors))
        return events

    def _follow_queues(self, ts, direction: str, found: list[list[Section]]) -> list[str]:
        """Match the queues found now with the ones of the previous step."""
        before = {q.queue_id: set(q.sections) for q in self.queues_of(direction)}
        shared = [(sum(s.km for s in old.intersection(sections)), i, queue_id)
                  for i, sections in enumerate(found) for queue_id, old in before.items()
                  if old.intersection(sections)]

        events, owner = [], {}               # owner: position in 'found' -> queue id
        for _, i, queue_id in sorted(shared, key=lambda m: -m[0]):     # largest overlap first
            if i not in owner and queue_id not in owner.values():
                owner[i] = queue_id
                queue = self.queues[queue_id]
                if queue.move(ts, found[i]):
                    events.append(f"queue {queue_id}: {queue.state} {queue.km_before:.1f} -> {queue.km:.1f} km")

        for i, sections in enumerate(found):
            if i not in owner:
                self._created[direction] += 1
                queue = Queue(f"{direction}-{self._created[direction]}", direction, ts, sections)
                self.queues[queue.queue_id] = queue
                owner[i] = queue.queue_id
                events.append(f"queue {queue.queue_id}: {FORMED} {queue.km:.1f} km, "
                              f"tail {queue.tail.sensor_id} -> head {queue.head.sensor_id}")

        for queue_id in sorted(before.keys() - set(owner.values())):
            queue = self.queues.pop(queue_id)
            into = next((owner[i] for _, i, q in shared if q == queue_id), None)
            end = f"MERGED into {into}" if into else "DISSOLVED"
            minutes = (ts - queue.started).total_seconds() / 60
            events.append(f"queue {queue_id}: {end} after {minutes:.0f} min, max {queue.max_km:.1f} km")
        return events

    def snapshot(self) -> dict:
        return {name: {"state": d.state, "code": d.code, "travel_min": d.travel_min, "delay_min": d.delay_min,
                       "queue_km": self.queue_km(name),
                       "queues": [{"id": q.queue_id, "state": q.state, "km": q.km, "started": q.started,
                                   "tail": q.tail.sensor_id, "head": q.head.sensor_id}
                                  for q in self.queues_of(name)]}
                for name, d in self.directions.items()}


def load_corridor(path: Path = CORRIDOR_CSV) -> Corridor:
    """Corridor from the sensor table written by data/processing/build_corridor.py."""
    with open(path, newline="") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: (r["direction"], int(r["order_in_direction"])))
    sensors: dict[str, list[tuple[int, float]]] = {}
    for r in rows:
        sensors.setdefault(r["direction"], []).append((int(r["sensor_id"]), float(r["position_km"])))
    return Corridor(sensors)


if __name__ == "__main__":
    # Small self-test: a queue forms, grows upstream, splits, merges again and dissolves.
    # Run it from the repo root: python -m twin.corridor
    from datetime import datetime

    corridor = Corridor({"NB": [(i, float(i)) for i in range(10)]})     # one sensor per km
    sensors = {i: TrafficState(i, free_flow=65.0) for i in range(10)}
    steps = [[], [5], [5, 6], [4, 5, 6], [3, 4, 5, 6], [2, 3, 4, 5, 6], [2, 3, 4, 5, 6],
             [1, 2, 5, 6, 7], [1, 2, 3, 4, 5, 6, 7], [6, 7], [7], []]
    for k, congested in enumerate(steps):
        ts = datetime(2017, 6, 1, 8, 0) + timedelta(minutes=5 * k)
        for i, t in sensors.items():
            t.update(ts, 20.0 if i in congested else 65.0)
        events = corridor.update(ts, sensors)
        road = corridor.directions["NB"]
        print(f"{ts:%H:%M} congested {congested}\n      {road.state}, {road.travel_min:.1f} min "
              f"(delay {road.delay_min:.1f}) {corridor.queues_of('NB')}")
        for e in events:
            print("      EVENT", e)
