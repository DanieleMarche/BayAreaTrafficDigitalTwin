"""
dash.py — Streamlit dashboard of the US-101 digital twin.

Reads from InfluxDB the states written by stream/rep_consumer.py (tables in twin/influx_writer.py)
and redraws itself when the twin moves on. From the general to the detail:
    1. state of the two directions and weather
    2. map of the road, now or as forecast in 15 / 30 minutes, with the active queues
    3. queues and events
    4. how the congestion moved along the road in the last hours
    5. one sensor: state now, forecast states, speed history

Run it from the repo root: streamlit run visualization/dash.py
"""
import math
import os
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from influxdb_client_3 import InfluxDBClient3

# ---------------------------------------------------------
# 1. CONFIGURATION
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
SENSORS_CSV = ROOT / "data" / "processing" / "pems_bay_subset_us101_45_v2.csv"
FREE_FLOW_CSV = ROOT / "data" / "processing" / "free_flow_speeds.csv"

INFLUX_HOST = os.getenv("INFLUX_HOST", "http://localhost:8181")
INFLUX_DATABASE = os.getenv("INFLUX_DATABASE", "traffic_twin")
INFLUX_TOKEN = os.getenv("INFLUX_TOKEN", "none")

REFRESH_SECONDS = 2      # how often the page checks whether the twin has a newer state
HISTORY_HOURS = 6        # history shown in the charts
LOCAL_TZ = "America/Los_Angeles"

# Colours checked for colour blindness (the usual green/red pair is not distinguishable);
# every state also has its own symbol, so the colour is never the only clue.
# 'wash' is the colour of large areas: free flow stays in the background, congestion stands out.
STATES = {
    "FREE_FLOW": {"label": "Free flow", "colour": "#00b894", "wash": "#12352e", "symbol": "circle", "icon": ":green[●]"},
    "SLOW": {"label": "Slow", "colour": "#fbb315", "wash": "#fbb315", "symbol": "diamond", "icon": ":yellow[◆]"},
    "CONGESTED": {"label": "Congested", "colour": "#dc3c3d", "wash": "#dc3c3d", "symbol": "square", "icon": ":red[■]"},
    "UNKNOWN": {"label": "Unknown", "colour": "#8a8a8a", "wash": "#3a3a3a", "symbol": "circle-open", "icon": ":gray[○]"},
}
STATE_OF_CODE = ["UNKNOWN", "FREE_FLOW", "SLOW", "CONGESTED"]      # TRAFFIC_CODE in twin/states.py
SLOW_BELOW, CONGESTED_BELOW = 0.75, 0.50                           # same thresholds as twin/states.py
TRENDS = {"FORMED": "✳ Just formed", "GROWING": "↗ Growing", "STABLE": "→ Stable", "SHRINKING": "↘ Shrinking"}
DIRECTIONS = {"NB": ("Northbound", "San José → Sunnyvale"), "SB": ("Southbound", "Sunnyvale → San José")}

SURFACE, INK, MUTED, GRID = "#191919", "#efefef", "#9c9c9c", "#333333"
BLUE, ORANGE = "#338ced", "#e76624"      # observed speed, forecast speed


def state_label(state):
    """Icon + name, in Streamlit markdown."""
    s = STATES.get(state, STATES["UNKNOWN"])
    return f"{s['icon']} {s['label']}"


st.set_page_config(page_title="US-101 Digital Twin", page_icon="🚗", layout="wide",
                   initial_sidebar_state="collapsed")


# ---------------------------------------------------------
# 2. INFLUXDB
# ---------------------------------------------------------

@st.cache_resource
def get_influx_client():
    return InfluxDBClient3(host=INFLUX_HOST, token=INFLUX_TOKEN, database=INFLUX_DATABASE)


def query_influx(sql):
    """Run a SQL query. A table (or database) that does not exist yet gives an empty DataFrame."""
    try:
        df = get_influx_client().query(query=sql, language="sql").to_pandas()
    except Exception as error:
        if "not found" in str(error).lower():
            return pd.DataFrame()
        raise
    if "time" in df.columns:
        df["time"] = pd.to_datetime(df["time"], utc=True).dt.tz_convert(LOCAL_TZ)
    return df


@st.cache_data(ttl=60, max_entries=200, show_spinner=False)
def load(sql, version):
    """Cached query. 'version' (see twin_version) changes with the twin, so the data is never old."""
    return query_influx(sql)


def sql_string(value):
    """Escape a string before inserting it into a SQL string literal."""
    return str(value).replace("'", "''")


def load_runs():
    """Replay runs, the most recently started first (table written by the twin at every new replay)."""
    return query_influx("SELECT run_id, start, forecast_from, time FROM runs ORDER BY time DESC")


def twin_version(run_id):
    """Changes whenever there is something new to show: a new replay, or a newer state of this one."""
    runs = load_runs()
    newest_run = None if runs.empty else runs["run_id"].iloc[0]
    if run_id is None:
        return newest_run, None
    latest = query_influx(f"SELECT max(time) AS time FROM sensor_state WHERE run_id = '{sql_string(run_id)}'")
    return newest_run, None if latest.empty or pd.isna(latest["time"].iloc[0]) else latest["time"].iloc[0]


@st.fragment(run_every=REFRESH_SECONDS)
def redraw_when_twin_changes(run_id, shown_version):
    """Runs on its own every REFRESH_SECONDS; redraws the whole page only if there is new data."""
    try:
        changed = twin_version(run_id) != shown_version
    except Exception:
        return    # InfluxDB not reachable right now: try again at the next check
    if changed:
        st.rerun()


# ---------------------------------------------------------
# 3. THE ROAD (does not change during a replay)
# ---------------------------------------------------------

@st.cache_data
def load_road():
    """One row per sensor: position on the map (km), position along the road, stretch of road it stands for."""
    road = pd.read_csv(SENSORS_CSV).merge(pd.read_csv(FREE_FLOW_CSV), on="sensor_id")
    road["sensor_id"] = road["sensor_id"].astype(str)
    road = road.sort_values(["direction", "order_in_direction"]).reset_index(drop=True)

    # Local flat projection, in km
    lat0, lon0 = road["latitude"].mean(), road["longitude"].mean()
    road["x"] = (road["longitude"] - lon0) * 111.32 * math.cos(math.radians(lat0))
    road["y"] = (road["latitude"] - lat0) * 111.32

    # The two directions are a few metres apart: on a map of the whole road they would overlap.
    # Move each one to its right (where it really is), but further away.
    shift_km = 0.22
    for _, d in road.groupby("direction"):
        dx = d["x"].shift(-1).fillna(d["x"]) - d["x"].shift(1).fillna(d["x"])
        dy = d["y"].shift(-1).fillna(d["y"]) - d["y"].shift(1).fillna(d["y"])
        length = (dx ** 2 + dy ** 2) ** 0.5
        road.loc[d.index, "x"] += shift_km * dy / length
        road.loc[d.index, "y"] -= shift_km * dx / length
        # Same sections as twin/corridor.py: from halfway to the previous sensor to halfway to the next one
        km = d["position_km"]
        road.loc[d.index, "start_km"] = ((km + km.shift(1)) / 2).fillna(km)
        road.loc[d.index, "end_km"] = ((km + km.shift(-1)) / 2).fillna(km)
    return road


def section_line(d, i):
    """Map coordinates of section i of one direction (d: its rows of load_road, in order)."""
    x, y = d["x"].tolist(), d["y"].tolist()
    before, after = max(i - 1, 0), min(i + 1, len(d) - 1)
    return ([(x[before] + x[i]) / 2, x[i], (x[i] + x[after]) / 2],
            [(y[before] + y[i]) / 2, y[i], (y[i] + y[after]) / 2])


# ---------------------------------------------------------
# 4. CHARTS
# ---------------------------------------------------------

def style(fig, height, **layout):
    fig.update_layout(height=height, template="plotly_dark", paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
                      font=dict(color=MUTED, size=12), margin=dict(l=12, r=12, t=12, b=12),
                      hoverlabel=dict(bgcolor="#2a2a2a", font=dict(color=INK)), **layout)
    return fig


def road_map(road, queues, selected, zoom):
    """road: load_road() + columns 'state' (the one to draw) and 'hover'. queues: the active ones, or empty."""
    fig = go.Figure()

    # Queues: a light band under the road, with a label on the outer side
    for q in queues.itertuples():
        d = road[road["direction"] == q.direction].reset_index(drop=True)
        covered = d.index[(d["start_km"] >= q.start_km - 1e-6) & (d["end_km"] <= q.end_km + 1e-6)]
        if covered.empty:
            continue
        lines = [section_line(d, i) for i in covered]
        fig.add_trace(go.Scatter(x=[v for x, _ in lines for v in x], y=[v for _, y in lines for v in y],
                                 mode="lines", line=dict(color="rgba(255,255,255,0.28)", width=24),
                                 hoverinfo="skip", showlegend=False))
        middle = d.loc[covered[len(covered) // 2]]
        fig.add_annotation(x=middle["x"], y=middle["y"], ax=0, ay=-48 if q.direction == "NB" else 48,
                           text=f"<b>{q.queue_id}</b> {q.km:.1f} km {TRENDS[q.state][0]}", showarrow=True,
                           arrowhead=0, arrowcolor=MUTED, font=dict(color=INK, size=13),
                           bgcolor="#2a2a2a", borderpad=4)

    # Road sections and sensors, coloured by state
    for state, s in STATES.items():
        xs, ys = [], []
        for _, d in road.groupby("direction"):
            d = d.reset_index(drop=True)
            for i in d.index[d["state"] == state]:
                x, y = section_line(d, i)
                xs += x + [None]
                ys += y + [None]
        if xs:
            fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=s["colour"], width=5),
                                     hoverinfo="skip", showlegend=False))
        here = road[road["state"] == state]
        fig.add_trace(go.Scatter(
            x=here["x"] if len(here) else [None], y=here["y"] if len(here) else [None],
            mode="markers", name=s["label"], showlegend=True,
            marker=dict(size=13, symbol=s["symbol"], color=s["colour"], line=dict(width=2, color=SURFACE if "open" not in s["symbol"] else s["colour"])),
            customdata=here["sensor_id"], hovertext=here["hover"], hoverinfo="text",
            selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1)),
        ))

    chosen = road[road["sensor_id"] == selected].iloc[0]
    fig.add_trace(go.Scatter(x=[chosen["x"]], y=[chosen["y"]], mode="markers", hoverinfo="skip", showlegend=False,
                             marker=dict(size=26, color="rgba(0,0,0,0)", line=dict(width=2, color=INK))))

    # Where the road goes, and the direction of travel
    for direction, (name, _) in DIRECTIONS.items():
        first = road[road["direction"] == direction].iloc[0]
        fig.add_annotation(x=first["x"], y=first["y"], text=f"{name} starts here", showarrow=True, arrowhead=0,
                           arrowcolor=MUTED, ax=20 if direction == "NB" else -40, ay=50,
                           font=dict(color=MUTED, size=12))

    if zoom:
        x_range, y_range = [chosen["x"] - 2.2, chosen["x"] + 2.2], [chosen["y"] - 1.1, chosen["y"] + 1.1]
    else:
        x_range = [road["x"].min() - 0.8, road["x"].max() + 0.8]
        y_range = [road["y"].min() - 0.9, road["y"].max() + 0.9]
    return style(fig, 500, hovermode="closest", clickmode="event+select", dragmode="pan",
                 xaxis=dict(visible=False, range=x_range),
                 yaxis=dict(visible=False, range=y_range, scaleanchor="x"),
                 legend=dict(orientation="h", x=0, y=1, yanchor="top", font=dict(color=INK), itemclick=False,
                             itemdoubleclick=False))


def space_time(road, history, direction):
    """State of every section (vertical) over time (horizontal): a queue is a red area, its slope is its speed."""
    d = road[road["direction"] == direction]
    codes = (history.pivot_table(index="sensor_id", columns="time", values="state_code", aggfunc="last")
             .reindex(d["sensor_id"]))
    times = codes.columns.tz_localize(None)      # local time, as text on the axis
    # Vertical axis: km from San José for both directions, so the two charts show the same places
    borders = d["start_km"].tolist() + [d["end_km"].iloc[-1]]
    if direction == "SB":
        borders = [borders[-1] - km for km in borders]
    names = codes.map(lambda c: "Unknown" if pd.isna(c) else STATES[STATE_OF_CODE[int(c)]]["label"])
    colours = [STATES[s]["wash"] for s in STATE_OF_CODE]
    fig = go.Figure(go.Heatmap(
        z=codes.fillna(0), x=times, y=borders, zmin=-0.5, zmax=3.5, showscale=False,
        colorscale=[[(i + k) / 4, c] for i, c in enumerate(colours) for k in (0, 1)],
        customdata=names, text=[[s] * len(times) for s in codes.index],
        hovertemplate="%{x|%H:%M} · sensor %{text}<br><b>%{customdata}</b><extra></extra>",
    ))
    return style(fig, 260, xaxis=dict(tickformat="%H:%M", showgrid=False),
                 yaxis=dict(title="km from San José", showgrid=False, zeroline=False))


def speed_chart(history, forecasts, free_flow):
    """Measured speed, and the speed the model had forecast 30 minutes earlier for the same moment."""
    fig = go.Figure()
    for ratio, text in ((SLOW_BELOW, "slow below"), (CONGESTED_BELOW, "congested below")):
        fig.add_hline(y=ratio * free_flow, line=dict(color=GRID, width=1),
                      annotation=dict(text=f"{text} {ratio * free_flow:.0f} mph", font=dict(color=MUTED, size=11)),
                      annotation_position="bottom left")
    if not forecasts.empty:
        fig.add_trace(go.Scatter(x=(forecasts["time"] + pd.Timedelta(minutes=30)).dt.tz_localize(None),
                                 y=forecasts["speed_30min"], mode="lines", name="Forecast 30 min earlier",
                                 line=dict(color=ORANGE, width=2), hovertemplate="%{y:.1f} mph"))
    fig.add_trace(go.Scatter(x=history["time"].dt.tz_localize(None), y=history["speed"], mode="lines",
                             name="Measured", line=dict(color=BLUE, width=2), hovertemplate="%{y:.1f} mph"))
    return style(fig, 300, hovermode="x unified", legend=dict(orientation="h", x=0, y=1.12, font=dict(color=INK)),
                 xaxis=dict(tickformat="%H:%M", showgrid=False),
                 yaxis=dict(title="mph", gridcolor="#262626", rangemode="tozero"))


# ---------------------------------------------------------
# 5. WHICH REPLAY, AND IS THERE SOMETHING NEW
# ---------------------------------------------------------

live_update = st.sidebar.toggle("Live update", value=True, help="Redraw the page when the twin state changes")

try:
    runs = load_runs()
except Exception as error:
    st.error(f"Could not query InfluxDB: {error}")
    st.info(f"Check that Docker Compose is running and InfluxDB is available at {INFLUX_HOST}.")
    st.stop()

if runs.empty:
    st.title("US-101 traffic digital twin")
    st.warning("No replay data yet: start stream/rep_consumer.py, then stream/producer.py.")
    if live_update:
        redraw_when_twin_changes(None, (None, None))
    st.stop()

runs = runs.set_index("run_id")
# The newest replay is first, so it is the one shown when a new replay starts
run_id = st.sidebar.selectbox(
    "Replay run", options=list(runs.index),
    format_func=lambda r: f"from {runs.loc[r, 'start'][:16].replace('T', ' ')} ({r[:8]})",
)
run_filter = f"run_id = '{sql_string(run_id)}'"

# Read before the data below: if the twin moves on meanwhile, the next check redraws the page
version = twin_version(run_id)
if live_update:
    redraw_when_twin_changes(run_id, version)
now = version[1]
if now is None:
    st.title("US-101 traffic digital twin")
    st.info("The replay is starting: no traffic reading yet.")
    st.stop()


# ---------------------------------------------------------
# 6. LOAD THE STATE OF THE TWIN
# ---------------------------------------------------------

since = (now - pd.Timedelta(hours=HISTORY_HOURS)).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
recent = f"{run_filter} AND time >= '{since}' ORDER BY time"

road = load_road()
sensor_history = load(f"SELECT time, sensor_id, state, state_code, speed FROM sensor_state WHERE {recent}", version)
forecast_history = load("SELECT time, sensor_id, speed_15min, state_15min, speed_30min, state_30min "
                        f"FROM forecast WHERE {recent}", version)
direction_history = load(f"SELECT * FROM direction_state WHERE {recent}", version)
queue_history = load(f"SELECT * FROM queue_state WHERE {recent}", version)
weather_history = load(f"SELECT * FROM weather_state WHERE {recent}", version)

# Sensors: latest state, and the forecast made from it (an older forecast is not shown as the current one)
road = road.merge(sensor_history.groupby("sensor_id").last()[["state", "speed"]], on="sensor_id", how="left")
if forecast_history.empty:
    forecasts_now = pd.DataFrame(columns=["sensor_id", "speed_15min", "state_15min", "speed_30min", "state_30min"])
else:
    forecasts_now = forecast_history[forecast_history["time"] == now].drop(columns="time")
road = road.merge(forecasts_now, on="sensor_id", how="left").rename(columns={"state": "state_now", "speed": "speed_now"})
for column in ("state_now", "state_15min", "state_30min"):
    road[column] = road[column].astype(object).where(road[column].notna(), "UNKNOWN")

# Directions and queues: the latest complete step. No queue row at that step = no queue
road_ts = None if direction_history.empty else direction_history["time"].max()
queues_now = pd.DataFrame() if queue_history.empty else queue_history[queue_history["time"] == road_ts]


# ---------------------------------------------------------
# 7. STATE OF THE ROAD
# ---------------------------------------------------------

title, clock = st.columns([3, 2], vertical_alignment="bottom")
title.title("US-101 traffic digital twin")
clock.markdown(f"### {now:%H:%M} · {now:%a} {now.day} {now:%B %Y}")
clock.caption("Simulated time in the Bay Area")

nb, sb, weather_column = st.columns([5, 5, 3])
for column, (direction, (name, places)) in zip((nb, sb), DIRECTIONS.items()):
    with column.container(border=True, height="stretch"):
        st.markdown(f"**{name}** · {places}")
        mine = direction_history[direction_history["direction"] == direction] if road_ts is not None else pd.DataFrame()
        if mine.empty:
            st.info("No direction state in this replay.")
            continue
        current = mine.iloc[-1]
        st.markdown(f"## {state_label(current['state'])}")
        travel, queue = st.columns(2)
        if pd.notna(current.get("travel_min")):
            delay = current["delay_min"]
            times = mine["travel_min"].dropna()
            varied = times.max() - times.min() >= 1      # a flat line would be drawn as if it went up and down
            travel.metric("Travel time", f"{current['travel_min']:.0f} min",
                          delta=f"{delay:.0f} min delay" if delay >= 0.5 else "no delay",
                          delta_color="inverse" if delay >= 0.5 else "off", delta_arrow="up" if delay >= 0.5 else "off",
                          chart_data=times.round(1) if varied else None, chart_type="area",
                          help=f"Time to drive the whole direction, compared with free flow. Chart: last {HISTORY_HOURS} hours")
        else:
            travel.metric("Travel time", "Unknown")
        n = int(current["n_queues"])
        queue.metric("Queues", f"{current['queue_km']:.1f} km" if n else "None",
                     delta=f"{n} active" if n else None, delta_color="off", delta_arrow="off")
        counts = road.loc[road["direction"] == direction, "state_now"].value_counts()
        queue.caption("Sensors  \n" + "  \n".join(f"{state_label(s)}: {counts[s]}" for s in STATES if s in counts))

with weather_column.container(border=True, height="stretch"):
    st.markdown("**Weather** · SJC airport")
    if weather_history.empty:
        st.info("No observation yet.")
    else:
        w = weather_history.iloc[-1]
        if w["rain_state"] in ("RAIN", "HEAVY_RAIN"):
            icon = "🌧️"
        elif w["visibility_state"] in ("REDUCED", "POOR"):
            icon = "🌫️"
        elif w["condition"] == "GOOD":
            icon = "☀️" if 6 <= now.hour < 20 else "🌙"
        else:
            icon = "❔"
        st.markdown(f"## {icon} {w['condition'].capitalize()}")
        rain = w["rain_state"].replace("_", " ").capitalize()
        st.markdown(f"Rain: **{rain}**" + (f" ({w['rain_mm']:.1f} mm/h)" if w["rain_mm"] > 0 else ""))
        visibility = w.get("visibility_miles")
        st.markdown(f"Visibility: **{w['visibility_state'].capitalize()}**"
                    + (f" ({visibility:.1f} miles)" if pd.notna(visibility) else ""))
        st.caption(f"Observed at {w['time']:%H:%M}")


# ---------------------------------------------------------
# 8. MAP
# ---------------------------------------------------------

def pick_sensor():
    """A click on the map selects the sensor in the rest of the page too."""
    points = st.session_state["road_map"].selection.points
    if points and points[-1].get("customdata"):
        picked = points[-1]["customdata"]
        st.session_state["sensor"] = picked[0] if isinstance(picked, (list, tuple)) else picked


st.session_state.setdefault("sensor", road["sensor_id"].iloc[0])

st.subheader("The road")
horizon_column, zoom_column = st.columns([3, 1], vertical_alignment="center")
horizon = horizon_column.segmented_control(
    "Show", ["now", "15min", "30min"], default="now", required=True, label_visibility="collapsed",
    format_func={"now": "Now", "15min": "Forecast +15 min", "30min": "Forecast +30 min"}.get)
zoom = zoom_column.toggle("Zoom on selected sensor")

if horizon == "now":
    st.caption("Click a sensor to see its details below. The light bands are the active queues. "
               "The two directions are drawn further apart than they are.")
elif forecasts_now.empty:
    st.info("No forecast for this moment. The model needs 30 minutes of readings, and makes no forecasts "
            f"before {runs.loc[run_id, 'forecast_from'][:10]}: it was trained on the data up to that day.")
else:
    due = now + pd.Timedelta(minutes=int(horizon[:2]))
    st.caption(f"State each sensor is expected to have at {due:%H:%M}, from the speed forecast by the ML model. "
               "Queues are shown only for now.")


def hover_line(when, state, speed):
    return f"<br>{when}: {STATES[state]['label']}" + (f", {speed:.0f} mph" if pd.notna(speed) else "")


road["state"] = road[f"state_{horizon}"]
road["hover"] = [
    f"<b>Sensor {r.sensor_id}</b> · {DIRECTIONS[r.direction][0]}, km {r.position_km:.1f}"
    + hover_line("Now", r.state_now, r.speed_now)
    + ("" if forecasts_now.empty else hover_line("+15 min", r.state_15min, r.speed_15min)
       + hover_line("+30 min", r.state_30min, r.speed_30min))
    for r in road.itertuples()]
st.plotly_chart(
    road_map(road, queues_now if horizon == "now" else pd.DataFrame(), st.session_state["sensor"], zoom),
    key="road_map", on_select=pick_sensor, selection_mode="points", theme=None,
    config={"displayModeBar": False, "scrollZoom": True})


# ---------------------------------------------------------
# 9. QUEUES AND EVENTS
# ---------------------------------------------------------

queues_column, events_column = st.columns(2)

with queues_column:
    st.subheader("Active queues")
    if queues_now.empty:
        st.markdown("No queues at the moment.")
        st.caption("A queue is two or more congested sensors in a row.")
    else:
        st.dataframe(
            pd.DataFrame({
                "Queue": queues_now["queue_id"],
                "Length": queues_now["km"].map("{:.1f} km".format),
                "Trend": queues_now["state"].map(TRENDS),
                "Tail sensor": queues_now["tail_sensor"],
                "Head sensor": queues_now["head_sensor"],
                "Active for": queues_now["age_min"].map("{:.0f} min".format),
            }).sort_values("Queue"), hide_index=True)
        st.caption("Tail: where drivers meet the queue. Head: where traffic speeds up again. "
                   "Trend: change of length in the last 15 minutes.")

with events_column:
    st.subheader("Events")
    kinds = st.pills("Events", ["direction", "queue", "weather", "sensor"], selection_mode="multi",
                     default=["direction", "queue", "weather"], format_func=str.capitalize,
                     label_visibility="collapsed")
    kind_list = ", ".join(f"'{k}'" for k in kinds) or "''"
    events = load(f"SELECT time, kind, text FROM events WHERE {run_filter} AND kind IN ({kind_list}) "
                  "ORDER BY time DESC LIMIT 50", version)
    if events.empty:
        st.markdown("No events of this kind yet.")
    else:
        text = events["text"].str.replace("->", "→")
        for state, s in STATES.items():
            text = text.str.replace(state, s["label"])
        st.dataframe(pd.DataFrame({"Time": events["time"].dt.strftime("%a %H:%M"),
                                   "Event": text.str[0].str.upper() + text.str[1:]}),
                     hide_index=True, height=250,
                     column_config={"Time": st.column_config.TextColumn(width="small"),
                                    "Event": st.column_config.TextColumn(width="large")})


# ---------------------------------------------------------
# 10. HOW THE CONGESTION MOVED
# ---------------------------------------------------------

st.subheader(f"Last {HISTORY_HOURS} hours along the road")
st.caption("Each row is a stretch of road, each column a 5-minute step: "
           + " · ".join(state_label(s) for s in STATES) + ". Northbound traffic moves up, southbound traffic moves down.")
for column, (direction, (name, places)) in zip(st.columns(2), DIRECTIONS.items()):
    column.markdown(f"**{name}** · {places}")
    column.plotly_chart(space_time(road, sensor_history, direction), key=f"space_time_{direction}", theme=None,
                        config={"displayModeBar": False})


# ---------------------------------------------------------
# 11. ONE SENSOR
# ---------------------------------------------------------

st.subheader("Sensor details")
place = road.set_index("sensor_id")
sensor = st.selectbox("Sensor", list(place.index), key="sensor",
                      format_func=lambda s: f"{s} · {DIRECTIONS[place.loc[s, 'direction']][0]}, "
                                            f"km {place.loc[s, 'position_km']:.1f}")
row = place.loc[sensor]

for column, (when, label) in zip(st.columns(3), (("now", "Now"), ("15min", "Forecast in 15 min"),
                                                 ("30min", "Forecast in 30 min"))):
    with column.container(border=True):
        st.caption(label)
        available = when == "now" or not forecasts_now.empty
        st.markdown(f"### {state_label(row[f'state_{when}'])}" if available else "### Not available")
        if pd.notna(row[f"speed_{when}"]):
            st.markdown(f"{row[f'speed_{when}']:.0f} mph, {row[f'speed_{when}'] / row['free_flow_mph']:.0%} of free flow")

one_sensor = sensor_history[sensor_history["sensor_id"] == sensor]
one_forecast = (forecast_history[forecast_history["sensor_id"] == sensor]
                if not forecast_history.empty else forecast_history)
st.plotly_chart(speed_chart(one_sensor, one_forecast, row["free_flow_mph"]), key="speed", theme=None,
                config={"displayModeBar": False})

with st.expander("All sensors"):
    table = road[["sensor_id", "direction", "position_km", "speed_now"]].copy()
    for when in ("now", "15min", "30min"):
        table[f"state_{when}"] = road[f"state_{when}"].map(lambda s: STATES[s]["label"])
    st.dataframe(table, hide_index=True, column_config={
        "sensor_id": "Sensor", "direction": "Direction",
        "position_km": st.column_config.NumberColumn("Km", format="%.1f"),
        "speed_now": st.column_config.NumberColumn("Speed (mph)", format="%.1f"),
        "state_now": "State now", "state_15min": "Forecast +15 min", "state_30min": "Forecast +30 min"})

st.caption(f"Source: InfluxDB, database {INFLUX_DATABASE} · replay run {run_id}")
