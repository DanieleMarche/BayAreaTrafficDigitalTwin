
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

SENSORS_CSV = (
    ROOT / "data" / "processing" / "pems_bay_subset_us101_45_v2.csv"
)

INFLUX_HOST = os.getenv("INFLUX_HOST", "http://localhost:8181")
INFLUX_DATABASE = os.getenv("INFLUX_DATABASE", "traffic_twin")
INFLUX_TOKEN = os.getenv("INFLUX_TOKEN", "none")


# ---------------------------------------------------------
# 2. STREAMLIT PAGE
# ---------------------------------------------------------

st.set_page_config(
    page_title="US-101 Digital Twin",
    page_icon="🚗",
    layout="wide",
)

st.title("🚗 US-101 Traffic Digital Twin")
st.caption("45-sensor corridor | Bay Area | PEMS-BAY")

# Refresh button. This reruns the dashboard and queries InfluxDB again.
if st.button("Refresh data"):
    st.rerun()


# ---------------------------------------------------------
# 3. CONNECT TO INFLUXDB
# ---------------------------------------------------------

@st.cache_resource
def get_influx_client():
    return InfluxDBClient3(
        host=INFLUX_HOST,
        token=INFLUX_TOKEN,
        database=INFLUX_DATABASE,
    )


def query_influx(sql):
    """Run an InfluxDB SQL query and return a pandas DataFrame."""
    client = get_influx_client()
    result = client.query(query=sql, language="sql")

    if isinstance(result, pd.DataFrame):
        return result

    if hasattr(result, "to_pandas"):
        return result.to_pandas()

    return pd.DataFrame(result)


def sql_string(value):
    """Escape a string before inserting it into a SQL string literal."""
    return str(value).replace("'", "''")


# ---------------------------------------------------------
# 4. LOAD SENSOR METADATA
# ---------------------------------------------------------

@st.cache_data
def load_sensor_metadata():
    if not SENSORS_CSV.exists():
        raise FileNotFoundError(
            f"Could not find sensor CSV: {SENSORS_CSV}"
        )

    sensors = pd.read_csv(SENSORS_CSV)

    required = {
        "sensor_id",
        "latitude",
        "longitude",
        "direction",
        "order_in_direction",
        "next_sensor",
    }

    missing = required - set(sensors.columns)

    if missing:
        raise ValueError(
            f"Sensor CSV is missing these columns: {sorted(missing)}"
        )

    sensors["sensor_id"] = sensors["sensor_id"].astype(str)
    sensors["next_sensor"] = sensors["next_sensor"].fillna("").astype(str)

    return sensors


try:
    sensor_metadata = load_sensor_metadata()
except Exception as error:
    st.error(f"Could not load sensor metadata: {error}")
    st.stop()


# ---------------------------------------------------------
# 5. FIND AVAILABLE REPLAY RUNS
# ---------------------------------------------------------

try:
    runs_df = query_influx(
        "SELECT DISTINCT run_id FROM sensor_state"
    )

    if runs_df.empty or "run_id" not in runs_df.columns:
        st.warning(
            "No replay data found in InfluxDB yet. "
            "Start your consumer and producer, then refresh."
        )
        st.stop()

    run_ids = (
        runs_df["run_id"]
        .dropna()
        .astype(str)
        .drop_duplicates()
        .tolist()
    )

    run_ids.sort(reverse=True)

except Exception as error:
    st.error(f"Could not query InfluxDB: {error}")
    st.info(
        "Check that Docker Compose is running and InfluxDB is "
        "available at http://localhost:8181."
    )
    st.stop()


selected_run = st.sidebar.selectbox(
    "Replay run",
    options=run_ids,
)

run_sql = sql_string(selected_run)


# ---------------------------------------------------------
# 6. LOAD THE LATEST SENSOR STATES
# ---------------------------------------------------------

@st.cache_data(ttl=5)
def load_latest_states(run_id):
    run = sql_string(run_id)

    df = query_influx(
        f"""
        SELECT time, sensor_id, state, speed
        FROM sensor_state
        WHERE run_id = '{run}'
        ORDER BY time DESC
        LIMIT 5000
        """
    )

    if df.empty:
        return df

    df["sensor_id"] = df["sensor_id"].astype(str)
    df["time"] = pd.to_datetime(df["time"], utc=True, errors="coerce")

    # The query is newest-first. Keep the latest row per sensor.
    df = (
        df.sort_values("time", ascending=False)
        .drop_duplicates(subset=["sensor_id"])
    )

    return df


try:
    latest_states = load_latest_states(selected_run)
except Exception as error:
    st.error(f"Could not load sensor states: {error}")
    st.stop()


# ---------------------------------------------------------
# 7. LOAD FORECASTS
# ---------------------------------------------------------

@st.cache_data(ttl=5)
def load_forecasts(run_id):
    run = sql_string(run_id)

    df = query_influx(
        f"""
        SELECT time, sensor_id,
               speed_15min, state_15min,
               speed_30min, state_30min
        FROM forecast
        WHERE run_id = '{run}'
        ORDER BY time DESC
        LIMIT 5000
        """
    )

    if df.empty:
        return df

    df["sensor_id"] = df["sensor_id"].astype(str)
    df["time"] = pd.to_datetime(df["time"], utc=True, errors="coerce")

    return (
        df.sort_values("time", ascending=False)
        .drop_duplicates(subset=["sensor_id"])
    )


try:
    forecasts = load_forecasts(selected_run)
except Exception:
    # Forecasts might not exist yet if the replay has not produced
    # enough historical observations for the model.
    forecasts = pd.DataFrame()


# ---------------------------------------------------------
# 8. LOAD WEATHER
# ---------------------------------------------------------

@st.cache_data(ttl=5)
def load_weather(run_id):
    run = sql_string(run_id)

    return query_influx(
        f"""
        SELECT time, station, condition,
               rain_state, rain_mm,
               visibility_state, visibility_miles
        FROM weather_state
        WHERE run_id = '{run}'
        ORDER BY time DESC
        LIMIT 100
        """
    )


try:
    weather_df = load_weather(selected_run)
except Exception:
    weather_df = pd.DataFrame()


# ---------------------------------------------------------
# 9. LOAD RECENT EVENTS
# ---------------------------------------------------------

@st.cache_data(ttl=5)
def load_events(run_id):
    run = sql_string(run_id)

    return query_influx(
        f"""
        SELECT time, kind, source, text
        FROM events
        WHERE run_id = '{run}'
        ORDER BY time DESC
        LIMIT 30
        """
    )


try:
    events_df = load_events(selected_run)
except Exception:
    events_df = pd.DataFrame()


# ---------------------------------------------------------
# 10. TOP-LEVEL METRICS
# ---------------------------------------------------------

state_counts = {}

if not latest_states.empty:
    state_counts = (
        latest_states["state"]
        .fillna("UNKNOWN")
        .value_counts()
        .to_dict()
    )

free_flow = state_counts.get("FREE_FLOW", 0)
slow = state_counts.get("SLOW", 0)
congested = state_counts.get("CONGESTED", 0)
unknown = state_counts.get("UNKNOWN", 0)

col1, col2, col3, col4, col5 = st.columns(5)

col1.metric("Sensors", len(sensor_metadata))
col2.metric("Free flow", free_flow)
col3.metric("Slow", slow)
col4.metric("Congested", congested)
col5.metric("Unknown", unknown)

st.divider()


# ---------------------------------------------------------
# 11. BUILD THE DIRECTED CORRIDOR GRAPH
# ---------------------------------------------------------

def normalise_sensor_id(value):
    """Make numeric IDs such as 402359.0 match integer IDs such as 402359."""
    if pd.isna(value):
        return ""
    text = str(value).strip()
    try:
        number = float(text)
        if number.is_integer():
            return str(int(number))
    except (TypeError, ValueError):
        pass
    return text


def build_corridor_map(metadata, latest, selected_sensor=None):
    """Draw NB and SB together in one geographic map-like panel."""
    import math

    graph_data = metadata.copy()
    graph_data["sensor_id"] = graph_data["sensor_id"].map(normalise_sensor_id)
    graph_data["next_sensor"] = graph_data["next_sensor"].map(normalise_sensor_id)

    if not latest.empty:
        latest = latest.copy()
        latest["sensor_id"] = latest["sensor_id"].map(normalise_sensor_id)
        graph_data = graph_data.merge(
            latest[["sensor_id", "state", "speed", "time"]],
            on="sensor_id", how="left",
        )
    else:
        graph_data["state"] = "UNKNOWN"
        graph_data["speed"] = None
        graph_data["time"] = None

    graph_data["state"] = graph_data["state"].fillna("UNKNOWN")
    graph_data["direction"] = graph_data["direction"].astype(str).str.upper()

    # Local equirectangular projection preserves the actual relative positions
    # of the two carriageways. No artificial NB/SB separation is introduced.
    ref_lat = graph_data["latitude"].mean()
    ref_lon = graph_data["longitude"].mean()
    graph_data["x"] = (graph_data["longitude"] - ref_lon) * 111.32 * abs(
        math.cos(math.radians(ref_lat))
    )
    # Slight vertical exaggeration makes the parallel carriageways easier to
    # distinguish on a presentation screen. Both directions remain in one map.
    graph_data["y"] = (graph_data["latitude"] - ref_lat) * 111.32 * 1.65

    lookup = graph_data.set_index("sensor_id").to_dict("index")
    fig = go.Figure()
    direction_style = {
        "NB": {"label": "Northbound", "road": "#526579", "edge": "#93a4b8"},
        "SB": {"label": "Southbound", "road": "#46566b", "edge": "#7f91a8"},
    }
    arrow_annotations = []
    link_counts = {"NB": 0, "SB": 0}

    # Separate traces per direction keep each carriageway visually legible,
    # while both remain in the same geographic coordinate system and panel.
    for direction in ("NB", "SB"):
        subset = graph_data[graph_data["direction"] == direction]
        edge_x, edge_y = [], []
        for _, sensor in subset.iterrows():
            source_id, target_id = sensor["sensor_id"], sensor["next_sensor"]
            if not target_id or target_id not in lookup:
                continue
            target = lookup[target_id]
            # Never connect a northbound sensor to a southbound sensor.
            if str(target.get("direction", "")).upper() != direction:
                continue
            source = lookup[source_id]
            x0, y0, x1, y1 = source["x"], source["y"], target["x"], target["y"]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])
            link_counts[direction] += 1
            dx, dy = x1 - x0, y1 - y0
            arrow_annotations.append(dict(
                x=x0 + 0.62 * dx, y=y0 + 0.62 * dy,
                ax=x0 + 0.38 * dx, ay=y0 + 0.38 * dy,
                xref="x", yref="y", axref="x", ayref="y",
                showarrow=True, arrowhead=2, arrowsize=1.0,
                arrowwidth=1.8, arrowcolor="#f8fafc",
            ))

        # A broad shoulder and narrower asphalt stroke create a road ribbon.
        if edge_x:
            fig.add_trace(go.Scatter(
                x=edge_x, y=edge_y, mode="lines",
                line=dict(color="#111827", width=27),
                hoverinfo="skip", showlegend=False,
            ))
            fig.add_trace(go.Scatter(
                x=edge_x, y=edge_y, mode="lines",
                line=dict(color=direction_style[direction]["road"], width=19),
                hoverinfo="skip", showlegend=False,
            ))
            fig.add_trace(go.Scatter(
                x=edge_x, y=edge_y, mode="lines",
                line=dict(color=direction_style[direction]["edge"], width=1.2, dash="dash"),
                hoverinfo="skip", showlegend=False,
            ))

    state_colours = {
        "FREE_FLOW": "#35c98a", "SLOW": "#f5bd4f",
        "CONGESTED": "#f06464", "UNKNOWN": "#8993a4",
    }
    graph_data["colour"] = graph_data["state"].map(state_colours).fillna(state_colours["UNKNOWN"])
    graph_data["speed_label"] = graph_data["speed"].apply(
        lambda v: f"{v:.1f} mph" if pd.notna(v) else "No speed"
    )
    graph_data["hover"] = (
        "Sensor " + graph_data["sensor_id"]
        + "<br>Direction: " + graph_data["direction"]
        + "<br>Order: " + graph_data["order_in_direction"].astype(str)
        + "<br>State: " + graph_data["state"]
        + "<br>Speed: " + graph_data["speed_label"]
    )

    for direction in ("NB", "SB"):
        nodes = graph_data[graph_data["direction"] == direction]
        fig.add_trace(go.Scatter(
            x=nodes["x"], y=nodes["y"], mode="markers+text",
            text=nodes["sensor_id"], textposition="top center",
            textfont=dict(size=10, color="#f3f4f6"),
            marker=dict(size=17, color=nodes["colour"],
                        line=dict(width=2, color="#ffffff")),
            hovertext=nodes["hover"], hoverinfo="text",
            customdata=nodes["sensor_id"],
            name=direction_style[direction]["label"],
        ))

    for state, colour in state_colours.items():
        fig.add_trace(go.Scatter(
            x=[None], y=[None], mode="markers", name=state.replace("_", " "),
            marker=dict(size=10, color=colour), hoverinfo="skip",
        ))

    # Selected sensor gets a prominent halo so it is immediately findable
    # during a presentation, without changing its underlying traffic-state colour.
    if selected_sensor is not None:
        selected_id = normalise_sensor_id(selected_sensor)
        selected_rows = graph_data[graph_data["sensor_id"] == selected_id]
        if not selected_rows.empty:
            chosen = selected_rows.iloc[0]
            # Soft halo and a small centre dot: highlights the detector
            # without adding a technical-looking text label.
            fig.add_trace(go.Scatter(
                x=[chosen["x"]], y=[chosen["y"]],
                mode="markers",
                marker=dict(
                    size=36,
                    color="rgba(103,232,249,0.12)",
                    line=dict(width=2, color="#67e8f9"),
                    symbol="circle",
                ),
                hoverinfo="skip",
                showlegend=False,
            ))
            fig.add_trace(go.Scatter(
                x=[chosen["x"]], y=[chosen["y"]],
                mode="markers",
                marker=dict(
                    size=7, color="#ffffff",
                    line=dict(width=1, color="#0b1220"),
                ),
                hoverinfo="skip",
                showlegend=False,
            ))

    # Keep the whole corridor as the default view. On selection, zoom to a
    # local window based on nearby detector spacing, not corridor-wide span.
    x_span = max(float(graph_data["x"].max() - graph_data["x"].min()), 0.05)
    y_span = max(float(graph_data["y"].max() - graph_data["y"].min()), 0.05)
    x_pad, y_pad = x_span * 0.05, y_span * 0.18
    x_min, x_max = graph_data["x"].min() - x_pad, graph_data["x"].max() + x_pad
    y_min, y_max = graph_data["y"].min() - y_pad, graph_data["y"].max() + y_pad

    if selected_sensor is not None:
        selected_rows = graph_data[
            graph_data["sensor_id"] == normalise_sensor_id(selected_sensor)
        ]
        if not selected_rows.empty:
            chosen = selected_rows.iloc[0]
            distances = ((graph_data["x"] - chosen["x"]) ** 2
                         + (graph_data["y"] - chosen["y"]) ** 2) ** 0.5
            distances = distances[distances > 1e-6]
            local_spacing = (
                float(distances.nsmallest(min(4, len(distances))).median())
                if not distances.empty else 0.15
            )
            x_pad = max(local_spacing * 3.2, 0.12)
            y_pad = max(local_spacing * 3.0, y_span * 0.12, 0.10)
            x_min, x_max = chosen["x"] - x_pad, chosen["x"] + x_pad
            y_min, y_max = chosen["y"] - y_pad, chosen["y"] + y_pad
    fig.update_layout(
        title=dict(text=(
            f"US-101 · Northbound {link_counts['NB']} links · "
            f"Southbound {link_counts['SB']} links"
        )),
        height=650, template="plotly_dark",
        paper_bgcolor="#0b1220", plot_bgcolor="#0b1220",
        xaxis=dict(visible=False, showgrid=False, zeroline=False,
                   range=[x_min, x_max]),
        yaxis=dict(visible=False, showgrid=False, zeroline=False,
                   scaleanchor="x", scaleratio=1,
                   range=[y_min, y_max]),
        legend=dict(orientation="h", y=-0.08, x=0.0, font=dict(size=10)),
        margin=dict(l=12, r=12, t=55, b=55),
        annotations=arrow_annotations, hovermode="closest",
        # Streamlit's on_select handler listens for Plotly point selections.
        # Explicitly enable selection on a single click; Plotly otherwise
        # defaults to ordinary click events only.
        clickmode="event+select",
        uirevision=f"sensor-focus-{normalise_sensor_id(selected_sensor)}",
    )
    return fig, graph_data


st.divider()
st.subheader("Corridor weather")
st.caption(
    "The SJC weather station provides one shared weather feed for this replay, "
    "so the same conditions apply across the displayed corridor."
)

# Display the event-time currently represented by the stored twin state.
simulated_time_utc = None
if not latest_states.empty and latest_states["time"].notna().any():
    simulated_time_utc = latest_states["time"].max()
    simulated_time_local = simulated_time_utc.tz_convert("America/Los_Angeles")
    simulated_time_label = simulated_time_local.strftime("%A, %d %B %Y · %H:%M %Z")
else:
    simulated_time_label = "Waiting for replay data"

st.markdown(f"**Simulated traffic time:** {simulated_time_label}")

# Keep weather in event-time sync with the traffic replay. Influx stores UTC;
# select the newest weather observation at or before the simulated traffic time.
weather_at_simulated_time = pd.DataFrame()
if simulated_time_utc is not None and not weather_df.empty and "time" in weather_df.columns:
    weather_df = weather_df.copy()
    weather_df["time"] = pd.to_datetime(
        weather_df["time"], utc=True, errors="coerce"
    )
    weather_at_simulated_time = (
        weather_df[
            weather_df["time"].notna()
            & (weather_df["time"] <= simulated_time_utc)
        ]
        .sort_values("time", ascending=False)
    )

def weather_visual(condition, rain_state, rain_mm, visibility_state, visibility_miles):
    condition_text = str(condition).upper() if pd.notna(condition) else "UNKNOWN"
    rain_text = str(rain_state).upper() if pd.notna(rain_state) else ""
    visibility_text = str(visibility_state).upper() if pd.notna(visibility_state) else ""

    raining = (
        (pd.notna(rain_mm) and float(rain_mm) > 0)
        or "RAIN" in rain_text
    )
    poor_visibility = (
        "ADVERSE" in condition_text or "SEVERE" in condition_text
        or "LOW" in visibility_text or "POOR" in visibility_text
        or (pd.notna(visibility_miles) and float(visibility_miles) < 3.0)
    )

    if raining:
        return "🌧️", "Rain", "Rain is being reported at the weather station."
    if poor_visibility:
        return "🌫️", "Poor conditions", "Visibility or overall weather conditions are adverse."
    if "GOOD" in condition_text:
        return "☀️", "Clear conditions", "No adverse weather condition is currently indicated."
    if "UNKNOWN" in condition_text:
        return "🌥️", "Conditions unknown", "The weather state is not yet established."
    return "☁️", "Cloudy / adverse", "The station reports conditions that are not classified as clear."


if not weather_at_simulated_time.empty:
    weather = weather_at_simulated_time.iloc[0]
    rain = weather.get("rain_mm")
    visibility = weather.get("visibility_miles")
    icon, weather_label, weather_description = weather_visual(
        weather.get("condition"),
        weather.get("rain_state"),
        rain,
        weather.get("visibility_state"),
        visibility,
    )

    weather_icon_col, weather_info_col, weather_metrics_col = st.columns([1, 2, 3])
    with weather_icon_col:
        st.markdown(
            f"<div style='font-size:64px;text-align:center;padding:8px'>{icon}</div>",
            unsafe_allow_html=True,
        )
    with weather_info_col:
        st.markdown(f"### {weather_label}")
        st.caption(weather_description)
        st.caption(f"Station: {weather.get('station', 'SJC')}")
    with weather_metrics_col:
        w1, w2 = st.columns(2)
        w1.metric(
            "Rainfall",
            f"{float(rain):.2f} mm" if pd.notna(rain) else "Unknown",
        )
        w2.metric(
            "Visibility",
            f"{float(visibility):.1f} miles" if pd.notna(visibility) else "Unknown",
        )
    weather_time_local = weather["time"].tz_convert("America/Los_Angeles")
    weather_time_label = weather_time_local.strftime("%A, %d %B %Y · %H:%M %Z")
    st.caption(f"Weather observation: {weather_time_label}")
elif not weather_df.empty and simulated_time_utc is not None:
    st.info("No weather observation is available at or before the current simulated traffic time.")
else:
    st.info("No weather observations stored for this run yet.")

st.subheader("US-101 traffic map")
st.caption(
    "Both directions share one geographic view. Each road follows its own "
    "next_sensor links; the sensor coordinates determine how close the "
    "northbound and southbound carriageways appear."
)

sensor_options = (
    sensor_metadata.sort_values(
        ["direction", "order_in_direction"]
    )["sensor_id"]
    .tolist()
)

# Keep the selected sensor in session state so either the dropdown or a map
# click can control the same selection.
if "map_selected_sensor" not in st.session_state:
    st.session_state["map_selected_sensor"] = sensor_options[0]

selected_sensor = st.session_state["map_selected_sensor"]

graph_fig, graph_data = build_corridor_map(
    sensor_metadata, latest_states, selected_sensor=selected_sensor
)

if "map_render_revision" not in st.session_state:
    st.session_state["map_render_revision"] = 0

map_event = st.plotly_chart(
    graph_fig,
    use_container_width=True,
    config={"scrollZoom": True},
    key=f"corridor_map_{st.session_state['map_render_revision']}",
    on_select="rerun",
    selection_mode="points",
)

# Plotly's selection object can retain the previous click across reruns.
# Read the newly selected point, update the shared sensor value, then bump
# the chart key to clear that old selection before the next interaction.
try:
    clicked_points = map_event.selection.points
    if clicked_points:
        point = clicked_points[-1]
        raw_sensor = point.get("customdata")
        if isinstance(raw_sensor, (list, tuple)):
            raw_sensor = raw_sensor[0] if raw_sensor else None

        clicked_sensor = normalise_sensor_id(raw_sensor)

        # Fallback for Streamlit/Plotly versions that omit customdata in the
        # selection payload: node traces are the two sensor marker traces.
        if not clicked_sensor or clicked_sensor == "None":
            curve_number = point.get("curve_number")
            point_index = point.get("point_index")
            if curve_number in (6, 7) and point_index is not None:
                direction = "NB" if curve_number == 6 else "SB"
                direction_nodes = (
                    sensor_metadata[
                        sensor_metadata["direction"].astype(str).str.upper() == direction
                    ]
                    .sort_values("order_in_direction")
                )
                if 0 <= int(point_index) < len(direction_nodes):
                    clicked_sensor = normalise_sensor_id(
                        direction_nodes.iloc[int(point_index)]["sensor_id"]
                    )

        if clicked_sensor in set(sensor_options):
            if clicked_sensor != st.session_state["map_selected_sensor"]:
                st.session_state["map_selected_sensor"] = clicked_sensor
            st.session_state["map_render_revision"] += 1
            st.rerun()
except (AttributeError, TypeError, KeyError, ValueError):
    pass

st.markdown("#### Find a sensor")
selected_sensor = st.selectbox(
    "Find sensor",
    sensor_options,
    key="map_selected_sensor",
)


# ---------------------------------------------------------
# 12. SENSOR DETAILS
# ---------------------------------------------------------

st.divider()
st.subheader("Sensor explorer")

sensor_row = sensor_metadata[
    sensor_metadata["sensor_id"] == selected_sensor
].iloc[0]

sensor_state = latest_states[
    latest_states["sensor_id"] == selected_sensor
] if not latest_states.empty else pd.DataFrame()

sensor_forecast = forecasts[
    forecasts["sensor_id"] == selected_sensor
] if not forecasts.empty else pd.DataFrame()

a, b, c = st.columns(3)

a.metric("Sensor", selected_sensor)
b.metric("Direction", sensor_row["direction"])

if not sensor_state.empty:
    current = sensor_state.iloc[0]
    state_value = current.get("state", "UNKNOWN")
    speed_value = current.get("speed")

    c.metric("Current state", str(state_value))

    if pd.notna(speed_value):
        st.metric("Latest speed", f"{float(speed_value):.1f} mph")

    st.caption(f"Latest observation: {current.get('time')}")
else:
    st.info("No traffic state has been stored for this sensor yet.")


# ---------------------------------------------------------
# 13. ML FORECAST
# ---------------------------------------------------------

st.markdown("#### ML forecast")

if not sensor_forecast.empty:
    forecast = sensor_forecast.iloc[0]

    f1, f2 = st.columns(2)

    speed_15 = forecast.get("speed_15min")
    speed_30 = forecast.get("speed_30min")

    f1.metric(
        "15-minute forecast",
        (
            f"{float(speed_15):.1f} mph"
            if pd.notna(speed_15)
            else "Not available"
        ),
    )

    f2.metric(
        "30-minute forecast",
        (
            f"{float(speed_30):.1f} mph"
            if pd.notna(speed_30)
            else "Not available"
        ),
    )

    st.caption(
        "These are the speed-only forecasts currently written "
        "to InfluxDB by rep_consumer.py."
    )
else:
    st.info(
        "No forecast stored for this sensor yet. "
        "The model may need more observations before forecasting."
    )


# ---------------------------------------------------------
# 14. WEATHER PANEL
# ---------------------------------------------------------

# ---------------------------------------------------------
# 15. SENSOR SPEED HISTORY
# ---------------------------------------------------------

@st.cache_data(ttl=5)
def load_sensor_history(run_id, sensor_id):
    run = sql_string(run_id)
    sensor = sql_string(sensor_id)

    df = query_influx(
        f"""
        SELECT time, speed, state
        FROM sensor_state
        WHERE run_id = '{run}'
          AND sensor_id = '{sensor}'
        ORDER BY time DESC
        LIMIT 1000
        """
    )

    if not df.empty:
        df["time"] = pd.to_datetime(
            df["time"], utc=True, errors="coerce"
        )
        df = df.sort_values("time")

    return df


history = load_sensor_history(selected_run, selected_sensor)

st.markdown("#### Observed speed history")

if not history.empty and "speed" in history.columns:
    history_fig = go.Figure()

    history_fig.add_trace(
        go.Scatter(
            x=history["time"],
            y=history["speed"],
            mode="lines",
            name="Observed speed",
        )
    )

    history_fig.update_layout(
        height=300,
        template="plotly_dark",
        xaxis_title="Time",
        yaxis_title="Speed (mph)",
    )

    st.plotly_chart(history_fig, use_container_width=True)
else:
    st.info("No speed history available for this sensor yet.")


# ---------------------------------------------------------
# 16. RECENT EVENTS
# ---------------------------------------------------------

st.divider()
st.subheader("Recent events")

if not events_df.empty:
    st.dataframe(
        events_df,
        use_container_width=True,
        hide_index=True,
    )
else:
    st.info("No events stored for this run yet.")


# ---------------------------------------------------------
# 17. RAW SENSOR TABLE
# ---------------------------------------------------------

with st.expander("View all sensor states"):
    display_columns = [
        column for column in [
            "sensor_id",
            "direction",
            "order_in_direction",
            "state",
            "speed",
            "time",
        ]
        if column in graph_data.columns
    ]

    st.dataframe(
        graph_data[display_columns].sort_values(
            ["direction", "order_in_direction"]
        ),
        use_container_width=True,
        hide_index=True,
    )


st.caption(
    "Dashboard data source: InfluxDB 3 | "
    "Database: traffic_twin | "
    f"Replay run: {selected_run}"
)
