from pathlib import Path

import joblib
import pandas as pd

from prepare_data import (load_neighbours, build_features, HORIZONS, N_LAGS,
            SENSORS_SUBSET, FREE_FLOW_CSV, LOW_VISIBILITY_MILES)

MODELS_DIR = Path(__file__).resolve().parent / "models"
VARIANTS = ["speed", "speed_weather"]


class SpeedForecaster:
    def __init__(self):
        self.sensors = pd.read_csv(SENSORS_SUBSET)["sensor_id"].tolist()
        self.neighbours = load_neighbours(self.sensors)
        self.free_flow = pd.read_csv(FREE_FLOW_CSV, index_col="sensor_id")["free_flow_mph"]
        self.models = {(v, h): joblib.load(MODELS_DIR / f"{v}_{h}.joblib")
            for v in VARIANTS for h in HORIZONS}
        self.history_needed = N_LAGS + 1
        # End of the training period: forecasts before it would be on data the models have already seen
        self.train_end = max(m["train_end"] for m in self.models.values())

    def predict(self, recent_speeds: pd.DataFrame, rain_mm: float, visibility_miles: float) -> dict:
        """recent_speeds: last N_LAGS+1 timestamps (rows) x all sensors (columns), in mph.
        Returns {sensor_id: {'speed_15min': ..., 'speed_weather_15min': ..., ...}}."""
        weather = pd.DataFrame({
            "rain_mm": rain_mm,
            "is_raining": int(rain_mm > 0),
            "visibility_miles": visibility_miles,
            "low_visibility": int(visibility_miles < LOW_VISIBILITY_MILES),
        }, index=recent_speeds.index)

        table = build_features(recent_speeds[self.sensors], weather, self.neighbours,
            self.free_flow, with_targets=False)
        now = table[table.index == recent_speeds.index[-1]]

        forecasts = {}
        for (variant, horizon), bundle in self.models.items():
            preds = bundle["model"].predict(now[bundle["features"]])
            for sensor, value in zip(now["sensor_id"].astype(int), preds):
                forecasts.setdefault(sensor, {})[f"{variant}_{horizon}"] = round(float(value), 1)
        return forecasts


if __name__ == "__main__":
    # Self-test: pretend we are live at a weekday rush hour inside the replay period
    from prepare_data import load_traffic, DATA_TZ

    traffic = load_traffic()
    now = pd.Timestamp("2017-06-07 17:30", tz=DATA_TZ)
    forecaster = SpeedForecaster()
    window = traffic.loc[:now].tail(forecaster.history_needed)

    forecasts = forecaster.predict(window, rain_mm=0.0, visibility_miles=10.0)

    print("Live forecast at", now)
    for sensor in list(forecasts)[:5]:
        f = forecasts[sensor]
        actual_15 = traffic.loc[now + pd.Timedelta(minutes=15), sensor]
        actual_30 = traffic.loc[now + pd.Timedelta(minutes=30), sensor]
        print(f"  {sensor}: now {window[sensor].iloc[-1]:.1f} | "
            f"+15 pred {f['speed_15min']} (actual {actual_15:.1f}) | "
            f"+30 pred {f['speed_30min']} (actual {actual_30:.1f}) | "
            f"with weather +15 {f['speed_weather_15min']}")