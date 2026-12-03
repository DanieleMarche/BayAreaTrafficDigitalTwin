"""
ml/train.py - train the speed forecasting models and evaluate them on the replay period (last 20%).
Two variants, as agreed: speed only, and speed + weather.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

from prepare_data import (load_traffic, load_weather, load_neighbours, free_flow_speeds,
        build_features, split_time, HORIZONS, WEATHER_FEATURES)

MODELS_DIR = Path(__file__).resolve().parent / "models"
TARGETS = [f"target_{h}" for h in HORIZONS]


def feature_columns(table: pd.DataFrame, with_weather: bool) -> list:
    """The input columns for a model: everything except the id and the answers."""
    cols = [c for c in table.columns if c not in ["sensor_id"] + TARGETS]
    if not with_weather:
        cols = [c for c in cols if c not in WEATHER_FEATURES]
    return cols


def evaluate(y_true, y_pred, congested) -> dict:
    """Error in mph: overall, and only where traffic was actually slowed or congested."""
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "MAE_congested": mean_absolute_error(y_true[congested], y_pred[congested]),
    }
if __name__ == "__main__":
    traffic = load_traffic()
    t_split = split_time(traffic.index)
    weather = load_weather(traffic.index)
    neighbours = load_neighbours(list(traffic.columns))
    free_flow = free_flow_speeds(traffic, t_split)
    table = build_features(traffic, weather, neighbours, free_flow)

    # Training rows must not have answers that fall inside the replay period
    max_horizon = pd.Timedelta(minutes=5 * max(HORIZONS.values()))
    train = table[table.index < t_split - max_horizon]
    test = table[table.index >= t_split]

    MODELS_DIR.mkdir(exist_ok=True)
    results = []
    for horizon in HORIZONS:
        target = f"target_{horizon}"
        tr = train.dropna(subset=[target])
        te = test.dropna(subset=[target, "speed_lag0"])
        congested = (te[target] / te["free_flow"]) < 0.75
        print(f"\n=== {horizon} ahead: {len(tr)} training rows, {len(te)} replay rows "
            f"({congested.mean():.1%} of them slowed/congested)")

        # Baseline: 'the speed in 15/30 minutes will be the same as now'
        r = evaluate(te[target], te["speed_lag0"], congested)
        results.append({"horizon": horizon, "model": "persistence (baseline)", **r})

        for name, with_weather in [("speed", False), ("speed_weather", True)]:
            cols = feature_columns(table, with_weather)
            model = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.1,
                early_stopping=False, random_state=0)
            model.fit(tr[cols], tr[target])
            r = evaluate(te[target], model.predict(te[cols]), congested)
            results.append({"horizon": horizon, "model": name, **r})
            # train_end: the live twin must not use the model on data before this
            joblib.dump({"model": model, "features": cols, "horizon": horizon, "train_end": t_split},
                        MODELS_DIR / f"{name}_{horizon}.joblib")
            print(f"  trained '{name}': MAE {r['MAE']:.2f} mph")

    results = pd.DataFrame(results).round(2)
    results.to_csv(MODELS_DIR / "results.csv", index=False)
    print("\nResults on the replay period (mph, lower is better):")
    print(results.to_string(index=False))