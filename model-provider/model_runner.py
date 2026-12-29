"""Local, offline forecasting provider for Unified Demand Workbench.

The native Workbench calls this module directly. Its JSON command-line interface
also supports existing standalone provider tools.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import json
import logging
import math
import os
import sys
import warnings
from datetime import datetime, timezone
from typing import Any, Callable

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "2")

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)

import numpy as np
import pandas as pd


MODEL_NAMES = {
    "auto-arima": ("Auto.ARIMA", "Statistical", "StatsForecast AutoARIMA"),
    "ets": ("Automatic ETS", "Statistical", "StatsForecast AutoETS"),
    "tbats": ("TBATS", "Statistical", "StatsForecast TBATS"),
    "prophet": ("Prophet", "Statistical", "Prophet"),
    "random-forest": ("Random Forest", "Tree ensemble", "scikit-learn"),
    "extra-trees": ("Extra Trees", "Tree ensemble", "scikit-learn"),
    "xgboost": ("XGBoost", "Gradient boosting", "XGBoost CPU"),
    "lightgbm": ("LightGBM", "Gradient boosting", "LightGBM CPU"),
    "catboost": ("CatBoost", "Gradient boosting", "CatBoost CPU"),
    "mlp": ("Multilayer perceptron", "Neural", "scikit-learn MLP"),
}

PACKAGE_MODELS = {
    "scikit-learn": ["random-forest", "extra-trees", "mlp"],
    "xgboost-cpu": ["xgboost"],
    "lightgbm": ["lightgbm"],
    "catboost": ["catboost"],
    "statsforecast": ["auto-arima", "ets", "tbats"],
    "prophet": ["prophet"],
}

PACKAGE_IMPORTS = {
    "scikit-learn": "sklearn",
    "xgboost-cpu": "xgboost",
    "lightgbm": "lightgbm",
    "catboost": "catboost",
    "statsforecast": "statsforecast.models",
    "prophet": "prophet",
}


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def provider_status() -> dict[str, Any]:
    packages = {name: package_version(name) for name in PACKAGE_MODELS}
    available: list[str] = []
    errors: dict[str, str] = {}
    for package, models in PACKAGE_MODELS.items():
        if not packages[package]:
            continue
        try:
            importlib.import_module(PACKAGE_IMPORTS[package])
            available.extend(models)
        except Exception as error:
            errors[package] = f"{type(error).__name__}: {error}"
    return {
        "available": bool(available),
        "runtime": f"CPython {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "availableIds": available,
        "packages": packages,
        "errors": errors,
        "execution": "local-offline-cpu",
    }


def finite(value: Any, fallback: float = 0.0) -> float:
    try:
        number = float(value)
        return number if math.isfinite(number) else fallback
    except (TypeError, ValueError):
        return fallback


def normalise_records(raw: list[dict[str, Any]]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for row in raw:
        timestamp = row.get("timestamp")
        timestamp_ms = row.get("timestampMs")
        try:
            parsed = pd.to_datetime(timestamp_ms, unit="ms", utc=True) if timestamp_ms is not None else pd.to_datetime(timestamp, utc=True)
        except Exception:
            continue
        demand = finite(row.get("demand_gj_h", row.get("demand")), math.nan)
        if pd.isna(parsed) or not math.isfinite(demand):
            continue
        records.append({
            **row,
            "timestamp": parsed.isoformat().replace("+00:00", "Z"),
            "timestampValue": parsed,
            "demand": demand,
        })
    return sorted(records, key=lambda row: row["timestampValue"])


def value(row: dict[str, Any], *keys: str, fallback: float = 0.0) -> float:
    for key in keys:
        if key in row and row[key] is not None:
            return finite(row[key], fallback)
    return fallback


def feature_row(records: list[dict[str, Any]], demand: np.ndarray, index: int) -> list[float]:
    row = records[index]
    stamp = row["timestampValue"]
    hour = stamp.hour
    weekday = stamp.dayofweek
    yearday = stamp.dayofyear
    temperature = value(row, "temperature_c", "temperature")
    hdd = value(row, "heating_degree_c", fallback=max(0.0, 16.0 - temperature))
    event = value(row, "event_state", "eventState")
    lag24 = demand[index - 24]
    lag48 = demand[index - 48]
    lag168 = demand[index - 168]
    previous_day = demand[max(0, index - 48): index - 24]
    previous_week = demand[max(0, index - 192): index - 24]
    return [
        math.sin(2 * math.pi * hour / 24), math.cos(2 * math.pi * hour / 24),
        math.sin(2 * math.pi * weekday / 7), math.cos(2 * math.pi * weekday / 7),
        math.sin(2 * math.pi * yearday / 365.25), math.cos(2 * math.pi * yearday / 365.25),
        temperature, hdd, event, lag24, lag48, lag168,
        float(previous_day.mean()), float(previous_day.std()),
        float(previous_week.mean()), float(previous_week.std()),
        index / max(1, len(records) - 1),
    ]


def feature_matrix(records: list[dict[str, Any]], demand: np.ndarray, indices: range) -> np.ndarray:
    return np.asarray([feature_row(records, demand, index) for index in indices], dtype=np.float64)


def tabular_predictions(model_id: str, records: list[dict[str, Any]], start: int) -> np.ndarray:
    from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    demand = np.asarray([row["demand"] for row in records], dtype=np.float64)
    train_start = 192
    train_indices = range(train_start, start)
    test_indices = range(start, len(records))
    x_train = feature_matrix(records, demand, train_indices)
    y_train = demand[train_start:start]
    x_test = feature_matrix(records, demand, test_indices)

    estimators: dict[str, Callable[[], Any]] = {
        "random-forest": lambda: RandomForestRegressor(n_estimators=180, max_features=0.8, min_samples_leaf=2, n_jobs=1, random_state=42),
        "extra-trees": lambda: ExtraTreesRegressor(n_estimators=180, max_features=0.9, min_samples_leaf=2, n_jobs=1, random_state=42),
        "mlp": lambda: make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 32), activation="relu", early_stopping=True, max_iter=320, random_state=42)),
    }
    if model_id == "xgboost":
        from xgboost import XGBRegressor
        model = XGBRegressor(n_estimators=320, max_depth=6, learning_rate=0.045, subsample=0.86, colsample_bytree=0.86, objective="reg:squarederror", tree_method="hist", n_jobs=1, random_state=42)
    elif model_id == "lightgbm":
        from lightgbm import LGBMRegressor
        model = LGBMRegressor(n_estimators=320, num_leaves=31, learning_rate=0.045, subsample=0.86, colsample_bytree=0.86, verbosity=-1, n_jobs=1, random_state=42)
    elif model_id == "catboost":
        from catboost import CatBoostRegressor
        model = CatBoostRegressor(iterations=320, depth=7, learning_rate=0.045, loss_function="RMSE", verbose=False, allow_writing_files=False, thread_count=1, random_seed=42)
    else:
        model = estimators[model_id]()
    model.fit(x_train, y_train)
    return np.maximum(0.0, np.asarray(model.predict(x_test), dtype=np.float64))


def statsforecast_predictions(model_id: str, records: list[dict[str, Any]], start: int, horizon: int) -> np.ndarray:
    from statsforecast.models import AutoARIMA, AutoETS, TBATS

    factories: dict[str, Callable[[], Any]] = {
        "auto-arima": lambda: AutoARIMA(season_length=24, stepwise=True, approximation=True, max_p=3, max_q=3, max_P=1, max_Q=1, max_order=5),
        "ets": lambda: AutoETS(season_length=24, model="ZZZ"),
        "tbats": lambda: TBATS(season_length=24),
    }
    demand = np.asarray([row["demand"] for row in records], dtype=np.float64)
    output: list[float] = []
    for origin in range(start, len(records), horizon):
        block = min(horizon, len(records) - origin)
        history = demand[max(0, origin - 24 * 120):origin]
        forecast = factories[model_id]().forecast(y=history, h=block)["mean"]
        output.extend(np.maximum(0.0, np.asarray(forecast, dtype=np.float64)).tolist())
    return np.asarray(output)


def prophet_predictions(records: list[dict[str, Any]], start: int, horizon: int) -> np.ndarray:
    from prophet import Prophet

    output: list[float] = []
    for origin in range(start, len(records), horizon):
        block = min(horizon, len(records) - origin)
        history = records[max(0, origin - 24 * 180):origin]
        frame = pd.DataFrame({"ds": [row["timestampValue"].tz_localize(None) for row in history], "y": [row["demand"] for row in history]})
        model = Prophet(daily_seasonality=True, weekly_seasonality=True, yearly_seasonality=False, uncertainty_samples=0)
        model.fit(frame)
        future = pd.DataFrame({"ds": [records[index]["timestampValue"].tz_localize(None) for index in range(origin, origin + block)]})
        output.extend(np.maximum(0.0, model.predict(future)["yhat"].to_numpy(dtype=float)).tolist())
    return np.asarray(output)


def metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float | None]:
    errors = predicted - actual
    absolute = np.abs(errors)
    denominator = float(np.abs(actual).sum())
    smape_denominator = np.abs(actual) + np.abs(predicted)
    smape = float(np.mean(np.divide(200 * absolute, smape_denominator, out=np.zeros_like(absolute), where=smape_denominator != 0)))
    sst = float(np.square(actual - actual.mean()).sum())
    sse = float(np.square(errors).sum())
    return {
        "mae": float(absolute.mean()),
        "rmse": float(np.sqrt(np.square(errors).mean())),
        "wape": float(absolute.sum() / denominator * 100) if denominator else None,
        "smape": smape,
        "bias": float(errors.mean()),
        "r2": float(1 - sse / sst) if sst else None,
    }


def run_model(model_id: str, records: list[dict[str, Any]], evaluation_days: int, horizon: int) -> dict[str, Any]:
    minimum = 24 * 21
    evaluation = min(max(1, evaluation_days) * horizon, len(records) - minimum)
    if evaluation < horizon:
        raise ValueError("At least 22 days of hourly observations are required for packaged models.")
    start = len(records) - evaluation
    if model_id in {"random-forest", "extra-trees", "xgboost", "lightgbm", "catboost", "mlp"}:
        predicted = tabular_predictions(model_id, records, start)
    elif model_id in {"auto-arima", "ets", "tbats"}:
        predicted = statsforecast_predictions(model_id, records, start, horizon)
    elif model_id == "prophet":
        predicted = prophet_predictions(records, start, horizon)
    else:
        raise ValueError(f"Model provider does not support {model_id}.")
    actual = np.asarray([row["demand"] for row in records[start:]], dtype=np.float64)
    if len(predicted) != len(actual):
        raise RuntimeError(f"{model_id} produced {len(predicted)} predictions for {len(actual)} actual values.")
    name, family, backend = MODEL_NAMES[model_id]
    points = [{"timestamp": records[start + index]["timestamp"], "actual": float(actual[index]), "predicted": float(predicted[index])} for index in range(len(actual))]
    return {
        "id": model_id,
        "name": name,
        "family": family,
        "backend": backend,
        "horizon": horizon,
        "metrics": metrics(actual, predicted),
        "points": points,
        "lastWindow": points[-horizon:],
        "createdAt": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }


def execute(payload: dict[str, Any]) -> dict[str, Any]:
    records = normalise_records(payload.get("records", []))
    if not records:
        raise ValueError("No valid forecast records were supplied.")
    model_ids = payload.get("modelIds", [])
    evaluation_days = int(payload.get("evaluationDays", 14))
    horizon = int(payload.get("horizon", 24))
    runs: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for model_id in model_ids:
        try:
            runs.append(run_model(str(model_id), records, evaluation_days, horizon))
        except Exception as error:
            errors.append({"id": str(model_id), "error": f"{type(error).__name__}: {error}"})
    return {"runs": runs, "errors": errors, "provider": provider_status()}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--request")
    arguments = parser.parse_args()
    try:
        if arguments.status:
            result = provider_status()
        elif arguments.request:
            with open(arguments.request, "r", encoding="utf-8") as handle:
                result = execute(json.load(handle))
        else:
            raise ValueError("Use --status or --request PATH.")
        json.dump(result, sys.stdout, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        return 0
    except Exception as error:
        json.dump({"error": f"{type(error).__name__}: {error}"}, sys.stdout, ensure_ascii=False, separators=(",", ":"))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
