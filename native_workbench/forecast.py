"""Hourly dataset profiling and comparable rolling day-ahead backtests."""

from collections import defaultdict
from statistics import mean, median

import numpy as np

from model_runner import MODEL_NAMES, metrics, run_model
from .industrial import regime_forecast

HORIZON = 24
WINDOW_DAYS = 30
BUILTINS = {
    "seasonal-naive-24": ("Seasonal naïve · previous day", "Baseline", "Built-in"),
    "seasonal-naive-168": ("Seasonal naïve · previous week", "Baseline", "Built-in"),
    "holt-winters": ("Holt-Winters additive", "Statistical", "Built-in"),
    "linear-regression": ("Weather and calendar regression", "Regression", "Built-in"),
    "ridge-regression": ("Regularised weather regression", "Regression", "Built-in"),
    "gaussian-hmm": ("Hidden Markov model · two operating states", "Industrial states", "Gaussian HMM"),
    "duration-regime": ("Duration-aware on/off model", "Industrial states", "Empirical transition hazard"),
}
ADAPTERS = {
    "lstm": ("LSTM / GRU", "Neural", "PyTorch"),
    "nbeats": ("N-BEATS", "Neural", "NeuralForecast"),
    "nhits": ("N-HiTS", "Neural", "NeuralForecast"),
    "tft": ("Temporal Fusion Transformer", "Neural", "PyTorch Forecasting"),
    "chronos-2": ("Chronos-2 · 120M", "Foundation", "Amazon"),
    "timesfm-2.5": ("TimesFM 2.5 · 200M", "Foundation", "Google"),
    "timesfm-3": ("TimesFM 3 · 330M", "Foundation", "Google"),
}
CATALOG = BUILTINS | MODEL_NAMES | ADAPTERS
MINIMUM_HISTORY = dict.fromkeys(MODEL_NAMES, 21 * 24) | {
    "seasonal-naive-24": 24, "seasonal-naive-168": 168, "holt-winters": 48,
    "linear-regression": 192, "ridge-regression": 192,
    "gaussian-hmm": 24 * 14, "duration-regime": 24 * 21,
}


def profile(records):
    gaps = np.diff([row["timestampValue"].timestamp() for row in records]) / 3600
    has_weather = any(row.get("temperature_c", row.get("temperature")) is not None for row in records)
    states = {row.get("event_state") for row in records} - {None}
    demand = np.asarray([row["demand"] for row in records])
    intermittent = False
    if len(demand) >= 48:
        low, middle, high = np.quantile(demand, [.15, .5, .85])
        if high > low and low >= 0 and low <= .25 * high and min(middle - low, high - middle) < .25 * (high - low):
            active = demand > (low + high) / 2
            consecutive = np.flatnonzero(np.diff(active))
            intermittent = len(consecutive) >= 3 and np.median(np.diff(consecutive)) >= 12
    return {
        "rows": len(records), "intervalHours": float(np.median(gaps)) if len(gaps) else None,
        "hourly": bool(len(gaps) and np.all(gaps == 1)),
        "hasWeather": has_weather, "hasEventState": len(states) > 1, "intermittent": bool(intermittent),
    }


def recommendation(model, summary):
    weather, rows = summary["hasWeather"], summary["rows"]
    family = CATALOG[model][1]
    if family == "Industrial states":
        if summary["intermittent"]:
            return (96 if model == "duration-regime" else 94), "Extended low- and high-demand operating regimes"
        return 55, "An on/off comparator; best suited to distinct operating regimes"
    if family == "Gradient boosting":
        return (87 if weather and rows >= 1000 else 72), "Nonlinear relationships among calendar, lags and available covariates"
    if family == "Tree ensemble":
        return (79 if weather else 68), "Flexible lag and calendar effects"
    if family == "Regression":
        return (76 if weather else 61), "Weather and calendar effects" if weather else "Calendar and demand-lag effects"
    if model == "auto-arima":
        return 72, "Automatic autocorrelation and seasonal order search"
    if family == "Neural":
        return (76 if rows >= 4000 else 58), "Flexible nonlinear fit with sufficient training history"
    if family == "Statistical":
        return 65, "Regular hourly seasonality"
    return 48, "Seasonal benchmark"


def holt_winters(history, horizon):
    level = np.mean(history[:24])
    trend = (np.mean(history[24:48]) - level) / 24
    seasonal = history[:24] - level
    for index, demand in enumerate(history):
        slot = index % 24
        next_level = .28 * (demand - seasonal[slot]) + .72 * (level + trend)
        trend = .025 * (next_level - level) + .975 * trend
        seasonal[slot] = .16 * (demand - next_level) + .84 * seasonal[slot]
        level = next_level
    steps = np.arange(horizon)
    return np.maximum(0, level + (steps + 1) * trend + seasonal[(len(history) + steps) % 24])


def regression(records, demand, start, penalty):
    features = []
    for index in range(168, len(records)):
        row = records[index]
        stamp = row["timestampValue"]
        hour = 2 * np.pi * stamp.hour / 24
        weekday = 2 * np.pi * stamp.dayofweek / 7
        temp = row.get("temperature_c", row.get("temperature"))
        heating = row.get("heating_degree_c")
        if heating is None:
            heating = max(0, 16 - temp) if temp is not None else 0
        features.append([1, np.sin(hour), np.cos(hour), np.sin(weekday), np.cos(weekday),
                         temp or 0, heating, row.get("event_state") or 0, demand[index - 24], demand[index - 168]])
    matrix = np.asarray(features)
    split = start - 168
    x = matrix[max(0, split - 10_000):split]
    y = demand[start - len(x):start]
    ridge = np.diag([0] + [penalty] * (x.shape[1] - 1))
    coefficients = np.linalg.solve(x.T @ x + ridge, x.T @ y)
    return np.maximum(0, matrix[split:] @ coefficients)


def result(model, records, predicted, horizon, metadata=None):
    actual = np.asarray([row["demand"] for row in records])
    name, family, backend = metadata or CATALOG[model]
    if len(predicted) != len(actual) or not np.isfinite(predicted).all():
        raise ValueError("The model did not produce a full set of finite predictions.")
    return {
        "id": model, "name": name, "family": family, "backend": backend, "horizon": horizon,
        "metrics": metrics(actual, np.asarray(predicted)),
        "points": [{"timestamp": row["timestamp"], "actual": float(value), "predicted": float(estimate)}
                   for row, value, estimate in zip(records, actual, predicted)],
    }


def benchmark(records, models, schedule_known=False, progress=lambda message: None):
    if not models:
        raise ValueError("Select at least one runnable model.")
    if not profile(records)["hourly"]:
        raise ValueError("The Model Lab requires one series with continuous hourly timestamps. Check for duplicate or missing hours.")
    days = min(WINDOW_DAYS, (len(records) - max(MINIMUM_HISTORY[model] for model in models)) // HORIZON)
    if days < 1:
        raise ValueError("There is too little hourly history for the selected models and a 24-hour holdout.")
    start = len(records) - days * HORIZON
    original_records = records
    demand = np.asarray([row["demand"] for row in records])
    if not schedule_known:
        records = [{**row, "event_state": None, "eventState": None} for row in records]
    runs, errors = [], []
    for model in models:
        progress(f"Running {CATALOG[model][0]}…")
        try:
            if model in MODEL_NAMES:
                run = run_model(model, records, days, HORIZON)
                if not all(np.isfinite(point["predicted"]) for point in run["points"]):
                    raise ValueError("The model produced nonfinite predictions.")
            elif model in {"gaussian-hmm", "duration-regime"}:
                predicted, probability = regime_forecast(demand, start, HORIZON, duration_aware=model == "duration-regime")
                run = result(model, records[start:], predicted, HORIZON)
                for point, chance, row in zip(run["points"], probability, original_records[start:]):
                    point["probability_on"] = float(chance)
                    point["observed_state"] = row.get("event_state")
            else:
                if model.startswith("seasonal-naive"):
                    lag = int(model.rsplit("-", 1)[1])
                    predicted = demand[start - lag:len(demand) - lag]
                elif model == "holt-winters":
                    predicted = np.concatenate([holt_winters(demand[:origin], HORIZON)
                                                for origin in range(start, len(records), HORIZON)])
                else:
                    predicted = regression(records, demand, start, 1.5 if model == "ridge-regression" else .000001)
                run = result(model, records[start:], predicted, HORIZON)
            runs.append(run)
        except Exception as error:
            errors.append(f"{CATALOG[model][0]}  •  {error}")
    return runs, errors


def quick_baseline(records):
    if len(records) < 48:
        raise ValueError("The quick backtest requires at least 48 observations.")
    split = min(len(records) - 24, int(len(records) * .8))
    weekly, daily = defaultdict(list), defaultdict(list)
    for row in records[:split]:
        stamp = row["timestampValue"]
        weekly[stamp.dayofweek, stamp.hour].append(row["demand"])
        daily[stamp.hour].append(row["demand"])
    overall = mean(row["demand"] for row in records[:split])
    predicted = []
    for row in records[split:]:
        stamp = row["timestampValue"]
        predicted.append(mean(weekly.get((stamp.dayofweek, stamp.hour)) or daily.get(stamp.hour) or [overall]))
    return result("hour-of-week-mean", records[split:], np.asarray(predicted), None,
                  ("Seasonal hour-of-week mean", "Baseline", "Quick backtest"))


def event_summary(records, interval):
    spans = {0: [], 1: []}
    demand = {0: [], 1: []}
    previous, previous_stamp, length, transitions = None, None, 0, 0
    for row in records:
        state = row.get("event_state")
        stamp = row["timestampValue"].timestamp()
        consecutive = previous_stamp is not None and stamp - previous_stamp == interval * 3600
        if state != previous or not consecutive:
            if previous in spans:
                spans[previous].append(length * interval)
                transitions += int(consecutive and state in spans)
            length = 0
        if state in demand:
            demand[state].append(row["demand"])
            length += 1
        previous, previous_stamp = state, stamp
    if previous in spans:
        spans[previous].append(length * interval)
    on, off = demand[1], demand[0]
    if not (on or off):
        return None
    return (
        100 * len(on) / (len(on) + len(off)), transitions,
        median(spans[1]) if spans[1] else None, median(spans[0]) if spans[0] else None,
        mean(on) - mean(off) if on and off else None,
    )
