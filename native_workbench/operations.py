"""Seven-day forecasts, archived forecast vintages, and measured lead-time accuracy."""

from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import duckdb
import numpy as np
import pandas as pd

from .aemo import KEY
from .forecast import CATALOG, recommendation
from .regional_weather import STATE_SITE, daily_temperature, now_hour

MODELS = ("seasonal-naive-168", "ridge-regression", "linear-regression", "lightgbm", "xgboost", "random-forest",
          "extra-trees", "gaussian-hmm", "duration-regime")
WEATHER_MODELS = {"ridge-regression", "linear-regression", "lightgbm", "xgboost", "random-forest", "extra-trees"}


def current_origin(frequency):
    hour = now_hour().tz_localize(None)
    if frequency == "h":
        return hour
    # Forecast the next seven complete AEST reporting dates.
    return (hour + timedelta(hours=10)).normalize()


def demand_for(frame):
    return frame.set_index("day")["quantity"].sort_index().astype(float)


def operating_summary(demand):
    values = demand.dropna().to_numpy()
    low, middle, high = np.quantile(values, [.15, .5, .85]) if len(values) else (0, 0, 0)
    return dict(rows=len(values), hasWeather=True, intermittent=bool(high > low >= 0 and low <= .25 * high
                and min(middle - low, high - middle) < .25 * (high - low)))


def features(anchor, target, demand, temperature, step, period):
    lagged = [(anchor - step * lag) for lag in (0, 1, period - 1)]
    hour = target.hour.to_numpy() * (2 * np.pi / 24)
    week = target.dayofweek.to_numpy() * (2 * np.pi / 7)
    seasonal = target.dayofyear.to_numpy() * (2 * np.pi / 365.25)
    temp = temperature.reindex(target).to_numpy()
    return np.column_stack([*(demand.reindex(index).to_numpy() for index in lagged),
                            np.sin(hour), np.cos(hour), np.sin(week), np.cos(week),
                            np.sin(seasonal), np.cos(seasonal), temp, np.maximum(0, 16 - temp),
                            (target - anchor) / step / period])


def weather_estimate(model, demand, temp, target, anchor, step, period):
    # Train directly on each lead, so future lag inputs never come from held-out actuals.
    window = int((target[-1] - anchor) / step)
    base = demand.index[-min(len(demand), 1700):]
    anchors = base.repeat(window)
    leads = np.tile(np.arange(1, window + 1), len(base))
    train_time = anchors + leads * step
    valid_time = train_time <= anchor
    anchors, train_time = anchors[valid_time], train_time[valid_time]
    x = features(anchors, train_time, demand, temp, step, period)
    y = demand.reindex(train_time).to_numpy()
    valid = np.isfinite(y) & np.isfinite(x).all(axis=1)
    if valid.sum() < max(35, window):
        raise ValueError("Too little overlapping demand and historical temperature for a weather-driven fit.")
    test = features(pd.DatetimeIndex([anchor] * len(target)), target, demand, temp, step, period)
    if not np.isfinite(test).all():
        raise ValueError("Forecast temperatures or recent meter lag inputs are incomplete.")
    if model == "lightgbm":
        from lightgbm import LGBMRegressor

        estimator = LGBMRegressor(n_estimators=100, num_leaves=15, verbosity=-1, n_jobs=1, random_state=42)
    elif model in {"random-forest", "extra-trees"}:
        from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor

        tree = RandomForestRegressor if model == "random-forest" else ExtraTreesRegressor
        estimator = tree(n_estimators=45, max_depth=10, min_samples_leaf=4, n_jobs=1, random_state=42)
    elif model == "xgboost":
        from xgboost import XGBRegressor

        estimator = XGBRegressor(n_estimators=100, max_depth=4, n_jobs=1, random_state=42)
    else:
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        estimator = make_pipeline(StandardScaler(), Ridge(alpha=5 if model == "ridge-regression" else 1e-6))
    estimator.fit(x[valid], y[valid])
    return estimator.predict(test)


def series_forecast(model, demand, temperature, origin, frequency):
    daily = frequency == "D"
    count, period = (7, 7) if daily else (168, 168)
    step = pd.Timedelta(days=1) if daily else pd.Timedelta(hours=1)
    demand = demand.loc[demand.index < origin].dropna()
    if len(demand) < max(21, period * 2):
        raise ValueError("Insufficient valid demand history for a seven-day forecast.")
    anchor = demand.index[-1]
    if (origin - anchor) / step > (10 if daily else 24 * 3):
        raise ValueError("Latest valid demand is too old for this forecast origin.")
    target = pd.date_range(origin + step, periods=count, freq=frequency)
    if model in WEATHER_MODELS:
        values = weather_estimate(model, demand, temperature, target, anchor, step, period)
    elif model == "seasonal-naive-168":
        lead = (target - anchor) // step
        reference = target - ((lead + period - 1) // period) * period * step
        values = demand.reindex(reference).to_numpy()
        # A missing reading is not zero. Use the recent same-slot median for seasonal gaps.
        if not np.isfinite(values).all():
            for index in np.flatnonzero(~np.isfinite(values)):
                weeks = [reference[index] - step * period * k for k in range(1, 7)]
                candidates = demand.reindex(weeks).dropna()
                values[index] = candidates.median() if not candidates.empty else demand.tail(period).median()
    else:
        from .industrial import regime_forecast

        history = demand.asfreq(frequency)
        missing = np.flatnonzero(history.isna().to_numpy())
        if len(missing):
            history = history.iloc[missing[-1] + 1:]
        if len(history) < max(21, period * 2):
            raise ValueError("The state model needs a continuous recent demand segment.")
        lead = int((target[-1] - anchor) / step)
        series = np.concatenate([history.to_numpy(), np.zeros(lead)])
        predicted, _ = regime_forecast(series, len(history), lead, duration_aware=model == "duration-regime")
        values = predicted[-count:]
    if not np.isfinite(values).all():
        raise ValueError("The model returned an incomplete forecast.")
    return pd.Series(np.maximum(0, values), index=target, name=model)


def persist_vintage(root, key, group, predictions, origin, frequency, weather_site, issued, weather_downloaded, gas_start=None):
    root.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame([
        {**dict(zip(KEY, key)), "series": group, "model": model, "target": target, "predicted": quantity,
         "lead": (index // 24 + 1 if frequency == "h" else index + 1), "frequency": frequency,
         "site": weather_site, "origin": origin, "issued": issued.tz_localize(None),
         "gas_start": gas_start,
         "weather_downloaded": weather_downloaded.tz_localize(None) if weather_downloaded is not None else None}
        for model, series in predictions.items() for index, (target, quantity) in enumerate(series.items())
    ])
    with TemporaryDirectory(dir=root) as directory:
        temp = Path(directory) / "vintage.parquet"
        with duckdb.connect() as connection:
            connection.from_df(frame).write_parquet(str(temp), compression="zstd")
        temp.replace(root / f"{issued:%Y%m%dT%H%M%S}-{uuid4().hex[:10]}.parquet")


def score_predictions(frame):
    if frame.empty:
        return pd.DataFrame()
    result = frame.assign(error=frame.predicted - frame.actual)
    result["absolute"], result["squared"] = result.error.abs(), result.error.pow(2)
    result["volume"] = result.actual.abs()
    groups = result.groupby(["model", "lead"], as_index=False)
    scores = groups.agg(samples=("actual", "size"), mae=("absolute", "mean"), bias=("error", "mean"),
                        rmse=("squared", "mean"), absolute=("absolute", "sum"), volume=("volume", "sum"))
    scores["rmse"] = np.sqrt(scores["rmse"])
    scores["wape"] = scores.absolute / scores.volume.where(scores.volume > 0) * 100
    return scores.drop(columns=["absolute", "volume"])


def save_hindcast(root, key, frequency, frame):
    if frame.empty:
        return
    root.mkdir(parents=True, exist_ok=True)
    saved = frame.assign(**dict(zip(KEY, key)), frequency=frequency, tested=pd.Timestamp.now(tz="UTC").tz_localize(None))
    with TemporaryDirectory(dir=root) as directory:
        temp = Path(directory) / "test.parquet"
        with duckdb.connect() as connection:
            connection.from_df(saved).write_parquet(str(temp), compression="zstd")
        temp.replace(root / f"{uuid4().hex}.parquet")


def load_hindcast(root, key, frequency):
    paths = sorted(str(path) for path in root.glob("*.parquet"))
    if not paths:
        return pd.DataFrame()
    with duckdb.connect() as connection:
        connection.read_parquet(paths).create_view("tests")
        return connection.execute("""SELECT target, predicted, actual, model, lead FROM tests
            WHERE frequency=? AND facility_id=? AND point_id=? AND direction=?
              AND tested=(SELECT max(tested) FROM tests WHERE frequency=? AND facility_id=? AND point_id=? AND direction=?)""",
                                  (frequency, *key, frequency, *key)).df().drop_duplicates()


def measured_vintages(root, key, actual, frequency):
    paths = sorted(str(path) for path in root.glob("*.parquet"))
    if not paths:
        return pd.DataFrame(), pd.DataFrame()
    if actual.empty:
        return pd.DataFrame(), pd.DataFrame()
    with duckdb.connect() as connection:
        relation = connection.read_parquet(paths, union_by_name=True)
        relation.create_view("vintages")
        boundary = "coalesce(gas_start, 0)" if "gas_start" in relation.columns else "0"
        frame = connection.execute(f"""SELECT target, predicted, lead, model, issued, {boundary} AS gas_start
            FROM vintages WHERE frequency=? AND facility_id=? AND point_id=? AND direction=?""", (frequency, *key)).df()
    # Keep the last issued vintage for a reporting date/model/lead, before its reporting day starts.
    offset = pd.to_timedelta(10 - frame.gas_start, unit="h") if frequency == "D" else timedelta(0)
    frame = frame.loc[frame.issued < frame.target - offset].sort_values("issued")
    frame = frame.drop_duplicates(["target", "model", "lead"], keep="last")
    joined = frame.join(actual.rename("actual"), on="target").dropna(subset=["actual"])
    return joined, score_predictions(joined)


def hindcast(model, demand, temperature, frequency, origins=5):
    step = timedelta(days=1)
    last = demand.dropna().index[-1]
    if frequency == "h":
        last = last.floor("D")
    rows = []
    for offset in range(origins):
        origin = last - step * (7 + offset * 3)
        try:
            forecast = series_forecast(model, demand, temperature, origin, frequency)
        except ValueError:
            continue
        for index, (stamp, predicted) in enumerate(forecast.items()):
            observed = demand.get(stamp, np.nan)
            if np.isfinite(observed):
                rows.append(dict(target=stamp, predicted=predicted, actual=observed, model=model,
                                 lead=index + 1 if frequency == "D" else index // 24 + 1))
    return pd.DataFrame(rows)


def aggregate(store, temperatures, origin, progress=lambda message: None, configuration=None):
    rows = store.mapped_history(origin - timedelta(days=100))
    if rows.empty:
        raise ValueError("No AEMO records are cached yet.")
    groups = rows.groupby(KEY, sort=False)
    outputs, missing = [], []
    weather_cache = {}
    configuration = configuration or {}
    for index, (key, history) in enumerate(groups, 1):
        first = history.iloc[0]
        setting = configuration.get("|".join(key), {})
        site = setting.get("site", STATE_SITE.get(first.state))
        gas_start = setting.get("gas_start", 0)
        series = demand_for(history.dropna(subset=["day"]))
        if index % 20 == 1:
            progress(f"Forecasting mapped connection {index} of {groups.ngroups}…")
        try:
            if site in temperatures and (site, gas_start) not in weather_cache:
                weather_cache[site, gas_start] = daily_temperature(temperatures[site], gas_start)
            daily = weather_cache.get((site, gas_start), pd.Series(dtype=float))
            model = setting.get("preferred", "ridge-regression")
            if model not in MODELS:
                model = "ridge-regression"
            try:
                prediction = series_forecast(model, series, daily, origin, "D")
            except ValueError:
                model = "seasonal-naive-168"
                prediction = series_forecast(model, series, daily, origin, "D")
            outputs.extend(dict(target=stamp, quantity=value if first.direction == "DELIVERY" else -value,
                                state=first.state, pipeline=first.pipeline, point_id=first.point_id, model=model,
                                flow_key="|".join(key))
                           for stamp, value in prediction.items())
        except ValueError:
            missing.append((first.state, first.pipeline, first.point_id))
    return pd.DataFrame(outputs), missing, groups.ngroups
