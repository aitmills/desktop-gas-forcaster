"""Shape daily gas forecasts into energy-conserving, labelled hourly estimates."""

from dataclasses import dataclass
from datetime import timedelta
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import re

import duckdb
import numpy as np
import pandas as pd

AEST = timedelta(hours=10)
MIN_METER_DAYS = 3
PROFILE_LABELS = {
    "auto": "Auto-select by connection",
    "distribution": "Distribution and space heating",
    "industrial": "Industrial operating load",
    "generation": "Gas-fired generation",
    "steady": "Continuous process or transmission",
}


def infer_kind(name):
    if re.search(r"power station|power plant|generation|\bgpg\b|peaker", name, re.I):
        return "generation"
    if re.search(r"industrial|refiner|cement|smelter|ammonia|fertili[sz]er|manufactur|mill\b", name, re.I):
        return "industrial"
    if re.search(r"distribution|city gate|citygate|gate station|town gas|residential|\bcgd\b", name, re.I):
        return "distribution"
    return "steady"


def start_utc(day, gas_start):
    return pd.Timestamp(day).normalize() + timedelta(hours=gas_start) - AEST


class MeterProfiles:
    """Local meter history linked explicitly to an AEMO facility, point and direction."""

    def __init__(self, root):
        self.root = root

    def path(self, key):
        return self.root / (sha256("\x1f".join(key).encode()).hexdigest() + ".parquet")

    def attach(self, key, records):
        times = pd.to_datetime([row["timestampValue"] for row in records], utc=True).tz_localize(None)
        if times.has_duplicates or not times.equals(times.floor("h")):
            raise ValueError("Use unique hour-start timestamps. Include an explicit UTC offset for local meter times.")
        values = pd.Series([row["demand"] for row in records], index=times, dtype=float).sort_index()
        if len(values) < 24 or not (values.index.to_series().diff() == pd.Timedelta(hours=1)).any():
            raise ValueError("The linked file must contain hourly meter readings.")
        if (values < 0).any() or not np.isfinite(values).all():
            raise ValueError("Use nonnegative finite quantities for the selected flow direction.")
        combined = pd.concat([self.load(key), values])
        return self.save(key, combined.loc[~combined.index.duplicated(keep="last")].sort_index())

    def save(self, key, values):
        self.root.mkdir(parents=True, exist_ok=True)
        frame = pd.DataFrame({"hour": values.index, "amount": values.to_numpy()})
        with TemporaryDirectory(dir=self.root) as directory:
            stage = Path(directory) / "meter.parquet"
            with duckdb.connect() as connection:
                connection.from_df(frame).write_parquet(str(stage), compression="zstd")
            stage.replace(self.path(key))
        return values

    def load(self, key):
        path = self.path(key)
        if not path.is_file():
            return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
        with duckdb.connect() as connection:
            frame = connection.read_parquet(str(path)).order("hour").df()
        return frame.set_index("hour").amount


def meter_shares(values, gas_start, issued):
    if values.empty:
        return pd.DataFrame()
    cutoff = pd.Timestamp(issued)
    if cutoff.tzinfo is not None:
        cutoff = cutoff.tz_convert("UTC").tz_localize(None)
    local = values.loc[(values.index >= cutoff - timedelta(days=365)) & (values.index < cutoff)].copy()
    local.index = local.index + AEST - timedelta(hours=gas_start)
    frame = pd.DataFrame({"day": local.index.normalize(), "slot": local.index.hour, "demand": local.to_numpy()})
    usable = frame.loc[np.isfinite(frame.demand) & frame.demand.ge(0)]
    counts = usable.groupby("day").slot.nunique()
    complete = counts.index[counts.eq(24)]
    complete = complete[complete + timedelta(days=1, hours=gas_start) - AEST <= cutoff]
    days = usable.loc[usable.day.isin(complete)].pivot(index="day", columns="slot", values="demand")
    totals = days.sum(axis=1)
    return days.loc[totals.gt(0)].div(totals[totals.gt(0)], axis=0)


def pulse(hour, center, spread):
    distance = np.abs(hour - center)
    return np.exp(-.5 * (np.minimum(distance, 24 - distance) / spread) ** 2)


def fallback_weights(hours, kind, temperature):
    local = hours + AEST
    hour = local.hour.to_numpy() + .5
    weekend = (local.dayofweek >= 5).astype(float)
    if kind == "distribution":
        weight = .48 + (.36 - .05 * weekend) * pulse(hour, 7.5 + weekend, 1.6) + .50 * pulse(hour, 18.5, 2.4)
        if temperature is not None:
            degrees = temperature.reindex(hours).to_numpy()
            heating = np.where(np.isfinite(degrees), np.clip(16 - degrees, 0, 18), 0)
            weight += .042 * heating * (.55 + pulse(hour, 7, 2.4) + pulse(hour, 19, 3.0))
        return weight
    if kind == "generation":
        return .30 + (.36 - .12 * weekend) * pulse(hour, 7.5, 2.0) + .85 * pulse(hour, 18.5, 3.0)
    if kind == "industrial":
        shift = pulse(hour, 13, 5.5)
        return .65 + (.38 - .18 * weekend) * shift + .07 * pulse(hour, 21, 3.8)
    return .93 + .11 * pulse(hour, 13.5, 5.5) + .04 * pulse(hour, 19, 3.1)


@dataclass
class HourlyProfile:
    kind: str
    gas_start: int
    meter_days: pd.DataFrame

    @property
    def source(self):
        if len(self.meter_days) >= MIN_METER_DAYS:
            return f"Meter-derived · {len(self.meter_days)} complete positive-volume days"
        return f"Estimated · {PROFILE_LABELS[self.kind]}"

    def weights(self, day, hours, temperature):
        days = self.meter_days
        if len(days) < MIN_METER_DAYS:
            return fallback_weights(hours, self.kind, temperature)
        weekday = day.dayofweek
        matching = days.loc[days.index.dayofweek == weekday]
        if len(matching) < MIN_METER_DAYS:
            matching = days.loc[(days.index.dayofweek >= 5) == (weekday >= 5)]
        if len(matching) < MIN_METER_DAYS:
            matching = days
        # Mean of daily shares gives every complete day equal influence, independent of its volume.
        return matching.mean(axis=0).reindex(range(24)).to_numpy()

    def allocate(self, daily, temperature=None):
        blocks = []
        for day, total in daily.items():
            if not np.isfinite(total) or total < 0:
                raise ValueError("Hourly profile allocation requires finite nonnegative daily forecasts.")
            hours = pd.date_range(start_utc(day, self.gas_start), periods=24, freq="h")
            weights = self.weights(day, hours, temperature)
            estimate = weights / weights.sum() * total
            largest = int(np.argmax(weights))
            estimate[largest] += total - estimate.sum()
            blocks.append(pd.Series(estimate, index=hours, name=daily.name))
        return pd.concat(blocks) if blocks else pd.Series(dtype=float, name=daily.name)
