"""Hourly weather inputs at explicitly named regional proxy sites."""

import json

import pandas as pd

from .brisbane_weather import OPEN_METEO_FORECAST_URL, _atomic_write, _build_session, _get_json

SITES = {
    "Brisbane": (-27.47, 153.03), "Sydney": (-33.87, 151.21), "Melbourne": (-37.81, 144.96),
    "Adelaide": (-34.93, 138.60), "Hobart": (-42.88, 147.33), "Darwin": (-12.46, 130.84),
    "Canberra": (-35.28, 149.13), "Gladstone": (-23.85, 151.26), "Mount Isa": (-20.73, 139.49),
}
STATE_SITE = dict(QLD="Brisbane", NSW="Sydney", VIC="Melbourne", SA="Adelaide", TAS="Hobart", NT="Darwin", ACT="Canberra")


def now_hour():
    return pd.Timestamp.now(tz="UTC").floor("h")


class RegionalWeather:
    def __init__(self, path):
        self.path = path

    def refresh(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with _build_session() as session:
            reply = _get_json(session, OPEN_METEO_FORECAST_URL, params={
                "latitude": ",".join(str(site[0]) for site in SITES.values()),
                "longitude": ",".join(str(site[1]) for site in SITES.values()),
                "hourly": "temperature_2m", "timezone": "GMT", "past_days": 92, "forecast_days": 9,
            })
        if not isinstance(reply, list) or len(reply) != len(SITES):
            raise ValueError("The regional weather service returned an unexpected list of sites.")
        issued = now_hour()
        sites = {}
        for site, item in zip(SITES, reply):
            values = item["hourly"]
            if len(values["time"]) != len(values["temperature_2m"]):
                raise ValueError(f"Weather timestamps and temperatures differ for {site}.")
            sites[site] = values
        _atomic_write(self.path, json.dumps({"downloaded": issued.isoformat(), "sites": sites}, allow_nan=False, separators=(",", ":")))
        return self.load()

    def load(self):
        if not self.path.is_file():
            return None, {}
        data = json.loads(self.path.read_text(encoding="utf-8"))
        return pd.Timestamp(data["downloaded"]), {
            site: pd.Series(values["temperature_2m"], index=pd.to_datetime(values["time"], utc=True), dtype=float)
            for site, values in data["sites"].items()
        }


def daily_temperature(hourly, gas_start=0):
    # Shift UTC to the configured AEST gas-day boundary before grouping weather features.
    values = hourly.copy()
    values.index = (values.index + pd.Timedelta(hours=10 - gas_start)).tz_localize(None)
    groups = values.resample("D")
    return groups.mean().where(groups.count() == 24)
