"""Brisbane weather retrieval ported from the gas_demand_forecaster project."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Callable, Iterable
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup, Tag
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BRISBANE_TZ = ZoneInfo("Australia/Brisbane")
BRISBANE_LAT = -27.4698
BRISBANE_LON = 153.0251

# Official Bureau of Meteorology sources.
BOM_OBSERVATIONS_URL = "https://www.bom.gov.au/fwo/IDQ60901/IDQ60901.94576.json"
BOM_DAILY_FORECAST_URL = "https://www.bom.gov.au/places/qld/brisbane-city/forecast/"
BOM_DETAILED_FORECAST_URL = "https://www.bom.gov.au/places/qld/brisbane-city/forecast/detailed/"

# Machine-readable fallback. This is used only when BOM forecast pages are unavailable
# or do not contain all model-required weather variables.
OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

USER_AGENT = (
    "GasDemandForecastingWorkstation/0.2 (+desktop research application; "
    "Brisbane weather retrieval)"
)


class WeatherFetchError(RuntimeError):
    """Raised when live and cached weather retrieval both fail."""


@dataclass(slots=True)
class BrisbaneWeatherBundle:
    observations: pd.DataFrame
    forecast: pd.DataFrame
    hourly: pd.DataFrame
    observation_source: str
    forecast_source: str
    fetched_at: pd.Timestamp
    messages: list[str] = field(default_factory=list)


ProgressFn = Callable[[str], None] | None


def _progress(callback: ProgressFn, message: str) -> None:
    if callback is not None:
        callback(message)


def _now_brisbane() -> datetime:
    return datetime.now(BRISBANE_TZ)


def _build_session() -> requests.Session:
    retry = Retry(
        total=1,
        backoff_factor=0.5,
        respect_retry_after_header=False,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET"}),
    )
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT, "Accept": "*/*"})
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def _get_json(session: requests.Session, url: str, *, params: dict | None = None) -> dict:
    response = session.get(url, params=params, timeout=(5, 10))
    response.raise_for_status()
    return response.json()


def _get_text(session: requests.Session, url: str) -> str:
    response = session.get(url, timeout=(5, 10))
    response.raise_for_status()
    response.encoding = response.apparent_encoding or response.encoding
    return response.text


def parse_station_rows(payload: dict) -> pd.DataFrame:
    try:
        rows = payload["observations"]["data"]
    except (KeyError, TypeError) as exc:
        raise WeatherFetchError("Unexpected BOM observation JSON structure.") from exc

    records: list[dict] = []
    for item in rows:
        stamp = item.get("local_date_time_full")
        if not stamp:
            continue
        local_dt = pd.to_datetime(str(stamp), format="%Y%m%d%H%M%S", errors="coerce")
        if pd.isna(local_dt):
            continue
        records.append(
            {
                "observed_at": local_dt,
                "air_temp": pd.to_numeric(item.get("air_temp"), errors="coerce"),
                "wind_speed": pd.to_numeric(item.get("wind_spd_kmh"), errors="coerce"),
                "humidity": pd.to_numeric(item.get("rel_hum"), errors="coerce"),
            }
        )

    if not records:
        raise WeatherFetchError("BOM observation feed contained no usable Brisbane observations.")

    raw = pd.DataFrame(records).drop_duplicates(subset=["observed_at"]).sort_values("observed_at")
    return raw.dropna(subset=["air_temp"])


def hourly_station_weather(raw: pd.DataFrame) -> pd.DataFrame:
    local_hour = raw["observed_at"].dt.floor("h").dt.tz_localize(BRISBANE_TZ)
    complete = local_hour < pd.Timestamp.now(tz=BRISBANE_TZ).floor("h")
    ended = raw.loc[complete].assign(timestamp=local_hour.loc[complete].dt.tz_convert("UTC"))
    return ended.groupby("timestamp", as_index=False).agg(temperature_c=("air_temp", "mean"))


def parse_bom_observation_json(payload: dict, *, now: datetime | None = None) -> pd.DataFrame:
    """Convert the recent station feed into daily weather summaries."""
    raw = parse_station_rows(payload)
    if raw.empty:
        raise WeatherFetchError("BOM station feed contained no finite temperatures.")
    raw["date"] = raw["observed_at"].dt.normalize()

    daily = (
        raw.groupby("date", as_index=False)
        .agg(
            min_temp=("air_temp", "min"),
            max_temp=("air_temp", "max"),
            wind_speed=("wind_speed", "mean"),
            humidity=("humidity", "mean"),
            observation_count=("observed_at", "count"),
            first_observation=("observed_at", "min"),
            last_observation=("observed_at", "max"),
        )
        .sort_values("date")
        .reset_index(drop=True)
    )

    current_day = pd.Timestamp((now or _now_brisbane()).date())
    daily["is_complete_day"] = ((daily["date"] < current_day)
                                & (daily["first_observation"].dt.hour <= 1)
                                & (daily["last_observation"].dt.hour >= 22))
    daily["source"] = "BOM Brisbane station 94576 (72-hour observations)"
    return daily


_DAY_HEADING = re.compile(
    r"^(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)\s+(\d{1,2})\s+([A-Za-z]+)",
    re.IGNORECASE,
)
_MONTHS = {
    month.lower(): number
    for number, month in enumerate(
        [
            "January",
            "February",
            "March",
            "April",
            "May",
            "June",
            "July",
            "August",
            "September",
            "October",
            "November",
            "December",
        ],
        start=1,
    )
}


def _resolve_heading_date(text: str, reference_date: date) -> pd.Timestamp | None:
    clean = " ".join(text.split())
    if clean.lower().startswith("forecast for the rest of"):
        return pd.Timestamp(reference_date)

    match = _DAY_HEADING.search(clean)
    if not match:
        return None
    day = int(match.group(1))
    month = _MONTHS.get(match.group(2).lower())
    if month is None:
        return None

    candidates = []
    for year in (reference_date.year - 1, reference_date.year, reference_date.year + 1):
        try:
            candidates.append(date(year, month, day))
        except ValueError:
            continue
    return pd.Timestamp(min(candidates, key=lambda candidate: abs(candidate - reference_date))) if candidates else None


def _section_tags(heading: Tag) -> Iterable[Tag]:
    for element in heading.find_all_next(True):
        if element is heading:
            continue
        if element.name == "h2":
            break
        if element.find_previous("h2") is heading:
            yield element


def _section_text(heading: Tag) -> str:
    pieces: list[str] = []
    for element in _section_tags(heading):
        # Keep only reasonably high-level text nodes to reduce duplication from nested tags.
        if element.name in {"p", "tr", "h3", "dl", "div"}:
            text = " ".join(element.get_text(" ", strip=True).split())
            if text and text not in pieces:
                pieces.append(text)
    return " ".join(pieces)


def _numbers(text: str) -> list[float]:
    cleaned = text.replace("−", "-").replace("–", " ").replace("—", " ")
    return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", cleaned)]


def _table_row_values(heading: Tag, required_terms: tuple[str, ...]) -> list[float]:
    required = tuple(term.lower() for term in required_terms)
    for row in _section_tags(heading):
        if row.name != "tr":
            continue
        cells = row.find_all(["th", "td"], recursive=True)
        if not cells:
            continue
        texts = [" ".join(c.get_text(" ", strip=True).split()) for c in cells]
        label = " ".join(texts[:2]).lower()
        if all(term in label for term in required):
            values: list[float] = []
            for cell_text in texts[1:]:
                values.extend(_numbers(cell_text))
            return values
    return []


def _regex_values(section: str, label: str, stop_labels: tuple[str, ...]) -> list[float]:
    stops = "|".join(re.escape(x) for x in stop_labels)
    pattern = rf"{re.escape(label)}\s+(.*?)(?={stops}|$)"
    match = re.search(pattern, section, flags=re.IGNORECASE)
    return [] if not match else _numbers(match.group(1))


def parse_bom_daily_forecast_html(
    html: str,
    *,
    reference_date: date | None = None,
) -> pd.DataFrame:
    """Parse BOM Brisbane daily forecast HTML for official daily min/max temperatures."""
    ref = reference_date or _now_brisbane().date()
    soup = BeautifulSoup(html, "html.parser")
    output: list[dict] = []

    for heading in soup.find_all("h2"):
        target_date = _resolve_heading_date(heading.get_text(" ", strip=True), ref)
        if target_date is None:
            continue
        section = _section_text(heading)
        min_match = re.search(r"\bMin\s+(-?\d+(?:\.\d+)?)\s*°?\s*C?", section, re.I)
        max_match = re.search(r"\bMax\s+(-?\d+(?:\.\d+)?)\s*°?\s*C?", section, re.I)
        if not min_match or not max_match:
            continue

        wind_ranges = re.findall(
            r"(\d+(?:\.\d+)?)\s*(?:to|[-–—])\s*(\d+(?:\.\d+)?)\s*km/h",
            section,
            flags=re.I,
        )
        if wind_ranges:
            wind_estimate = float(np.mean([(float(a) + float(b)) / 2 for a, b in wind_ranges]))
        elif "light winds" in section.lower():
            wind_estimate = 5.0
        else:
            wind_estimate = np.nan

        output.append(
            {
                "date": target_date,
                "min_temp": float(min_match.group(1)),
                "max_temp": float(max_match.group(1)),
                "wind_speed_text_estimate": wind_estimate,
            }
        )

    if not output:
        raise WeatherFetchError("Could not parse Brisbane daily forecast values from the BOM page.")
    return pd.DataFrame(output).drop_duplicates("date").sort_values("date").reset_index(drop=True)


def parse_bom_detailed_forecast_html(
    html: str,
    *,
    reference_date: date | None = None,
) -> pd.DataFrame:
    """Parse BOM's 3-hourly Brisbane forecast and aggregate it to daily values."""
    ref = reference_date or _now_brisbane().date()
    soup = BeautifulSoup(html, "html.parser")
    output: list[dict] = []

    for heading in soup.find_all("h2"):
        target_date = _resolve_heading_date(heading.get_text(" ", strip=True), ref)
        if target_date is None:
            continue

        section = _section_text(heading)
        temps = _table_row_values(heading, ("air temperature",))
        humidity = _table_row_values(heading, ("relative humidity",))
        wind = _table_row_values(heading, ("wind speed", "km/h"))

        if not temps:
            temps = _regex_values(
                section,
                "Air temperature (°C)",
                ("Feels like", "Dew point temperature", "UV"),
            )
        if not humidity:
            humidity = _regex_values(
                section,
                "Relative humidity (%)",
                ("Forest fuel dryness factor", "Mixing height"),
            )

        # A few BOM renderings flatten km/h and knots into alternating pairs. If that
        # happens, keep the km/h values (the larger/every-first values in each pair).
        if len(wind) >= 14 and len(wind) % 2 == 0:
            paired = wind[::2]
            if paired and np.nanmedian(paired) >= np.nanmedian(wind[1::2]):
                wind = paired

        output.append(
            {
                "date": target_date,
                "detailed_min_temp": float(np.nanmin(temps)) if temps else np.nan,
                "detailed_max_temp": float(np.nanmax(temps)) if temps else np.nan,
                "wind_speed": float(np.nanmean(wind)) if wind else np.nan,
                "humidity": float(np.nanmean(humidity)) if humidity else np.nan,
                "detailed_points": int(max(len(temps), len(humidity), len(wind))),
            }
        )

    if not output:
        raise WeatherFetchError("Could not parse Brisbane 3-hourly forecast values from the BOM page.")
    return pd.DataFrame(output).drop_duplicates("date").sort_values("date").reset_index(drop=True)


def _combine_bom_forecasts(daily: pd.DataFrame, detailed: pd.DataFrame) -> pd.DataFrame:
    merged = daily.merge(detailed, on="date", how="left")
    merged["wind_speed"] = merged["wind_speed"].fillna(merged["wind_speed_text_estimate"])
    merged["min_temp"] = merged["min_temp"].fillna(merged.get("detailed_min_temp"))
    merged["max_temp"] = merged["max_temp"].fillna(merged.get("detailed_max_temp"))
    return merged[["date", "min_temp", "max_temp", "wind_speed", "humidity"]].copy()


def parse_open_meteo_forecast_json(payload: dict) -> pd.DataFrame:
    try:
        daily = payload["daily"]
        hourly = payload["hourly"]
    except (KeyError, TypeError) as exc:
        raise WeatherFetchError("Unexpected Open-Meteo forecast response structure.") from exc

    daily_df = pd.DataFrame(
        {
            "date": pd.to_datetime(daily["time"], errors="coerce"),
            "min_temp": pd.to_numeric(daily["temperature_2m_min"], errors="coerce"),
            "max_temp": pd.to_numeric(daily["temperature_2m_max"], errors="coerce"),
        }
    )
    hourly_df = pd.DataFrame(
        {
            "time": pd.to_datetime(hourly["time"], errors="coerce"),
            "humidity": pd.to_numeric(hourly["relative_humidity_2m"], errors="coerce"),
            "wind_speed": pd.to_numeric(hourly["wind_speed_10m"], errors="coerce"),
        }
    ).dropna(subset=["time"])
    hourly_df["date"] = hourly_df["time"].dt.normalize()
    agg = hourly_df.groupby("date", as_index=False).agg(
        humidity=("humidity", "mean"),
        wind_speed=("wind_speed", "mean"),
    )
    out = daily_df.merge(agg, on="date", how="left")
    return out[["date", "min_temp", "max_temp", "wind_speed", "humidity"]].sort_values("date")


def parse_open_meteo_history_json(payload: dict) -> pd.DataFrame:
    try:
        daily = payload["daily"]
        output = pd.DataFrame({
            "date": pd.to_datetime(daily["time"], errors="coerce"),
            "min_temp": pd.to_numeric(daily["temperature_2m_min"], errors="coerce"),
            "max_temp": pd.to_numeric(daily["temperature_2m_max"], errors="coerce"),
            "wind_speed": pd.to_numeric(daily["wind_speed_10m_mean"], errors="coerce"),
            "humidity": pd.to_numeric(daily["relative_humidity_2m_mean"], errors="coerce"),
        })
    except (KeyError, TypeError, ValueError) as exc:
        raise WeatherFetchError("Unexpected historical weather response structure.") from exc
    output["is_complete_day"] = True
    output["source"] = "Open-Meteo historical reanalysis (Brisbane coordinates)"
    return output.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)


def fetch_historical_weather_once(
    session: requests.Session, cache_dir: Path, *, progress: ProgressFn = None
) -> pd.DataFrame:
    """Download 2018-present Brisbane reanalysis once, then reuse the local cache."""
    csv_path = cache_dir / "brisbane_weather_history_2018.csv"
    if csv_path.exists():
        cached = pd.read_csv(csv_path)
        cached["date"] = pd.to_datetime(cached["date"], errors="coerce")
        return cached
    _progress(progress, "Retrieving one-time Brisbane historical weather archive from 2018...")
    end_date = _now_brisbane().date() - timedelta(days=5)
    payload = _get_json(session, OPEN_METEO_ARCHIVE_URL, params={
        "latitude": BRISBANE_LAT,
        "longitude": BRISBANE_LON,
        "start_date": "2018-01-01",
        "end_date": end_date.isoformat(),
        "daily": (
            "temperature_2m_min,temperature_2m_max,wind_speed_10m_mean,"
            "relative_humidity_2m_mean"
        ),
        "timezone": "Australia/Brisbane",
        "wind_speed_unit": "kmh",
    })
    history = parse_open_meteo_history_json(payload)
    cache_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write(csv_path, history.to_csv(index=False))
    _progress(progress, f"Saved {len(history):,} historical Brisbane weather days.")
    return history


def fetch_bom_observations(session: requests.Session | None = None) -> pd.DataFrame:
    session = session or _build_session()
    payload = _get_json(session, BOM_OBSERVATIONS_URL)
    return parse_bom_observation_json(payload)


def fetch_bom_forecast(session: requests.Session | None = None) -> pd.DataFrame:
    session = session or _build_session()
    daily_html = _get_text(session, BOM_DAILY_FORECAST_URL)
    reference_date = _now_brisbane().date()
    daily = parse_bom_daily_forecast_html(daily_html, reference_date=reference_date)
    try:
        detailed = parse_bom_detailed_forecast_html(_get_text(session, BOM_DETAILED_FORECAST_URL), reference_date=reference_date)
    except (requests.RequestException, WeatherFetchError):
        detailed = pd.DataFrame(columns=["date", "wind_speed", "humidity", "detailed_min_temp", "detailed_max_temp"])
        detailed["date"] = pd.to_datetime(detailed["date"])
    return _combine_bom_forecasts(daily, detailed).head(7).reset_index(drop=True)


def fetch_open_meteo_forecast(session: requests.Session | None = None) -> pd.DataFrame:
    session = session or _build_session()
    payload = _get_json(
        session,
        OPEN_METEO_FORECAST_URL,
        params={
            "latitude": BRISBANE_LAT,
            "longitude": BRISBANE_LON,
            "hourly": "relative_humidity_2m,wind_speed_10m",
            "daily": "temperature_2m_max,temperature_2m_min",
            "timezone": "Australia/Brisbane",
            "forecast_days": 7,
            "wind_speed_unit": "kmh",
        },
    )
    return parse_open_meteo_forecast_json(payload).head(7).reset_index(drop=True)


def _cache_paths(cache_dir: Path, stem: str) -> tuple[Path, Path]:
    return cache_dir / f"{stem}.csv", cache_dir / f"{stem}.meta.json"


def _atomic_write(path: Path, content: str):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(content)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _save_cache(
    df: pd.DataFrame,
    cache_dir: Path,
    stem: str,
    *,
    source: str,
    fetched_at: pd.Timestamp,
) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    csv_path, meta_path = _cache_paths(cache_dir, stem)
    # Observation feeds contain only ~72 hours. Upsert them so repeated fetches build
    # a durable daily training-weather history instead of discarding older days.
    output = df.copy()
    if stem == "brisbane_observations" and csv_path.exists():
        try:
            existing = pd.read_csv(csv_path)
            output = pd.concat([existing, output], ignore_index=True)
            output["date"] = pd.to_datetime(output["date"], errors="coerce")
            output = (
                output.dropna(subset=["date"])
                .drop_duplicates("date", keep="last")
                .sort_values("date")
                .reset_index(drop=True)
            )
        except Exception:
            pass
    _atomic_write(csv_path, output.to_csv(index=False))
    _atomic_write(meta_path, json.dumps({"source": source, "fetched_at": fetched_at.isoformat()}, indent=2))


def _load_cache(cache_dir: Path, stem: str) -> tuple[pd.DataFrame, str, pd.Timestamp] | None:
    csv_path, meta_path = _cache_paths(cache_dir, stem)
    if not csv_path.exists() or not meta_path.exists():
        return None
    try:
        df = pd.read_csv(csv_path)
        for col in ["date", "first_observation", "last_observation"]:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors="coerce")
        if "is_complete_day" in df.columns:
            df["is_complete_day"] = (
                df["is_complete_day"].astype(str).str.strip().str.lower().map(
                    {"true": True, "1": True, "yes": True, "false": False, "0": False, "no": False}
                ).fillna(False)
            )
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        fetched_at = pd.Timestamp(meta["fetched_at"])
        return df, str(meta.get("source", "cached weather data")), fetched_at
    except Exception:
        return None


FORECAST_FIELDS = ["min_temp", "max_temp", "wind_speed", "humidity"]


def cached_weather(cache: Path) -> BrisbaneWeatherBundle:
    obs = _load_cache(cache, "brisbane_observations")
    forecast = _load_cache(cache, "brisbane_forecast")
    hourly = _load_cache(cache, "brisbane_hourly")
    days = forecast[0] if forecast else pd.DataFrame()
    if not days.empty:
        days = days.loc[days["date"] >= pd.Timestamp(_now_brisbane().date())]
    return BrisbaneWeatherBundle(
        observations=obs[0] if obs else pd.DataFrame(), forecast=days,
        hourly=hourly[0] if hourly else pd.DataFrame(), fetched_at=pd.Timestamp(_now_brisbane()),
        observation_source=f"Cached {obs[1]} ({obs[2]:%Y-%m-%d %H:%M %Z})" if obs else "Unavailable",
        forecast_source=f"Cached {forecast[1]} ({forecast[2]:%Y-%m-%d %H:%M %Z})" if forecast and not days.empty else "Unavailable",
    )


def fetch_brisbane_weather(*, cache_dir: Path, progress: ProgressFn = None) -> BrisbaneWeatherBundle:
    """Refresh Brisbane observations and seven forecast days independently."""
    cache = Path(cache_dir)
    saved = cached_weather(cache)
    fetched_at = pd.Timestamp(_now_brisbane())
    observations, forecast, hourly = saved.observations, saved.forecast, saved.hourly
    observation_source, forecast_source = saved.observation_source, saved.forecast_source
    messages = []
    with _build_session() as session:
        _progress(progress, "Downloading BOM Brisbane station observations…")
        try:
            payload = _get_json(session, BOM_OBSERVATIONS_URL)
            daily = parse_bom_observation_json(payload)
            station = hourly_station_weather(parse_station_rows(payload))
            hourly = (pd.concat([hourly, station], ignore_index=True)
                      .assign(timestamp=lambda frame: pd.to_datetime(frame["timestamp"], utc=True))
                      .drop_duplicates("timestamp", keep="last").sort_values("timestamp"))
            _save_cache(hourly, cache, "brisbane_hourly", source="BOM station 94576", fetched_at=fetched_at)
        except (ValueError, KeyError, TypeError, OSError, requests.RequestException, WeatherFetchError) as error:
            daily = pd.DataFrame()
            messages.append(f"BOM observations unavailable: {error}")

        _progress(progress, "Loading Brisbane historical weather archive…")
        try:
            archive = fetch_historical_weather_once(session, cache, progress=progress)
        except (ValueError, KeyError, TypeError, OSError, requests.RequestException, WeatherFetchError) as error:
            archive = pd.DataFrame()
            messages.append(f"Historical reanalysis unavailable: {error}")

        if not daily.empty or not archive.empty:
            observations = pd.concat([archive, observations, daily], ignore_index=True)
            # Prefer complete station days. A partial station day cannot replace a full day.
            observations = observations.sort_values("is_complete_day", kind="stable")
            observations = observations.drop_duplicates("date", keep="last").sort_values("date")
            observation_source = ("BOM station 94576" if not daily.empty else saved.observation_source)
            if not archive.empty:
                observation_source += " + historical reanalysis" if not daily.empty or not saved.observations.empty else ""
                if daily.empty and saved.observations.empty:
                    observation_source = "Open-Meteo historical reanalysis"
            _save_cache(observations, cache, "brisbane_observations", source=observation_source, fetched_at=fetched_at)

        _progress(progress, "Downloading the BOM Brisbane forecast…")
        today = pd.Timestamp(fetched_at.date())
        days = pd.date_range(today, periods=7, name="date")
        try:
            official = fetch_bom_forecast(session).set_index("date").reindex(days)[FORECAST_FIELDS]
        except (ValueError, KeyError, TypeError, OSError, requests.RequestException, WeatherFetchError) as error:
            official = pd.DataFrame(index=days, columns=FORECAST_FIELDS, dtype=float)
            messages.append(f"BOM forecast unavailable: {error}")
        combined = official
        source = "BOM Brisbane forecast"
        if official.isna().any().any():
            _progress(progress, "Checking Open-Meteo for missing forecast values…")
            try:
                fallback = fetch_open_meteo_forecast(session).set_index("date").reindex(days)[FORECAST_FIELDS]
                combined = official.fillna(fallback)
                if (official.isna() & fallback.notna()).any().any():
                    source = "Open-Meteo forecast (BOM fallback)" if official.isna().all().all() else "BOM forecast + Open-Meteo gap fill"
            except (ValueError, KeyError, TypeError, OSError, requests.RequestException, WeatherFetchError) as error:
                messages.append(f"Open-Meteo forecast unavailable: {error}")
        live = combined.dropna(how="all").reset_index()
        if not live.empty:
            forecast = live
            forecast_source = source
            _save_cache(forecast, cache, "brisbane_forecast", source=source, fetched_at=fetched_at)
        if len(forecast) < 7 or forecast.reindex(columns=FORECAST_FIELDS).isna().any().any():
            messages.append("The forecast has incomplete coverage. Blank values indicate unavailable inputs.")

    if observations.empty and forecast.empty and hourly.empty:
        raise WeatherFetchError("No Brisbane weather could be downloaded and no local cache is available. " + " ".join(messages))
    return BrisbaneWeatherBundle(observations, forecast, hourly, observation_source, forecast_source, fetched_at, messages)


def merge_hourly_observations(records, hourly):
    """Match the start of completed station hours to demand timestamps in UTC."""
    if hourly.empty:
        return records, 0
    station = hourly.copy()
    station["timestamp"] = pd.to_datetime(station["timestamp"], utc=True, errors="coerce")
    valid = station.dropna(subset=["timestamp", "temperature_c"]).drop_duplicates("timestamp", keep="last")
    temperatures = valid.set_index("timestamp")["temperature_c"]
    updated = []
    count = 0
    for row in records:
        temperature = temperatures.get(row["timestampValue"])
        if temperature is None or not np.isfinite(temperature):
            updated.append(row)
        else:
            updated.append({**row, "temperature_c": float(temperature), "heating_degree_c": None})
            count += 1
    return updated, count
