"""Public GBB connection flows, cached as queryable Parquet snapshots."""

import io
import json
import re
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import duckdb
import pandas as pd
import requests

from .brisbane_weather import _atomic_write, _build_session

BASE = "https://nemweb.com.au/Reports/CURRENT/GBB/"
RECENT = "GasBBPipelineConnectionFlowLast31.CSV"
MAPPING = "GasBBDemandZonesPipelineConnectionPointMapping.csv"
ARCHIVE = re.compile(r"GasBBPipelineConnectionFlow_\d{4}_\d{4}\.zip", re.I)
KNOWN_ARCHIVES = ("GasBBPipelineConnectionFlow_2018_2023.zip", "GasBBPipelineConnectionFlow_2023_2028.zip")
KEY = ["facility_id", "point_id", "direction"]
POINT_COLUMNS = ["FacilityName", "FacilityId", "ConnectionPointName", "ConnectionPointId", "FlowDirection", "State"]
FLOW_COLUMNS = ["GasDate", *POINT_COLUMNS, "ActualQuantity", "Quality", "LastUpdated"]
RENAMES = dict(zip(POINT_COLUMNS, ["pipeline", "facility_id", "point", "point_id", "direction", "state"]))


def gas_dates(values):
    text = values.astype("string").str.strip().str[:10].str.replace("-", "/", regex=False)
    first = pd.to_datetime(text, format="%Y/%m/%d", errors="coerce")
    return first.fillna(pd.to_datetime(text, format="%d/%m/%Y", errors="coerce"))


def parse_flows(stream):
    raw = pd.read_csv(stream, usecols=lambda col: col in FLOW_COLUMNS,
                      dtype={"FacilityId": "string", "ConnectionPointId": "string"}, encoding="utf-8-sig")
    raw = raw.rename(columns=RENAMES)
    raw["day"] = gas_dates(raw.pop("GasDate"))
    raw["quantity"] = pd.to_numeric(raw.pop("ActualQuantity"), errors="coerce")
    raw["updated"] = pd.to_datetime(raw.pop("LastUpdated"), format="mixed", errors="coerce", yearfirst=True)
    raw["quality"] = raw.pop("Quality").astype("string").str.strip().str.upper()
    raw["quantity"] = raw["quantity"].where(~raw["quality"].isin(["NIL", "NOT AVAILABLE", "OOR"]))
    for key in (*KEY, "state"):
        raw[key] = raw[key].astype("string").str.strip().str.upper()
    return raw.dropna(subset=["day", *KEY])


def payload(response, name):
    if name == MAPPING:
        frame = pd.read_csv(io.BytesIO(response.content), dtype={"FacilityId": "string", "ConnectionPointId": "string"})
        return frame.rename(columns=RENAMES)
    if name.lower().endswith(".zip"):
        with ZipFile(io.BytesIO(response.content)) as archive:
            frames = []
            for member in archive.namelist():
                if member.lower().endswith(".csv"):
                    with archive.open(member) as stream:
                        frames.append(parse_flows(stream))
        if not frames:
            raise ValueError("The AEMO ZIP contains no CSV data.")
        return pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]
    return parse_flows(io.BytesIO(response.content))


def parquet_path(root, name):
    return root / (Path(name).stem.lower() + ".parquet")


def refresh(root, progress=lambda text: None):
    root.mkdir(parents=True, exist_ok=True)
    metadata = root / "sources.json"
    try:
        sources = json.loads(metadata.read_text(encoding="utf-8")) if metadata.is_file() else {}
    except (OSError, ValueError):
        sources = {}
    today = date.today()
    errors, downloaded = [], []
    with _build_session() as session:
        try:
            index = session.get(BASE, timeout=(5, 15))
            index.raise_for_status()
            archives = sorted(set(ARCHIVE.findall(index.text))) or list(KNOWN_ARCHIVES)
        except requests.RequestException:
            archives = list(KNOWN_ARCHIVES)
        for name in (RECENT, MAPPING, *archives):
            target = parquet_path(root, name)
            info = sources.get(name, {}) if target.is_file() else {}
            previous = info.get("modified")
            # The rolling feed covers new days and recent corrections. Refresh the large
            # overlap archive monthly, or immediately when a long offline gap needs backfill.
            if (name in archives and info.get("checked", "") >= (today - timedelta(days=25)).isoformat()
                    and sources.get(RECENT, {}).get("prior_latest", "") >= (today - timedelta(days=27)).isoformat()):
                continue
            progress(f"Checking AEMO • {name}")
            try:
                response = session.get(BASE + name, headers={"If-Modified-Since": previous} if previous else {}, timeout=(8, 75))
                if response.status_code == 304 and target.is_file():
                    info["checked"] = today.isoformat()
                    if name == RECENT:
                        info["prior_latest"] = info.get("latest", "")
                    continue
                response.raise_for_status()
                if (previous and response.headers.get("Last-Modified") == previous and name != RECENT):
                    info["checked"] = today.isoformat()
                    continue
                frame = payload(response, name)
                if frame.empty:
                    raise ValueError("AEMO returned no usable records.")
                if name != MAPPING:
                    frame = frame.sort_values("updated", na_position="first").drop_duplicates(["day", *KEY], keep="last")
                    # Keep accumulated recent revisions even after dates leave the 31-day window.
                    if name == RECENT and target.is_file():
                        with duckdb.connect() as connection:
                            old = connection.read_parquet(str(target)).df()
                        frame = pd.concat([old, frame], ignore_index=True).sort_values("updated", kind="stable", na_position="first")
                        frame = frame.drop_duplicates(["day", *KEY], keep="last")
                    info.update(prior_latest=info.get("latest", ""), latest=frame["day"].max().date().isoformat())
                elif not set([*KEY, "DemandZone", "state"]).issubset(frame):
                    raise ValueError("AEMO demand-zone mapping format changed.")
                with TemporaryDirectory(dir=root) as temporary:
                    staged = Path(temporary) / "data.parquet"
                    with duckdb.connect() as connection:
                        connection.from_df(frame).write_parquet(str(staged), compression="zstd")
                    staged.replace(target)
                info.update(modified=response.headers.get("Last-Modified"), checked=today.isoformat())
                sources[name] = info
                downloaded.append(name)
            except Exception as error:
                errors.append(f"{name}: {error}")
                progress(f"AEMO source unavailable • {name}")
    _atomic_write(metadata, json.dumps(sources, indent=2))
    return downloaded, errors


class FlowStore:
    def __init__(self, root):
        self.root = root

    def query(self, sql, parameters=()):
        paths = [str(path) for path in sorted(self.root.glob("gasbbpipelineconnectionflow*.parquet"))]
        if not paths:
            return pd.DataFrame()
        with duckdb.connect() as connection:
            connection.read_parquet(paths, filename=True).create_view("snapshots")
            connection.execute("""
                CREATE VIEW flow AS SELECT * EXCLUDE (filename) FROM snapshots
                QUALIFY row_number() OVER (PARTITION BY day, facility_id, point_id, direction
                  ORDER BY updated DESC NULLS LAST, filename DESC) = 1
            """)
            return connection.execute(sql, parameters).df()

    def catalogue(self):
        return self.query("""
            SELECT facility_id, point_id, direction, arg_max(pipeline, day) pipeline,
                   arg_max(point, day) point, arg_max(state, day) state,
                   min(day) first_day, max(day) last_day, max(day) FILTER (WHERE quantity IS NOT NULL) latest_valid
            FROM flow GROUP BY facility_id, point_id, direction ORDER BY state, pipeline, point
        """)

    def history(self, key):
        return self.query("""SELECT day, quantity, quality FROM flow WHERE facility_id=? AND point_id=?
                             AND direction=? ORDER BY day""", key)

    def mapped_history(self, since):
        path = parquet_path(self.root, MAPPING)
        if not path.is_file():
            raise ValueError("Download the AEMO demand-zone mapping before building an East Coast forecast.")
        return self.query("""
            SELECT f.day, m.facility_id, m.point_id, m.direction, m.pipeline, m.state,
                   f.quantity, f.quality
            FROM (SELECT DISTINCT facility_id, point_id, upper(direction) direction, pipeline, state
                  FROM read_parquet(?) WHERE upper(state) IN ('ACT','NSW','NT','QLD','SA','TAS','VIC')) m
            LEFT JOIN (SELECT * FROM flow WHERE day >= ?) f USING (facility_id, point_id, direction)
            ORDER BY m.facility_id, m.point_id, m.direction, f.day
        """, (str(path), since))
