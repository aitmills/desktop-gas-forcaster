"""File import and local run storage."""

import csv
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import duckdb
import pandas as pd

from model_runner import finite

DATA = Path(os.environ.get("UDW_DATA_DIR", Path(os.getenv("LOCALAPPDATA", Path.home())) / "UnifiedDemandWorkbench" / "data"))
ALIASES = {
    "timestamp": r"(?:^|_)(timestamp|datetime|date_time|time|date)(?:$|_)",
    "demand": r"demand|load|usage|energy|consumption|(?:^|_)mw(h)?(?:$|_)|^value$",
    "temperature_c": r"^(temperature(?:_c)?|temp(?:_c)?|dry_bulb)$",
    "event_state": r"^(event_state|eventstate|state|event|on_off|operating_status)$",
    "series_id": r"^(series_id|site_id|connection_id|zone_id)$",
}


def open_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        headers = reader.fieldnames or []
        canonical = {re.sub(r"\W+", "_", header.strip().lower()): header for header in headers}
        mapping = {}
        for key, pattern in ALIASES.items():
            name = key if key in canonical else next((header for header in canonical if re.search(pattern, header)), None)
            if name is not None:
                mapping[key] = canonical[name]
        if not {"timestamp", "demand"} <= mapping.keys():
            raise ValueError("Use a CSV with timestamp and demand columns. Temperature, event state and series ID are optional.")
        groups, rejected = {}, 0
        for row in reader:
            if not any(row.get(header) for header in headers):
                continue
            values = {key: (row.get(column) or "").strip() for key, column in mapping.items()}
            timestamp = pd.to_datetime(values["timestamp"], utc=True, errors="coerce")
            demand = finite(values["demand"].replace(",", ""), None)
            if pd.isna(timestamp) or demand is None:
                rejected += 1
                continue
            temperature = finite(values.get("temperature_c"), None)
            state = finite(values.get("event_state"), None)
            heating = finite(row.get(canonical.get("heating_degree_c")), None)
            series = values.get("series_id") or "default"
            groups.setdefault(series, []).append({
                "timestamp": timestamp.isoformat().replace("+00:00", "Z"), "timestampValue": timestamp,
                "demand": demand, "temperature_c": temperature, "event_state": int(state > 0) if state is not None else None,
                "heating_degree_c": heating, "series_id": series,
            })
    if not groups:
        raise ValueError("No valid timestamp/demand observations were found.")
    for rows in groups.values():
        rows.sort(key=lambda row: row["timestampValue"])
    return groups, mapping, rejected


def write_csv(path, records):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def save_run(dataset, runs, root=DATA):
    stamp = datetime.now(timezone.utc)
    run_id = f"{stamp:%Y%m%dT%H%M%S%fZ}-{uuid4().hex[:8]}"
    directory = root / "runs"
    directory.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schemaVersion": 1, "runId": run_id, "createdAt": stamp.isoformat(), "dataset": dataset,
        "horizonHours": runs[0]["horizon"],
        "storage": {"predictions": "predictions.parquet", "format": "Apache Parquet", "compression": "Zstandard"},
        "runs": [{**{key: run[key] for key in ("id", "name", "family", "backend", "horizon", "metrics")},
                  "createdAt": run.get("createdAt", stamp.isoformat()), "predictionRows": len(run["points"])} for run in runs],
    }
    frame = pd.DataFrame({"run_id": run_id, "model_id": run["id"], "model_name": run["name"], **point}
                         for run in runs for point in run["points"])
    for column in ("probability_on", "observed_state"):
        if column in frame:
            frame[column] = frame[column].astype(float)
    with TemporaryDirectory(prefix=".pending-", dir=directory) as temporary:
        pending = Path(temporary)
        with duckdb.connect(":memory:") as connection:
            connection.from_df(frame).write_parquet(str(pending / "predictions.parquet"), compression="zstd")
        (pending / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        pending.rename(directory / run_id)
    return run_id


def read_manifest(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def run_history(root=DATA):
    entries = []
    for path in (root / "runs").glob("*/manifest.json"):
        if path.parent.name.startswith("."):
            continue
        try:
            data = read_manifest(path)
            entries.append((path, data["createdAt"], data.get("dataset", {}).get("name", "Dataset"), len(data["runs"])))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return sorted(entries, key=lambda entry: entry[1], reverse=True)


def load_run(path):
    manifest = read_manifest(path)
    file_name = manifest.get("storage", {}).get("predictions")
    if (file_name == "predictions.parquet" and not (path.parent / file_name).is_file()
            and (path.parent / "predictions.jsonl").is_file()):
        # Early builds could leave the JSONL sidecar when Parquet conversion failed.
        file_name = "predictions.jsonl"
    if file_name == "predictions.parquet":
        with duckdb.connect(":memory:") as connection:
            relation = connection.read_parquet(str(path.parent / file_name))
            fields = ["model_id", "timestamp", "actual", "predicted"]
            fields.extend(column if column in relation.columns else "NULL" for column in ("probability_on", "observed_state"))
            predictions = relation.project(", ".join(fields)).fetchall()
    elif file_name == "predictions.jsonl":
        with (path.parent / file_name).open(encoding="utf-8-sig") as stream:
            rows = (json.loads(line) for line in stream if line.strip())
            predictions = [(row["model_id"], row["timestamp"], row["actual"], row["predicted"],
                            row.get("probability_on"), row.get("observed_state")) for row in rows]
    else:
        raise ValueError("This run uses an unsupported prediction format.")
    by_model = {}
    for model, timestamp, actual, predicted, probability, state in predictions:
        point = {"timestamp": str(timestamp), "actual": actual, "predicted": predicted}
        if probability is not None:
            point.update(probability_on=probability, observed_state=state)
        by_model.setdefault(model, []).append(point)
    for run in manifest["runs"]:
        run["points"] = sorted(by_model.get(run["id"], []), key=lambda point: point["timestamp"])
    return manifest
