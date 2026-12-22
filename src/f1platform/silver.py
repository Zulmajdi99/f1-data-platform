"""Silver layer: read the newest bronze files and turn them into clean, typed tables."""
import json
from pathlib import Path

import pandas as pd

from f1platform.bronze import BRONZE_ROOT


# ---------- Reading bronze ----------

def partition_folder(source, endpoint, partitions, root=None):
    """Build the shelf path, e.g. bronze/jolpica/results/season=2024."""
    root = Path(root) if root is not None else BRONZE_ROOT
    folder = root / source / endpoint
    for key, value in partitions.items():
        folder = folder / f"{key}={value}"
    return folder


def latest_bronze_file(source, endpoint, partitions, root=None):
    """Return the newest bronze file on a shelf (filenames are UTC timestamps)."""
    folder = partition_folder(source, endpoint, partitions, root)
    files = sorted(folder.glob("*.json"))  # *.json skips any half-written .tmp files
    if not files:
        raise FileNotFoundError(f"No bronze files in {folder}")
    return files[-1]


def read_bronze(path):
    """Open one bronze file and return (metadata, data)."""
    envelope = json.loads(Path(path).read_text(encoding="utf-8"))
    return envelope["metadata"], envelope["data"]


def load_latest(source, endpoint, partitions, root=None):
    """Find the newest bronze file on a shelf and read it."""
    path = latest_bronze_file(source, endpoint, partitions, root)
    metadata, data = read_bronze(path)
    return path, metadata, data


# ---------- Shared cleaning helpers ----------

def lap_time_to_seconds(text):
    """'1:32.608' -> 92.608, '58.1' -> 58.1, '1:31:44.742' -> 5504.742, missing or '' -> NaN."""
    if pd.isna(text) or str(text).strip() == "":
        return float("nan")
    seconds = 0.0
    for part in str(text).split(":"):
        seconds = seconds * 60 + float(part)
    return seconds


def tidy(raw, columns, ints=(), floats=(), dates=(), lap_times=()):
    """Keep and rename the wanted columns, then give each one its proper type.

    columns: {bronze name: silver name}. Columns missing in bronze become empty.
    ints / floats / dates / lap_times: silver column names of that type.
    Every other column becomes text.
    """
    df = raw.reindex(columns=list(columns)).rename(columns=columns)
    for col in df.columns:
        if col in ints:
            df[col] = pd.to_numeric(df[col]).astype("Int64")
        elif col in floats:
            df[col] = pd.to_numeric(df[col]).astype("float64")
        elif col in dates:
            df[col] = pd.to_datetime(df[col], format="%Y-%m-%d")
        elif col in lap_times:
            df[col] = df[col].map(lap_time_to_seconds).astype("float64")
        else:
            df[col] = df[col].astype("str")
    return df


# ---------- Race results and sprint results (same shape) ----------

RESULTS_COLUMNS = {
    "season": "season",
    "round": "round",
    "Driver.driverId": "driver_id",
    "Driver.code": "driver_code",
    "number": "car_number",          # race-time car number (not permanentNumber!)
    "Constructor.constructorId": "constructor_id",
    "grid": "grid",                   # 0 = started from pit lane
    "position": "position",
    "positionText": "position_text",  # "1", "R" retired, "D" disqualified, ...
    "points": "points",
    "laps": "laps",
    "status": "status",
    "Time.millis": "race_time_ms",
    "FastestLap.rank": "fastest_lap_rank",
    "FastestLap.lap": "fastest_lap_number",
    "FastestLap.Time.time": "fastest_lap_seconds",
    "FastestLap.AverageSpeed.speed": "fastest_lap_avg_speed_kph",
}
RESULTS_INTS = ["season", "round", "car_number", "grid", "position", "laps",
                "race_time_ms", "fastest_lap_rank", "fastest_lap_number"]
RESULTS_FLOATS = ["points", "fastest_lap_avg_speed_kph"]


def results_to_frame(races, record_path="Results"):
    """One row per driver per race. Use record_path="SprintResults" for sprints."""
    raw = pd.json_normalize(races, record_path=record_path, meta=["season", "round"])
    df = tidy(raw, RESULTS_COLUMNS, ints=RESULTS_INTS, floats=RESULTS_FLOATS,
              lap_times=["fastest_lap_seconds"])
    return df.sort_values(["season", "round", "position"]).reset_index(drop=True)


def sprint_to_frame(races):
    """Sprint results look exactly like race results, just under another key."""
    return results_to_frame(races, record_path="SprintResults")


# ---------- Qualifying ----------

QUALIFYING_COLUMNS = {
    "season": "season",
    "round": "round",
    "Driver.driverId": "driver_id",
    "number": "car_number",
    "Constructor.constructorId": "constructor_id",
    "position": "position",
    "Q1": "q1_seconds",
    "Q2": "q2_seconds",   # empty if knocked out in Q1
    "Q3": "q3_seconds",   # empty if knocked out in Q1 or Q2
}


def qualifying_to_frame(races):
    """One row per driver per qualifying session, lap times in seconds."""
    raw = pd.json_normalize(races, record_path="QualifyingResults", meta=["season", "round"])
    df = tidy(raw, QUALIFYING_COLUMNS, ints=["season", "round", "car_number", "position"],
              lap_times=["q1_seconds", "q2_seconds", "q3_seconds"])
    return df.sort_values(["season", "round", "position"]).reset_index(drop=True)


# ---------- Race schedule (fixes Jolpica's local date + UTC time mix) ----------

RACES_COLUMNS = {
    "season": "season",
    "round": "round",
    "raceName": "race_name",
    "Circuit.circuitId": "circuit_id",
    "Circuit.Location.long": "longitude",
    "date": "race_date_local",   # Jolpica gives the LOCAL calendar date...
    "time": "race_time_utc",     # ...but the time in UTC ("06:00:00Z"); missing for old seasons
}


def races_to_frame(races):
    """One row per race. race_start_utc fixes Jolpica's local-date + UTC-time mix."""
    raw = pd.json_normalize(races)
    df = tidy(raw, RACES_COLUMNS, ints=["season", "round"], floats=["longitude"])
    longitude = df.pop("longitude")

    # 1. Glue local date + UTC time (can be one day off, e.g. Las Vegas)
    glued = pd.to_datetime(df["race_date_local"] + " " + df.pop("race_time_utc"),
                           format="%Y-%m-%d %H:%M:%SZ", utc=True)
    df["race_date_local"] = pd.to_datetime(df["race_date_local"], format="%Y-%m-%d")

    # 2. Sun clock: 15 degrees of longitude ~ 1 hour. Estimate the local calendar day.
    sun_offset = pd.to_timedelta(longitude / 15, unit="h")
    approx_local_day = (glued + sun_offset).dt.tz_localize(None).dt.normalize()

    # 3. If the estimate disagrees with Jolpica's local date, shift by the difference (0 or +-1 day)
    day_fix = df["race_date_local"] - approx_local_day
    df["race_start_utc"] = glued + day_fix

    return df.sort_values(["season", "round"]).reset_index(drop=True)


# ---------- Simple lookup tables (no nesting) ----------

DRIVERS_COLUMNS = {
    "driverId": "driver_id",
    "code": "driver_code",
    "permanentNumber": "permanent_number",   # CURRENT number, not the historical one
    "givenName": "given_name",
    "familyName": "family_name",
    "dateOfBirth": "date_of_birth",
    "nationality": "nationality",
}

CONSTRUCTORS_COLUMNS = {
    "constructorId": "constructor_id",
    "name": "constructor_name",
    "nationality": "nationality",
}

CIRCUITS_COLUMNS = {
    "circuitId": "circuit_id",
    "circuitName": "circuit_name",
    "Location.locality": "locality",
    "Location.country": "country",
    "Location.lat": "latitude",
    "Location.long": "longitude",
}


def drivers_to_frame(records):
    df = tidy(pd.json_normalize(records), DRIVERS_COLUMNS,
              ints=["permanent_number"], dates=["date_of_birth"])
    return df.sort_values("driver_id").reset_index(drop=True)


def constructors_to_frame(records):
    df = tidy(pd.json_normalize(records), CONSTRUCTORS_COLUMNS)
    return df.sort_values("constructor_id").reset_index(drop=True)


def circuits_to_frame(records):
    df = tidy(pd.json_normalize(records), CIRCUITS_COLUMNS, floats=["latitude", "longitude"])
    return df.sort_values("circuit_id").reset_index(drop=True)
