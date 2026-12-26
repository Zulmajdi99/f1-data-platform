"""Silver layer: read the newest bronze files and turn them into clean, typed tables."""
import hashlib
import json
from pathlib import Path

import pandas as pd

from f1platform.bronze import BRONZE_ROOT
from f1platform.checks import check_jolpica_season, raise_if_failed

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


def tidy(raw, columns, ints=(), floats=(), dates=(), lap_times=(), bools=(), timestamps=()):
    """Keep and rename the wanted columns, then give each one its proper type.

    columns: {bronze name: silver name}. Columns missing in bronze become empty.
    ints / floats / dates / lap_times / bools / timestamps: silver column names of that type.
    Every other column becomes text.
    """
    df = raw.reindex(columns=list(columns)).rename(columns=columns)
    for col in df.columns:
        if col in ints:
            df[col] = pd.to_numeric(df[col]).astype("Int64")
        elif col in floats:
            df[col] = pd.to_numeric(df[col]).astype("float64")
        elif col in dates:
            df[col] = pd.to_datetime(df[col], format="%Y-%m-%d").astype("datetime64[us]")
        elif col in lap_times:
            df[col] = df[col].map(lap_time_to_seconds).astype("float64")
        elif col in bools:
            df[col] = df[col].astype("boolean")   # True / False / empty
        elif col in timestamps:
            # "ISO8601" accepts times both with and without fractions of a second
            df[col] = pd.to_datetime(df[col], format="ISO8601", utc=True).astype("datetime64[us, UTC]")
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


# ---------- Race schedule ----------

RACES_COLUMNS = {
    "season": "season",
    "round": "round",
    "raceName": "race_name",
    "Circuit.circuitId": "circuit_id",
    "Circuit.Location.long": "longitude",
    "date": "race_date_local",   # Jolpica gives the UTC date; we turn it into the local date below
    "time": "race_time_utc",     # "06:00:00Z"; missing for old seasons
}

# Mistakes in Jolpica, found by comparing with OpenF1. {(season, round, wrong start): right start}
# The wrong value is part of the key, so nothing happens once Jolpica repairs it.
START_CORRECTIONS = {
    (2024, 22, "2024-11-23 06:00:00Z"): "2024-11-24 06:00:00Z",   # Las Vegas: local date, UTC time
}


def races_to_frame(races):
    """One row per race, with the exact start in UTC and the calendar date at the track."""
    raw = pd.json_normalize(races)
    df = tidy(raw, RACES_COLUMNS, ints=["season", "round"], floats=["longitude"])
    longitude = df.pop("longitude")

    # 1. Glue date + time, and repair the known mistakes
    given = df["race_date_local"] + " " + df.pop("race_time_utc")
    fixed = [START_CORRECTIONS.get((season, round_, text), text)
             for season, round_, text in zip(df["season"], df["round"], given, strict=True)]
    start = pd.to_datetime(pd.Series(fixed, index=df.index, dtype="str"),
                           format="%Y-%m-%d %H:%M:%SZ", utc=True)
    df["race_start_utc"] = start.astype("datetime64[us, UTC]")   # fixed unit = stable schema

    # 2. Sun clock: 15 degrees of longitude ~ 1 hour. Gives the calendar day at the track.
    sun_offset = pd.to_timedelta(longitude / 15, unit="h")
    local_day = (start + sun_offset).dt.tz_localize(None).dt.normalize()
    given_day = pd.to_datetime(df["race_date_local"], format="%Y-%m-%d")
    df["race_date_local"] = local_day.fillna(given_day).astype("datetime64[us]")   # no time? keep the date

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


# ---------- Writing silver (Parquet) ----------

SILVER_ROOT = BRONZE_ROOT.parent / "silver"   # data/silver, next to data/bronze
SILVER_FILENAME = "part.parquet"              # fixed name: a rerun replaces it


def silver_path(source, table, partitions, root=None):
    """e.g. data/silver/jolpica/results/season=2024/part.parquet"""
    root = Path(root) if root is not None else SILVER_ROOT
    folder = root / source / table
    for key, value in partitions.items():
        folder = folder / f"{key}={value}"
    return folder / SILVER_FILENAME


def write_silver(df, source, table, partitions, root=None):
    """Save a clean table as Parquet. Unlike bronze, silver may be replaced:
    it can always be rebuilt from bronze."""
    path = silver_path(source, table, partitions, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)   # write the full file first...
    tmp.replace(path)                  # ...then swap it in (never a half-written file)
    return path


def read_silver(source, table, partitions, root=None):
    """Read a silver table back into pandas."""
    return pd.read_parquet(silver_path(source, table, partitions, root))


JOLPICA_BUILDERS = {
    "results": results_to_frame,
    "sprint": sprint_to_frame,
    "qualifying": qualifying_to_frame,
    "races": races_to_frame,
    "drivers": drivers_to_frame,
    "constructors": constructors_to_frame,
    "circuits": circuits_to_frame,
}


def build_jolpica_season(season, bronze_root=None, silver_root=None):
    """Bronze -> checks -> silver for one Jolpica season.
    Writes nothing at all if any check fails. Returns {table: silver path}."""
    partitions = {"season": season}

    # 1. Build every table in memory
    tables = {}
    for table, build in JOLPICA_BUILDERS.items():
        _, _, data = load_latest("jolpica", table, partitions, bronze_root)
        tables[table] = build(data)

    # 2. Quality gate: stop here if anything looks wrong
    raise_if_failed(check_jolpica_season(tables), "jolpica", season)

    # 3. Only now write silver
    return {table: write_silver(df, "jolpica", table, partitions, silver_root)
            for table, df in tables.items()}


# ---------- Proof helpers ----------

def file_sha256(path):
    """Fingerprint of a file's exact bytes. Same bytes -> same fingerprint."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
