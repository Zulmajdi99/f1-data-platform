"""Telemetry: about 4 readings per second of speed, throttle, brake, gear, RPM and DRS.

It is big, so we land it only for chosen races and drivers: one bronze file per driver.
"""
import logging
from pathlib import Path

import pandas as pd

from f1platform.bronze import read_manifest, write_bronze
from f1platform.checks import check_telemetry, raise_if_failed
from f1platform.extractors.openf1 import get_car_data
from f1platform.http_client import HttpClient
from f1platform.silver import load_latest, read_silver, tidy, write_silver

logger = logging.getLogger(__name__)

# ---------- API -> bronze ----------


def landed_drivers(manifest: list[dict], session_key: int) -> set[int]:
    """Car numbers whose telemetry for this session is already in bronze."""
    return {
        entry["partitions"]["driver_number"] for entry in manifest
        if entry["source"] == "openf1" and entry["endpoint"] == "car_data"
        and entry["partitions"]["session_key"] == session_key
        and entry["record_count"] > 0          # an empty answer means "try again next time"
    }


def land_telemetry(client: HttpClient, year: int, session_key: int,
                   driver_numbers: list[int]) -> list[Path]:
    """Save telemetry to bronze, skipping drivers we already have. Returns the new file paths."""
    have = landed_drivers(read_manifest(), session_key)
    paths = []
    for number in driver_numbers:
        if number in have:
            logger.info("Car %s is already in bronze, skipped", number)
            continue
        records = get_car_data(client, session_key, number)
        paths.append(write_bronze(
            records, "openf1", "car_data",
            {"year": year, "session_key": session_key, "driver_number": number},
            params={"session_key": session_key, "driver_number": number}))
        logger.info("Landed telemetry of car %s: %d records", number, len(records))
    return paths


# ---------- Bronze -> silver ----------

CAR_DATA_COLUMNS = {
    "session_key": "session_key",
    "driver_number": "driver_number",
    "date": "sample_time_utc",
    "speed": "speed_kph",
    "throttle": "throttle_pct",
    "brake": "brake_pct",        # only 0 or 100: pressed or not
    "n_gear": "gear",            # 0 = neutral
    "rpm": "rpm",
    "drs": "drs_code",           # 10, 12, 14 = the rear wing is open
}


def lap_windows(laps):
    """Start and end time of every lap. A lap that was never finished is left out."""
    laps = laps.dropna(subset=["lap_start_utc"]).sort_values(["driver_number", "lap_start_utc"])
    end = laps["lap_start_utc"] + pd.to_timedelta(laps["lap_seconds"], unit="s")
    next_start = laps.groupby("driver_number")["lap_start_utc"].shift(-1)
    windows = laps[["driver_number", "lap_number", "lap_start_utc"]].copy()
    # No lap time (often lap 1)? Then the lap ends when the next one starts.
    windows["lap_end_utc"] = end.fillna(next_start).astype("datetime64[us, UTC]")
    return windows.dropna(subset=["lap_end_utc"])


def telemetry_to_frame(records, laps):
    """One row per reading, only during laps, with lap number, time and distance in the lap."""
    df = tidy(
        pd.DataFrame(records), CAR_DATA_COLUMNS,
        ints=["session_key", "driver_number", "speed_kph", "throttle_pct", "brake_pct",
              "gear", "rpm", "drs_code"],
        timestamps=["sample_time_utc"],
    )

    # 1. Impossible values (e.g. throttle 104, gear 75) are sensor glitches: make them empty.
    df["throttle_pct"] = df["throttle_pct"].where(df["throttle_pct"].between(0, 100))
    df["brake_pct"] = df["brake_pct"].where(df["brake_pct"].isin([0, 100]))
    df["gear"] = df["gear"].where(df["gear"].between(0, 8))

    # 2. Give every reading its lap: the latest lap that had already started.
    df = pd.merge_asof(
        df.sort_values("sample_time_utc"),
        lap_windows(laps).sort_values("lap_start_utc"),
        left_on="sample_time_utc", right_on="lap_start_utc", by="driver_number",
    )
    # Drop readings outside any lap: on the grid, before the start, after the finish.
    df = df[df["sample_time_utc"] < df["lap_end_utc"]].reset_index(drop=True)

    # 3. Distance = speed x time, added up from the start of each lap.
    df["lap_time_s"] = (df["sample_time_utc"] - df["lap_start_utc"]).dt.total_seconds()
    lap = df.groupby(["driver_number", "lap_number"])
    step_seconds = lap["lap_time_s"].diff().fillna(df["lap_time_s"])
    df["step_m"] = df["speed_kph"].astype("float64") / 3.6 * step_seconds
    df["distance_m"] = df.groupby(["driver_number", "lap_number"])["step_m"].cumsum()

    columns = ["session_key", "driver_number", "lap_number", "sample_time_utc", "lap_time_s",
               "distance_m", "speed_kph", "throttle_pct", "brake_pct", "gear", "rpm", "drs_code"]
    return df[columns]


def build_telemetry(year, session_key, driver_number, bronze_root=None, silver_root=None):
    """Bronze -> checks -> silver for one driver in one race.
    Needs the silver laps table of that race. Returns the silver path."""
    race = {"year": year, "session_key": session_key}
    partitions = {**race, "driver_number": driver_number}

    laps = read_silver("openf1", "laps", race, silver_root)
    laps = laps[laps["driver_number"] == driver_number]
    _, _, records = load_latest("openf1", "car_data", partitions, bronze_root)

    telemetry = telemetry_to_frame(records, laps)
    raise_if_failed(check_telemetry(telemetry, laps), "telemetry", year, session_key)
    return write_silver(telemetry, "openf1", "car_data", partitions, silver_root)
