"""Silver tables for the FastF1 timing files (2021 and 2022): one race at a time.

The raw files are streams: a long list of small updates, each with a clock time.
We turn them into records with the same names as OpenF1 uses. After that, the cleaning
code of silver_openf1 does the rest, and the tables have the same columns for every season.
"""
import json
import logging
from datetime import datetime, timedelta

import fastf1
import pandas as pd
from fastf1 import _api as fastf1_parser

from f1platform.checks import (
    DRIVER_KEY,
    LAP_KEY,
    DataQualityError,
    check_between,
    check_exists_in,
    check_group_size,
    check_not_empty,
    check_not_null,
    check_one_tyre_per_lap,
    check_unique,
    raise_if_failed,
)
from f1platform.silver import partition_folder, write_silver
from f1platform.silver_openf1 import (
    drivers_to_frame,
    laps_to_frame,
    pit_to_frame,
    race_control_to_frame,
    stints_to_frame,
    weather_to_frame,
)

logger = logging.getLogger(__name__)
fastf1.set_log_level("ERROR")      # its messages for every race would hide our own
CLOCK = len("00:00:00.000")       # every line starts with this many characters of clock time

# ---------- Reading the raw files ----------


def read_text(endpoint: str, season: int, round_: int, bronze_root=None) -> str:
    """The newest raw file of one race."""
    folder = partition_folder("fastf1", endpoint, {"season": season, "round": round_}, bronze_root)
    files = sorted(path for path in folder.glob("*.json*") if path.suffix != ".tmp")
    if not files:
        raise FileNotFoundError(f"No bronze files in {folder}")
    return files[-1].read_text(encoding="utf-8-sig")


def read_stream(endpoint: str, season: int, round_: int, bronze_root=None) -> list[list]:
    """'00:01:30.456{...}' on every line -> [["00:01:30.456", {...}], ...]"""
    lines = read_text(endpoint, season, round_, bronze_root).splitlines()
    return [[line[:CLOCK], json.loads(line[CLOCK:])] for line in lines if line.strip()]


def merge_updates(stream: list[list]) -> dict:
    """Each update holds only what changed. Put them on top of each other to get the full picture."""
    def merge(old, new):
        for key, value in new.items():
            if isinstance(value, dict) and isinstance(old.get(key), dict):
                merge(old[key], value)
            else:
                old[key] = value
        return old

    full = {}
    for _, update in stream:
        merge(full, json.loads(json.dumps(update)))     # a copy, so the stream stays unchanged
    return full


def clock_zero(session_data: dict, session_status: list[list]) -> datetime:
    """The real time (UTC) at which the clock of the stream showed 00:00:00.
    The start of the race is in both files: once in UTC, once on the stream clock."""
    utc = next(row["Utc"] for row in session_data["StatusSeries"]
               if row.get("SessionStatus") == "Started")
    clock = next(time for time, update in session_status if update["Status"] == "Started")
    return datetime.fromisoformat(utc) - pd.Timedelta(clock).to_pytimedelta()


def seconds(value) -> float | None:
    """A length of time as a number of seconds."""
    return None if pd.isna(value) else round(value.total_seconds(), 3)


# ---------- Laps and pit stops ----------


def parse_laps(timing_stream: list[list]) -> pd.DataFrame:
    """FastF1 has years of experience with the mistakes in this stream, so its parser does
    the hard part. It is a private function: that is why pyproject.toml fixes the version."""
    with fastf1.Cache.disabled():
        laps, _ = fastf1_parser.timing_data("from bronze", response=timing_stream)
    laps = laps.rename(columns={"NumberOfLaps": "lap_number", "Driver": "driver_number"})
    laps["driver_number"] = laps["driver_number"].astype(int)
    laps["lap_number"] = laps["lap_number"].astype(int)
    return laps.sort_values(["driver_number", "lap_number"]).reset_index(drop=True)


def lap_records(laps: pd.DataFrame, zero: datetime, race_start: timedelta,
                session_key: int) -> list[dict]:
    """One record per lap. A lap starts when the previous one ends."""
    starts = laps.groupby("driver_number")["Time"].shift().fillna(race_start)
    return [{
        "session_key": session_key,
        "driver_number": lap.driver_number,
        "lap_number": lap.lap_number,
        "date_start": (zero + start).isoformat(),
        "lap_duration": seconds(lap.LapTime),
        "duration_sector_1": seconds(lap.Sector1Time),
        "duration_sector_2": seconds(lap.Sector2Time),
        "duration_sector_3": seconds(lap.Sector3Time),
        "i1_speed": lap.SpeedI1,
        "i2_speed": lap.SpeedI2,
        "st_speed": lap.SpeedST,
        # Everybody leaves the pits before the race, so lap 1 does not count
        "is_pit_out_lap": lap.lap_number > 1 and pd.notna(lap.PitOutTime),
    } for lap, start in zip(laps.itertuples(), starts, strict=True)]


def pit_records(laps: pd.DataFrame, zero: datetime, session_key: int) -> list[dict]:
    """One record per visit to the pit lane: in at the end of one lap, out in the next."""
    out = laps.groupby("driver_number")["PitOutTime"].shift(-1)
    return [{
        "session_key": session_key,
        "driver_number": lap.driver_number,
        "lap_number": lap.lap_number,
        "date": (zero + lap.PitInTime).isoformat(),
        "lane_duration": seconds(out_time - lap.PitInTime),    # empty if the car never came out
    } for lap, out_time in zip(laps.itertuples(), out, strict=True) if pd.notna(lap.PitInTime)]


# ---------- Tyres ----------


def tyre_updates(tyre_stream: list[list]) -> dict[int, list[tuple]]:
    """{car number: [(clock time, stint, update), ...]}, oldest first."""
    updates = {}
    for time, message in tyre_stream:
        for car, line in message.get("Lines", {}).items():
            stints = line.get("Stints") or {} if isinstance(line, dict) else {}
            if isinstance(stints, list):
                stints = dict(enumerate(stints))
            for stint, update in stints.items():
                updates.setdefault(int(car), []).append((pd.Timedelta(time), int(stint), update))
    return updates


def stints_by_length(updates: list[tuple]) -> list[dict]:
    """Way 1: the stream counts the laps on every set of tyres. Add them up, one after another."""
    final = {}
    for _, stint, update in updates:
        final.setdefault(stint, {}).update(update)
    records, lap = [], 1
    for _, tyre in sorted(final.items()):
        age = tyre.get("StartLaps", 0)
        length = tyre.get("TotalLaps", 0) - age
        if length > 0:
            records.append({"lap_start": lap, "lap_end": lap + length - 1,
                            "compound": tyre.get("Compound"), "tyre_age_at_start": age})
            lap += length
    return records


def stints_by_pit_stops(updates: list[tuple], laps: pd.DataFrame) -> list[dict]:
    """Way 2: a new set can only be fitted in the pits. Used when the lap counter is wrong
    (Austria 2022). Cut the race at the pit stops, and look which tyre was named in each part."""
    stops = laps[laps["PitInTime"].notna()]
    last_lap = int(laps["lap_number"].max())
    ends = sorted({*stops["lap_number"].astype(int), last_lap})
    until = {int(lap.lap_number): lap.PitInTime for lap in stops.itertuples()}

    records, first, since = [], 1, pd.Timedelta(0)
    for end in ends:
        part = [update for time, _, update in updates
                if since <= time < until.get(end, pd.Timedelta.max)]
        compounds = [update["Compound"] for update in part
                     if update.get("Compound", "UNKNOWN") != "UNKNOWN"]
        ages = [update["StartLaps"] for update in part if "StartLaps" in update]
        new_tyres = compounds or ages or any(update.get("TotalLaps") == 0 for update in part)
        if records and not new_tyres:
            records[-1]["lap_end"] = end        # stopped, but kept the same tyres
        else:
            before = records[-1]["compound"] if records else "UNKNOWN"
            records.append({"lap_start": first, "lap_end": end,
                            "compound": compounds[-1] if compounds else before,
                            "tyre_age_at_start": ages[-1] if ages else 0})
        first, since = end + 1, until.get(end, pd.Timedelta.max)
    return records


def stint_records(tyre_stream: list[list], laps: pd.DataFrame, session_key: int) -> list[dict]:
    """One record per set of tyres. Way 1 if its laps add up for this driver, else way 2."""
    updates = tyre_updates(tyre_stream)
    records = []
    for car, driver_laps in laps.groupby("driver_number"):
        finished = driver_laps.loc[driver_laps["LapTime"].notna(), "lap_number"].max()
        stints = stints_by_length(updates.get(car, []))
        counted = stints[-1]["lap_end"] if stints else 0
        if not (pd.isna(finished) or finished <= counted <= driver_laps["lap_number"].max()):
            logger.info("Car %d: the tyre laps do not add up, using the pit stops", car)
            stints = stints_by_pit_stops(updates.get(car, []), driver_laps)
        records += [{"session_key": session_key, "driver_number": car, "stint_number": number, **stint}
                    for number, stint in enumerate(stints, start=1)]
    return records


# ---------- Drivers, weather, race control ----------


def driver_records(driver_list: dict, session_key: int) -> list[dict]:
    return [{"session_key": session_key, "driver_number": int(car), "name_acronym": driver.get("Tla"),
             "first_name": driver.get("FirstName"), "last_name": driver.get("LastName"),
             "team_name": driver.get("TeamName"), "team_colour": driver.get("TeamColour")}
            for car, driver in driver_list.items() if car.isdigit()]


def weather_records(stream: list[list], zero: datetime, session_key: int) -> list[dict]:
    return [{"session_key": session_key, "date": (zero + pd.Timedelta(time)).isoformat(),
             "air_temperature": row["AirTemp"], "track_temperature": row["TrackTemp"],
             "humidity": row["Humidity"], "pressure": row["Pressure"], "rainfall": row["Rainfall"],
             "wind_speed": row["WindSpeed"], "wind_direction": row["WindDirection"]}
            for time, row in stream]


def race_control_records(stream: list[list], session_key: int) -> list[dict]:
    records = []
    for _, update in stream:
        messages = update["Messages"]       # a list at first, later {"12": message}
        for row in messages.values() if isinstance(messages, dict) else messages:
            records.append({
                "session_key": session_key, "date": row["Utc"], "lap_number": row.get("Lap"),
                "category": row.get("Category"), "flag": row.get("Flag"), "scope": row.get("Scope"),
                "sector": row.get("Sector"), "driver_number": row.get("RacingNumber"),
                "message": row.get("Message")})
    return records


# ---------- Bronze -> checks -> silver ----------


def build_tables(season: int, round_: int, bronze_root=None) -> tuple[int, dict[str, pd.DataFrame]]:
    """Every clean table of one race, in memory. Returns (session_key, {table: DataFrame})."""
    def stream(endpoint):
        return read_stream(endpoint, season, round_, bronze_root)

    key = int(merge_updates(stream("session_info"))["Key"])     # F1's own number, as in OpenF1
    status = stream("session_status")
    zero = clock_zero(json.loads(read_text("session_data", season, round_, bronze_root)), status)
    race_start = next(pd.Timedelta(time) for time, row in status if row["Status"] == "Started")
    laps = parse_laps(stream("timing_data"))

    return key, {
        "drivers": drivers_to_frame(driver_records(merge_updates(stream("driver_list")), key)),
        "laps": laps_to_frame(lap_records(laps, zero, race_start, key)),
        "stints": stints_to_frame(stint_records(stream("timing_app_data"), laps, key)),
        "pit": pit_to_frame(pit_records(laps, zero, key)),
        "weather": weather_to_frame(weather_records(stream("weather"), zero, key)),
        "race_control": race_control_to_frame(race_control_records(stream("race_control"), key)),
    }


def check_fastf1_race(tables: dict[str, pd.DataFrame]) -> dict[str, list[str]]:
    """Run every rule for one race. Returns {rule description: list of problems}."""
    drivers, laps, stints, pit = (tables[name] for name in ("drivers", "laps", "stints", "pit"))
    return {
        "laps: not empty": check_not_empty(laps),
        "drivers: 18..22 in the race": check_group_size(drivers, ["session_key"], 18, 22),
        "drivers: one row per driver": check_unique(drivers, DRIVER_KEY),
        "laps: one row per driver per lap": check_unique(laps, LAP_KEY),
        "laps: key columns filled": check_not_null(laps, [*LAP_KEY, "lap_start_utc"]),
        "laps: at least 40 s": check_between(laps, "lap_seconds", 40, float("inf")),
        "stints: one row per driver per stint": check_unique(stints, [*DRIVER_KEY, "stint_number"]),
        "laps -> stints: exactly one tyre per completed lap": check_one_tyre_per_lap(laps, stints),
        "pit: time in the pit lane above 0": check_between(pit, "pit_lane_seconds", 1, float("inf")),
        "weather: track temperature 0..80 C": check_between(tables["weather"], "track_temp_c", 0, 80),
        "laps -> drivers": check_exists_in(laps, "driver_number", drivers, "driver_number"),
    }


def build_fastf1_race(season: int, round_: int, bronze_root=None, silver_root=None) -> dict:
    """Bronze -> checks -> silver for one race. Writes nothing at all if any check fails."""
    key, tables = build_tables(season, round_, bronze_root)
    raise_if_failed(check_fastf1_race(tables), "fastf1", season, key)
    return {table: write_silver(df, "fastf1", table, {"year": season, "session_key": key}, silver_root)
            for table, df in tables.items()}


def landed_rounds(season: int, bronze_root=None) -> list[int]:
    """Every round of a season with timing data in bronze."""
    folder = partition_folder("fastf1", "timing_data", {"season": season}, bronze_root)
    return sorted(int(path.name.split("=")[1]) for path in folder.glob("round=*"))


def fastf1_calendar(season: int, bronze_root=None) -> list[dict]:
    """session_key and planned start of every landed race, in the same shape as OpenF1's calendar."""
    calendar = []
    for round_ in landed_rounds(season, bronze_root):
        info = merge_updates(read_stream("session_info", season, round_, bronze_root))
        behind = "-" if info["GmtOffset"].startswith("-") else "+"      # "-05:00:00" or "03:00:00"
        offset = behind + info["GmtOffset"].lstrip("+-")[:5]
        calendar.append({"session_key": int(info["Key"]), "date_start": info["StartDate"] + offset})
    if not calendar:
        raise FileNotFoundError(f"No FastF1 races in bronze for {season}")
    return calendar


def build_fastf1_season(season: int, bronze_root=None, silver_root=None) -> tuple[list, dict]:
    """Build every landed race. Returns ([rounds built], {round: reason it failed})."""
    built, failed = [], {}
    for round_ in landed_rounds(season, bronze_root):
        try:
            build_fastf1_race(season, round_, bronze_root, silver_root)
            built.append(round_)
        except (DataQualityError, FileNotFoundError) as error:
            failed[round_] = str(error)      # one bad race must not stop the others
    return built, failed
