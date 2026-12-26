"""Silver tables for OpenF1: one session (e.g. one race) at a time."""
import pandas as pd

from f1platform.checks import DataQualityError, check_openf1_session, raise_if_failed
from f1platform.silver import load_latest, partition_folder, tidy, write_silver

# ---------- Laps: one row per driver per lap ----------

LAPS_COLUMNS = {
    "session_key": "session_key",
    "driver_number": "driver_number",
    "lap_number": "lap_number",
    "date_start": "lap_start_utc",
    "lap_duration": "lap_seconds",
    "duration_sector_1": "sector_1_seconds",
    "duration_sector_2": "sector_2_seconds",
    "duration_sector_3": "sector_3_seconds",
    "i1_speed": "speed_i1_kph",        # speed at the first intermediate point
    "i2_speed": "speed_i2_kph",        # speed at the second intermediate point
    "st_speed": "speed_trap_kph",      # speed on the main straight
    "is_pit_out_lap": "is_pit_out_lap",
}


def laps_to_frame(records):
    """One row per driver per lap. The segments_* lists stay in bronze."""
    df = tidy(
        pd.DataFrame(records), LAPS_COLUMNS,
        ints=["session_key", "driver_number", "lap_number",
              "speed_i1_kph", "speed_i2_kph", "speed_trap_kph"],
        floats=["lap_seconds", "sector_1_seconds", "sector_2_seconds", "sector_3_seconds"],
        bools=["is_pit_out_lap"],
        timestamps=["lap_start_utc"],
    )
    return df.sort_values(["session_key", "driver_number", "lap_number"]).reset_index(drop=True)


# ---------- Stints: one row per driver per set of tyres ----------

STINTS_COLUMNS = {
    "session_key": "session_key",
    "driver_number": "driver_number",
    "stint_number": "stint_number",
    "lap_start": "lap_start",
    "lap_end": "lap_end",
    "compound": "compound",                     # SOFT, MEDIUM, HARD, INTERMEDIATE, WET
    "tyre_age_at_start": "tyre_age_at_start",   # laps already on the tyres when fitted
}


def remove_overlaps(stints):
    """Sometimes two stints claim the same lap (Melbourne 2025, car 30). The later one wins:
    the earlier stint is cut short, and dropped if no laps are left."""
    df = stints.sort_values(["session_key", "driver_number", "stint_number"])
    df = df[df["lap_end"] >= df["lap_start"]].copy()          # e.g. "lap 3 to lap 1" is impossible

    # Walk from the last stint to the first, remembering the earliest start seen so far
    driver = ["session_key", "driver_number"]
    earliest = df[::-1].groupby(driver)["lap_start"].cummin()
    later_start = earliest[::-1].groupby([df[key] for key in driver]).shift(-1)
    overlap = (later_start <= df["lap_end"]).fillna(False)
    df.loc[overlap, "lap_end"] = later_start[overlap] - 1
    return df[df["lap_end"] >= df["lap_start"]].reset_index(drop=True)


def stints_to_frame(records):
    """One row per driver per stint (a run of laps on the same set of tyres)."""
    df = tidy(
        pd.DataFrame(records), STINTS_COLUMNS,
        ints=["session_key", "driver_number", "stint_number",
              "lap_start", "lap_end", "tyre_age_at_start"],
    )
    return remove_overlaps(df)


# ---------- Drivers: who is in which car in this session ----------

DRIVERS_COLUMNS = {
    "session_key": "session_key",
    "driver_number": "driver_number",
    "name_acronym": "driver_code",
    "first_name": "given_name",
    "last_name": "family_name",
    "team_name": "team_name",
    "team_colour": "team_colour",
}


def drivers_to_frame(records):
    """One row per driver in the session."""
    df = tidy(pd.DataFrame(records), DRIVERS_COLUMNS, ints=["session_key", "driver_number"])
    return df.sort_values(["session_key", "driver_number"]).reset_index(drop=True)


# ---------- Pit stops ----------

PIT_COLUMNS = {
    "session_key": "session_key",
    "driver_number": "driver_number",
    "lap_number": "lap_number",
    "date": "pit_time_utc",
    "lane_duration": "pit_lane_seconds",     # entering to leaving the pit lane
    "stop_duration": "stationary_seconds",   # standing still; empty for older races
}


def pit_to_frame(records):
    """One row per pit stop. pit_duration is skipped: OpenF1 is removing it."""
    df = tidy(
        pd.DataFrame(records), PIT_COLUMNS,
        ints=["session_key", "driver_number", "lap_number"],
        floats=["pit_lane_seconds", "stationary_seconds"],
        timestamps=["pit_time_utc"],
    )
    return df.sort_values(["session_key", "driver_number", "lap_number"]).reset_index(drop=True)


# ---------- Weather: about one reading per minute ----------

WEATHER_COLUMNS = {
    "session_key": "session_key",
    "date": "reading_time_utc",
    "air_temperature": "air_temp_c",
    "track_temperature": "track_temp_c",
    "humidity": "humidity_pct",
    "pressure": "pressure_mbar",
    "rainfall": "rainfall",
    "wind_speed": "wind_speed_ms",
    "wind_direction": "wind_direction_deg",
}


def weather_to_frame(records):
    """One row per weather reading."""
    df = tidy(
        pd.DataFrame(records), WEATHER_COLUMNS,
        ints=["session_key", "wind_direction_deg"],
        floats=["air_temp_c", "track_temp_c", "humidity_pct", "pressure_mbar",
                "rainfall", "wind_speed_ms"],
        timestamps=["reading_time_utc"],
    )
    return df.sort_values(["session_key", "reading_time_utc"]).reset_index(drop=True)


# ---------- Race control: flags, safety cars, penalties ----------

RACE_CONTROL_COLUMNS = {
    "session_key": "session_key",
    "date": "message_time_utc",
    "lap_number": "lap_number",
    "category": "category",
    "flag": "flag",
    "scope": "scope",
    "sector": "sector",
    "driver_number": "driver_number",   # empty when the message is for everyone
    "message": "message",
}


def race_control_to_frame(records):
    """One row per message. A stable sort keeps same-second messages in OpenF1's order."""
    df = tidy(
        pd.DataFrame(records), RACE_CONTROL_COLUMNS,
        ints=["session_key", "lap_number", "sector", "driver_number"],
        timestamps=["message_time_utc"],
    )
    return df.sort_values(["session_key", "message_time_utc"], kind="stable").reset_index(drop=True)


# ---------- Race result ----------

RESULT_COLUMNS = {
    "session_key": "session_key",
    "driver_number": "driver_number",
    "position": "position",
    "number_of_laps": "laps",
    "points": "points",
    "duration": "race_seconds",      # empty for lapped or retired drivers
    "gap_to_leader": "gap_text",     # 22.457 or "+1 LAP": two meanings in one column
    "dnf": "did_not_finish",
    "dns": "did_not_start",
    "dsq": "disqualified",
}


def race_result_to_frame(records):
    """One row per driver. Splits gap_to_leader into gap_seconds and laps_down."""
    df = tidy(
        pd.DataFrame(records), RESULT_COLUMNS,
        ints=["session_key", "driver_number", "position", "laps"],
        floats=["points", "race_seconds"],
        bools=["did_not_finish", "did_not_start", "disqualified"],
    )
    gap = df.pop("gap_text")
    df["gap_seconds"] = pd.to_numeric(gap, errors="coerce").astype("float64")
    df["laps_down"] = pd.to_numeric(gap.str.extract(r"\+(\d+) LAP")[0]).astype("Int64")
    return df.sort_values(["session_key", "position", "driver_number"]).reset_index(drop=True)


# ---------- Bronze -> checks -> silver ----------

OPENF1_RACE_BUILDERS = {
    "drivers": drivers_to_frame,
    "laps": laps_to_frame,
    "stints": stints_to_frame,
    "pit": pit_to_frame,
    "weather": weather_to_frame,
    "race_control": race_control_to_frame,
    "session_result": race_result_to_frame,
}


def build_openf1_race(year, session_key, bronze_root=None, silver_root=None):
    """Bronze -> checks -> silver for one race session.
    Writes nothing at all if any check fails. Returns {table: silver path}."""
    partitions = {"year": year, "session_key": session_key}

    tables = {}
    for table, build in OPENF1_RACE_BUILDERS.items():
        _, _, data = load_latest("openf1", table, partitions, bronze_root)
        tables[table] = build(data)

    raise_if_failed(check_openf1_session(tables), "openf1", year, session_key)

    return {table: write_silver(df, "openf1", table, partitions, silver_root)
            for table, df in tables.items()}


def landed_races(year, bronze_root=None):
    """Session keys of every race with lap data in bronze for one year, lowest first."""
    folder = partition_folder("openf1", "laps", {"year": year}, bronze_root)
    return sorted(int(path.name.split("=")[1]) for path in folder.glob("session_key=*"))


def build_openf1_year(year, bronze_root=None, silver_root=None):
    """Build silver for every landed race of one year. Each race has its own quality gate.
    Returns ([session keys built], {session key: reason it failed})."""
    built, failed = [], {}
    for session_key in landed_races(year, bronze_root):
        try:
            build_openf1_race(year, session_key, bronze_root, silver_root)
            built.append(session_key)
        except (DataQualityError, FileNotFoundError) as error:
            failed[session_key] = str(error)   # one bad race must not stop the others
    return built, failed
