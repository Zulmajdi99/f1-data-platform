"""Crosswalks: small dictionaries that translate OpenF1 and FastF1 ids into Jolpica ids.

races:   session_key               <-> (season, round)
drivers: (season, driver_number)    -> driver_id
teams:   (season, team_name)        -> constructor_id
"""
import pandas as pd

from f1platform.checks import (
    check_group_size,
    check_not_empty,
    check_not_null,
    check_unique,
    raise_if_failed,
)
from f1platform.silver import load_latest, read_silver, silver_path, write_silver
from f1platform.silver_fastf1 import fastf1_calendar
from f1platform.sources import timing_source

# OpenF1 and FastF1 files have the same shape, so "openf1" in a name below means either of them.
MAX_MINUTES_APART = 12 * 60   # start times can move (rain!), but never by half a day


# ---------- Building the maps ----------

def match_races(calendar, races):
    """One row per OpenF1 race with its Jolpica round, matched by start time."""
    sessions = pd.DataFrame([race for race in calendar if not race.get("is_cancelled")])
    sessions["openf1_start_utc"] = pd.to_datetime(
        sessions["date_start"], format="ISO8601", utc=True).astype("datetime64[us, UTC]")
    sessions["session_key"] = sessions["session_key"].astype("Int64")

    pairs = sessions[["session_key", "openf1_start_utc"]].merge(
        races[["season", "round", "race_name", "race_start_utc"]], how="cross")
    apart = (pairs["openf1_start_utc"] - pairs["race_start_utc"]).dt.total_seconds() / 60
    pairs["minutes_apart"] = apart.round().astype("Int64")

    close = pairs[pairs["minutes_apart"].abs() <= MAX_MINUTES_APART]
    columns = ["season", "round", "session_key", "race_name", "openf1_start_utc", "minutes_apart"]
    return close[columns].sort_values(["season", "round"]).reset_index(drop=True)


def match_entries(openf1_drivers, race_map, results):
    """One row per driver per race with the names from both sources.
    A driver that Jolpica does not have gets an empty driver_id, so the checks can catch it."""
    entries = openf1_drivers.merge(race_map[["session_key", "season", "round"]], on="session_key")
    jolpica = results[["season", "round", "car_number", "driver_code", "driver_id", "constructor_id"]]
    return entries.merge(
        jolpica, how="left",
        left_on=["season", "round", "driver_number"], right_on=["season", "round", "car_number"],
        suffixes=("_openf1", "_jolpica"))


def driver_map(entries):
    """One row per car number per season."""
    columns = ["season", "driver_number", "driver_id"]
    return entries.groupby(columns).size().rename("races").astype("Int64").reset_index()


def team_map(entries):
    """One row per OpenF1 team name per season."""
    columns = ["season", "team_name", "constructor_id"]
    return entries[columns].dropna().drop_duplicates().sort_values(columns).reset_index(drop=True)


# ---------- Checks ----------

def check_same_codes(entries):
    """The three-letter codes were not used for matching, so they are an independent proof."""
    both = entries[entries["driver_id"].notna()]
    bad = both[both["driver_code_openf1"] != both["driver_code_jolpica"]]
    if len(bad):
        columns = ["round", "driver_number", "driver_code_openf1", "driver_code_jolpica"]
        return [f"{len(bad)} entries with different codes, e.g. {bad[columns].head(3).to_dict('records')}"]
    return []


def check_crosswalk(sessions_expected, race_map, entries, drivers, teams):
    """Run every rule. Returns {rule description: list of problems}."""
    found = set(race_map["session_key"])
    lost = sorted(set(sessions_expected) - found)
    return {
        "races: every session has a round": [f"no round for sessions {lost[:3]}"] if lost else [],
        "races: one round per session": check_unique(race_map, ["session_key"]),
        "races: one session per round": check_unique(race_map, ["season", "round"]),
        "entries: not empty": check_not_empty(entries),
        "entries: every driver found in Jolpica": check_not_null(entries, ["driver_id"]),
        "entries: driver codes agree": check_same_codes(entries),
        "drivers: one driver per car number": check_unique(drivers, ["season", "driver_number"]),
        "teams: one constructor per team name": check_unique(teams, ["season", "team_name"]),
        "teams: one team name per constructor": check_unique(teams, ["season", "constructor_id"]),
        "teams: 9..12 teams": check_group_size(teams, ["season"], 9, 12),
    }


# ---------- Silver -> crosswalk ----------

def load_calendar(season, bronze_root=None):
    """The races of a season with their session_key and planned start."""
    if timing_source(season) == "fastf1":
        return fastf1_calendar(season, bronze_root)
    _, _, calendar = load_latest("openf1", "sessions", {"year": season}, bronze_root)
    return calendar


def races_in_silver(calendar, season, silver_root=None):
    """Only the races whose timing data is in silver. During a season, most of the calendar is
    still in the future."""
    source = timing_source(season)

    def has_drivers(race):
        partitions = {"year": season, "session_key": race["session_key"]}
        return silver_path(source, "drivers", partitions, silver_root).exists()

    ready = [race for race in calendar if not race.get("is_cancelled") and has_drivers(race)]
    if not ready:
        raise FileNotFoundError(f"No {source} races in silver for {season}")
    return ready


def load_openf1_drivers(season, session_keys, silver_root=None):
    """The driver lists of every race that is already in silver."""
    source = timing_source(season)
    frames = []
    for key in session_keys:
        partitions = {"year": season, "session_key": key}
        if silver_path(source, "drivers", partitions, silver_root).exists():
            frames.append(read_silver(source, "drivers", partitions, silver_root))
    if not frames:
        raise FileNotFoundError(f"No {source} silver drivers for {season}")
    return pd.concat(frames, ignore_index=True)


def build_crosswalk(season, bronze_root=None, silver_root=None):
    """Build and save the three maps for one season. Writes nothing if any check fails.
    Returns {table: silver path}."""
    calendar = races_in_silver(load_calendar(season, bronze_root), season, silver_root)
    races = read_silver("jolpica", "races", {"season": season}, silver_root)
    results = read_silver("jolpica", "results", {"season": season}, silver_root)

    race_map = match_races(calendar, races)
    waiting = ~race_map["round"].isin(results["round"])     # raced, but not in Jolpica yet
    expected = {race["session_key"] for race in calendar} - set(race_map.loc[waiting, "session_key"])
    race_map = race_map[~waiting].reset_index(drop=True)
    openf1_drivers = load_openf1_drivers(season, race_map["session_key"], silver_root)
    entries = match_entries(openf1_drivers, race_map, results)
    drivers, teams = driver_map(entries), team_map(entries)

    raise_if_failed(check_crosswalk(expected, race_map, entries, drivers, teams), "crosswalk", season)

    return {table: write_silver(df, "crosswalk", table, {"season": season}, silver_root)
            for table, df in {"races": race_map, "drivers": drivers, "teams": teams}.items()}
