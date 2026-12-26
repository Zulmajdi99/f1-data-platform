"""Silver -> gold: build the fact tables and load them into PostgreSQL.

Silver uses the names of the APIs (session_key + car number, "norris", "mclaren").
The fact tables use the numbers of the dimension tables, so most of the work is translating.
"""
import pandas as pd
from sqlalchemy import Connection, Engine, delete, insert, select

from f1platform.dimensions import key_map, to_records
from f1platform.gaps import read_timing
from f1platform.silver import read_silver
from f1platform.sources import timing_source
from f1platform.tables import (
    dim_driver,
    dim_race,
    dim_team,
    fact_lap,
    fact_pit_stop,
    fact_race_result,
    fact_sprint_result,
)

RESULT_COLUMNS = ["race_key", "driver_key", "team_key", "car_number", "grid", "position",
                  "position_text", "points", "laps", "status", "race_time_ms",
                  "fastest_lap_number", "fastest_lap_seconds"]
KEYS = ["race_key", "driver_key", "team_key"]

# ---------- Building ----------


def build_results(results: pd.DataFrame, races: pd.DataFrame,
                  drivers: dict, teams: dict) -> pd.DataFrame:
    """One row per driver per race (or sprint). The names become the numbers of the dimension tables."""
    df = results.merge(races[["season", "round", "race_key"]], on=["season", "round"], how="left")
    df["driver_key"] = df["driver_id"].map(drivers).astype("Int64")
    df["team_key"] = df["constructor_id"].map(teams).astype("Int64")
    return df[RESULT_COLUMNS]


def add_keys(df: pd.DataFrame, entries: pd.DataFrame) -> pd.DataFrame:
    """The timing data only knows the car number. The race results tell us who drove that car.
    An unknown car gets empty keys, and PostgreSQL then refuses the load."""
    named = df.merge(entries[["car_number", *KEYS]], how="left",
                     left_on="driver_number", right_on="car_number", validate="many_to_one")
    return named.drop(columns=["car_number", "driver_number", "session_key"])


def add_tyres(laps: pd.DataFrame, stints: pd.DataFrame) -> pd.DataFrame:
    """Silver has one row per set of tyres ("laps 1 to 18 on MEDIUM"). Give every lap its tyre."""
    lap = ["session_key", "driver_number", "lap_number"]
    pairs = laps[lap].merge(stints, on=["session_key", "driver_number"])
    fits = pairs[pairs["lap_number"].between(pairs["lap_start"], pairs["lap_end"])].copy()
    fits["tyre_age_laps"] = fits["tyre_age_at_start"] + fits["lap_number"] - fits["lap_start"]
    tyres = fits[[*lap, "stint_number", "compound", "tyre_age_laps"]]
    return laps.merge(tyres, on=lap, how="left", validate="one_to_one")


# ---------- Into PostgreSQL ----------


def load_race(connection: Connection, season: int, session_key: int,
              entries: pd.DataFrame, silver_root=None) -> dict[str, int]:
    """Load the laps and pit stops of one race. entries = the results of that race."""
    source = timing_source(season)
    partitions = {"year": season, "session_key": session_key}
    laps = read_timing("laps", season, session_key, silver_root)
    stints = read_silver(source, "stints", partitions, silver_root)
    pits = read_timing("pit", season, session_key, silver_root)

    laps = add_keys(add_tyres(laps, stints), entries)
    pits = add_keys(pits, entries)
    connection.execute(insert(fact_lap), to_records(laps))
    if len(pits):
        connection.execute(insert(fact_pit_stop), to_records(pits))
    return {"fact_lap": len(laps), "fact_pit_stop": len(pits)}


def clear_races(connection: Connection, race_keys: list[int]) -> None:
    """Remove the facts of these races. It is undone if the load fails later on."""
    for table in (fact_lap, fact_pit_stop, fact_race_result, fact_sprint_result):
        connection.execute(delete(table).where(table.c.race_key.in_(race_keys)))


def load_facts(engine: Engine, season: int, silver_root=None) -> dict[str, int]:
    """Replace the facts of one season, in one transaction: all of it, or nothing.
    Safe to repeat. The dimension tables must be filled first.
    Returns {table name: number of rows}."""
    results = read_silver("jolpica", "results", {"season": season}, silver_root)
    sprints = read_silver("jolpica", "sprint", {"season": season}, silver_root)

    with engine.begin() as connection:
        columns = ["race_key", "season", "round", "session_key"]
        races = pd.DataFrame(connection.execute(
            select(*[dim_race.c[name] for name in columns])
            .where(dim_race.c.season == season).order_by("round")).all(), columns=columns)
        drivers = key_map(connection, dim_driver, "driver_id", "driver_key")
        teams = key_map(connection, dim_team, "constructor_id", "team_key")

        clear_races(connection, races["race_key"].tolist())
        facts = build_results(results, races, drivers, teams)
        connection.execute(insert(fact_race_result), to_records(facts))
        if len(sprints):                          # there were no sprints before 2021
            sprint_facts = build_results(sprints, races, drivers, teams)
            connection.execute(insert(fact_sprint_result), to_records(sprint_facts))
        rows = {"fact_race_result": len(facts), "fact_sprint_result": len(sprints),
                "fact_lap": 0, "fact_pit_stop": 0}

        for race in races.dropna(subset=["session_key"]).itertuples():
            entries = facts[facts["race_key"] == race.race_key]
            loaded = load_race(connection, season, int(race.session_key), entries, silver_root)
            for table, count in loaded.items():
                rows[table] += count
    return rows
