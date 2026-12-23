"""Update the whole warehouse with one call, then prove that it matches silver."""
from collections.abc import Iterable

import pandas as pd
from sqlalchemy import Connection, Engine, func, select

from f1platform.dimensions import load_dimensions, seasons_in_silver
from f1platform.facts import load_facts
from f1platform.silver import read_silver
from f1platform.sources import timing_source
from f1platform.tables import (
    dim_race,
    fact_lap,
    fact_pit_stop,
    fact_race_result,
    fact_sprint_result,
)

# For every fact table: which column do we add up to compare it with silver?
COMPARE = {
    fact_race_result: "points",
    fact_sprint_result: "points",
    fact_lap: "lap_seconds",
    fact_pit_stop: "pit_lane_seconds",
}


def silver_totals(season: int, silver_root=None) -> dict[str, tuple[int, float]]:
    """Number of rows and the sum of one column per fact table, counted in silver."""
    races = read_silver("crosswalk", "races", {"season": season}, silver_root)
    sessions = [{"year": season, "session_key": int(key)} for key in races["session_key"]]

    def all_races(table: str) -> pd.DataFrame:
        return pd.concat([read_silver(timing_source(season), table, session, silver_root)
                          for session in sessions], ignore_index=True)

    tables = {
        fact_race_result: read_silver("jolpica", "results", {"season": season}, silver_root),
        fact_sprint_result: read_silver("jolpica", "sprint", {"season": season}, silver_root),
        fact_lap: all_races("laps"),
        fact_pit_stop: all_races("pit"),
    }
    return {table.name: (len(df), float(df[COMPARE[table]].sum())) for table, df in tables.items()}


def gold_totals(connection: Connection, season: int) -> dict[str, tuple[int, float]]:
    """The same numbers, counted in PostgreSQL."""
    totals = {}
    for table, column in COMPARE.items():
        query = (select(func.count(), func.coalesce(func.sum(table.c[column]), 0))
                 .select_from(table.join(dim_race))
                 .where(dim_race.c.season == season))
        rows, total = connection.execute(query).one()
        totals[table.name] = (rows, float(total))
    return totals


def check_warehouse(engine: Engine, seasons: Iterable[int], silver_root=None) -> dict[str, list[str]]:
    """Compare every fact table with silver. Returns {rule: list of problems}."""
    report = {}
    with engine.connect() as connection:
        for season in seasons:
            silver = silver_totals(season, silver_root)
            gold = gold_totals(connection, season)
            for name, (rows, total) in silver.items():
                gold_rows, gold_total = gold[name]
                problems = []
                if gold_rows != rows:
                    problems.append(f"{gold_rows} rows, but silver has {rows}")
                if abs(gold_total - total) > 0.01:      # tiny rounding differences are fine
                    problems.append(f"the sum is {gold_total:.3f}, but silver has {total:.3f}")
                report[f"{season} {name} matches silver"] = problems
    return report


def load_warehouse(engine: Engine, seasons: Iterable[int] | None = None,
                   silver_root=None) -> tuple[dict, dict]:
    """Load the dimensions, then the facts of the chosen seasons (default: all in silver).
    Returns ({dimension: rows added or changed}, {season: {fact table: rows}})."""
    seasons = list(seasons) if seasons is not None else seasons_in_silver(silver_root)
    changed = load_dimensions(engine, silver_root=silver_root)
    loaded = {season: load_facts(engine, season, silver_root) for season in seasons}
    return changed, loaded
