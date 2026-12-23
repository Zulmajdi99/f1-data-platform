"""Silver -> gold: build the dimension tables and load them into PostgreSQL."""
from collections.abc import Iterable
from pathlib import Path

import pandas as pd
from sqlalchemy import Connection, Engine, Table, or_, select
from sqlalchemy.dialects.postgresql import Insert, insert

from f1platform.silver import SILVER_ROOT, read_silver
from f1platform.tables import dim_circuit, dim_driver, dim_race, dim_team

# ---------- Silver -> one clean table over all seasons ----------


def seasons_in_silver(silver_root=None) -> list[int]:
    """Every season with a crosswalk, which is the last step of the silver layer."""
    root = Path(silver_root) if silver_root is not None else SILVER_ROOT
    return sorted(int(path.name.split("=")[1])
                  for path in (root / "crosswalk" / "races").glob("season=*"))


def newest_version(table: str, key: str, seasons: Iterable[int], silver_root=None) -> pd.DataFrame:
    """Silver has one list per season, so most drivers appear several times.
    Keep one row per key: the one from the newest season."""
    frames = [read_silver("jolpica", table, {"season": season}, silver_root)
              for season in sorted(seasons)]
    everything = pd.concat(frames, ignore_index=True)
    newest = everything.drop_duplicates(subset=[key], keep="last")
    return newest.sort_values(key).reset_index(drop=True)


def build_circuits(seasons, silver_root=None) -> pd.DataFrame:
    return newest_version("circuits", "circuit_id", seasons, silver_root)


def build_drivers(seasons, silver_root=None) -> pd.DataFrame:
    # permanent_number is left out: a driver can change numbers, so it belongs to the results
    drivers = newest_version("drivers", "driver_id", seasons, silver_root)
    return drivers.drop(columns="permanent_number")


def build_teams(seasons, silver_root=None) -> pd.DataFrame:
    teams = newest_version("constructors", "constructor_id", seasons, silver_root)
    return teams.rename(columns={"constructor_name": "team_name"})


def build_races(seasons, silver_root=None) -> pd.DataFrame:
    """One row per race. The crosswalk adds OpenF1's session_key."""
    frames = []
    for season in sorted(seasons):
        races = read_silver("jolpica", "races", {"season": season}, silver_root)
        crosswalk = read_silver("crosswalk", "races", {"season": season}, silver_root)
        frames.append(races.merge(crosswalk[["season", "round", "session_key"]],
                                  on=["season", "round"], how="left", validate="one_to_one"))
    return pd.concat(frames, ignore_index=True)


# ---------- Into PostgreSQL ----------


def to_records(df: pd.DataFrame) -> list[dict]:
    """A list of rows for the database. Every kind of empty value becomes None (NULL in SQL)."""
    return df.astype(object).where(df.notna(), None).to_dict("records")


def key_map(connection: Connection, table: Table, id_column: str, key_column: str) -> dict:
    """Which number did PostgreSQL give to each id? e.g. {"monza": 14, ...}"""
    rows = connection.execute(select(table.c[id_column], table.c[key_column]))
    return {row[0]: row[1] for row in rows}


def upsert_statement(table: Table, key: list[str], columns: list[str]) -> Insert:
    """INSERT a new row, or UPDATE the row that already has this key.
    A row that is already up to date is left alone."""
    new = insert(table)
    others = [name for name in columns if name not in key]
    return new.on_conflict_do_update(
        index_elements=key,
        set_={name: new.excluded[name] for name in others},     # excluded = the incoming row
        where=or_(*[table.c[name].is_distinct_from(new.excluded[name]) for name in others]),
    )


def upsert(connection: Connection, table: Table, key: list[str], df: pd.DataFrame) -> int:
    """Upsert every row of df. Returns how many rows were added or changed."""
    statement = upsert_statement(table, key, list(df.columns))
    result = connection.execute(
        statement, to_records(df), execution_options={"preserve_rowcount": True})
    return result.rowcount


def load_dimensions(engine: Engine, seasons: Iterable[int] | None = None,
                    silver_root=None) -> dict[str, int]:
    """Bring the four dimension tables up to date, in one transaction.
    Safe to repeat: rows keep their number, so the fact tables stay correct.

    Leave seasons out to use everything in silver. With only an old season,
    the old names would replace the newest ones.
    Returns {table name: number of rows added or changed}."""
    seasons = list(seasons) if seasons is not None else seasons_in_silver(silver_root)
    races = build_races(seasons, silver_root)
    changed = {}

    with engine.begin() as connection:
        changed["dim_circuit"] = upsert(
            connection, dim_circuit, ["circuit_id"], build_circuits(seasons, silver_root))
        changed["dim_driver"] = upsert(
            connection, dim_driver, ["driver_id"], build_drivers(seasons, silver_root))
        changed["dim_team"] = upsert(
            connection, dim_team, ["constructor_id"], build_teams(seasons, silver_root))

        # Circuits go first, because every race needs the number of its circuit
        numbers = key_map(connection, dim_circuit, "circuit_id", "circuit_key")
        races["circuit_key"] = races.pop("circuit_id").map(numbers).astype("Int64")
        changed["dim_race"] = upsert(connection, dim_race, ["season", "round"], races)
    return changed
