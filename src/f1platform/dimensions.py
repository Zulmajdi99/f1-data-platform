"""Silver -> gold: build the dimension tables and load them into PostgreSQL."""
from collections.abc import Iterable

import pandas as pd
from sqlalchemy import Connection, Engine, Table, insert, select

from f1platform.silver import read_silver
from f1platform.tables import dim_circuit, dim_driver, dim_race, dim_team

# ---------- Silver -> one clean table over all seasons ----------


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


def load_dimensions(engine: Engine, seasons: Iterable[int], silver_root=None) -> dict[str, int]:
    """Fill the four dimension tables in one transaction: all of them, or none.
    Returns {table name: number of rows}."""
    seasons = list(seasons)
    circuits = build_circuits(seasons, silver_root)
    drivers = build_drivers(seasons, silver_root)
    teams = build_teams(seasons, silver_root)
    races = build_races(seasons, silver_root)

    with engine.begin() as connection:
        connection.execute(insert(dim_circuit), to_records(circuits))
        connection.execute(insert(dim_driver), to_records(drivers))
        connection.execute(insert(dim_team), to_records(teams))

        # Circuits go first, because every race needs the number of its circuit
        numbers = key_map(connection, dim_circuit, "circuit_id", "circuit_key")
        races["circuit_key"] = races.pop("circuit_id").map(numbers).astype("Int64")
        connection.execute(insert(dim_race), to_records(races))

    return {"dim_circuit": len(circuits), "dim_driver": len(drivers),
            "dim_team": len(teams), "dim_race": len(races)}
