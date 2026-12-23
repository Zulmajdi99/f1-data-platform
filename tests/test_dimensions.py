"""Tests for the dimension tables. They use small silver files and no database."""
import pandas as pd
import pytest
from sqlalchemy.dialects import postgresql

from f1platform.dimensions import (
    build_drivers,
    build_races,
    build_teams,
    seasons_in_silver,
    to_records,
    upsert_statement,
)
from f1platform.silver import write_silver
from f1platform.tables import dim_circuit, dim_driver, dim_race, dim_team


@pytest.fixture
def silver(tmp_path):
    """Two tiny seasons: the team changes its name, and one driver is new."""
    def save(table, season, rows, source="jolpica"):
        write_silver(pd.DataFrame(rows), source, table, {"season": season}, tmp_path)

    norris = {"driver_id": "norris", "driver_code": "NOR", "permanent_number": 4}
    save("drivers", 2024, [norris])
    save("drivers", 2025, [{**norris, "permanent_number": 1},
                           {"driver_id": "hadjar", "driver_code": "HAD", "permanent_number": 6}])
    save("constructors", 2024, [{"constructor_id": "rb", "constructor_name": "Old Name"}])
    save("constructors", 2025, [{"constructor_id": "rb", "constructor_name": "New Name"}])
    save("races", 2024, [{"season": 2024, "round": 1, "race_name": "A", "circuit_id": "monza"},
                         {"season": 2024, "round": 2, "race_name": "B", "circuit_id": "spa"}])
    save("races", 2024, [{"season": 2024, "round": 1, "session_key": 9001}], source="crosswalk")
    return tmp_path


def test_a_driver_in_two_seasons_is_stored_once(silver):
    drivers = build_drivers([2024, 2025], silver)
    assert drivers["driver_id"].tolist() == ["hadjar", "norris"]


def test_the_newest_season_wins_in_any_order(silver):
    assert build_teams([2025, 2024], silver)["team_name"].tolist() == ["New Name"]


def test_a_race_without_openf1_is_kept(silver):
    races = build_races([2024], silver)
    assert races["round"].tolist() == [1, 2]
    assert to_records(races)[1]["session_key"] is None


def test_empty_values_become_none():
    df = pd.DataFrame({"code": pd.Series(["NOR", None], dtype="str"),
                       "born": pd.to_datetime(["1999-11-13", None])})
    assert to_records(df)[1] == {"code": None, "born": None}


@pytest.mark.parametrize("table", [dim_circuit, dim_driver, dim_race, dim_team])
def test_every_table_has_one_number_key(table):
    keys = [column.name for column in table.primary_key]
    assert len(keys) == 1 and keys[0].endswith("_key")


def test_seasons_are_found_in_silver(silver):
    assert seasons_in_silver(silver) == [2024]      # only 2024 has a crosswalk


def test_upsert_changes_the_name_but_never_the_keys():
    statement = upsert_statement(dim_team, ["constructor_id"], ["constructor_id", "team_name"])
    sql = str(statement.compile(dialect=postgresql.dialect()))
    update = sql.split("DO UPDATE SET")[1]
    assert "ON CONFLICT (constructor_id)" in sql
    assert "team_name = excluded.team_name" in update
    assert "team_key" not in update and "constructor_id" not in update
