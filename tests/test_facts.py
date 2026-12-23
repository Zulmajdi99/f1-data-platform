"""Tests for the fact tables. Small made-up tables and no database."""
import pandas as pd
import pytest

from f1platform.facts import add_keys, add_tyres, build_results
from f1platform.tables import (
    fact_lap,
    fact_pit_stop,
    fact_race_result,
    fact_sprint_result,
    metadata,
)


@pytest.fixture
def laps():
    return pd.DataFrame({"session_key": 9001, "driver_number": 4, "lap_number": [1, 2, 3, 4]})


@pytest.fixture
def stints():
    """New mediums for laps 1-2, then softs that already did 3 laps. Lap 4 has no stint."""
    return pd.DataFrame({
        "session_key": 9001, "driver_number": 4, "stint_number": [1, 2],
        "lap_start": [1, 3], "lap_end": [2, 3],
        "compound": ["MEDIUM", "SOFT"], "tyre_age_at_start": [0, 3]})


def test_every_lap_gets_its_tyre(laps, stints):
    df = add_tyres(laps, stints)
    assert df["compound"].tolist()[:3] == ["MEDIUM", "MEDIUM", "SOFT"]
    assert df["tyre_age_laps"].tolist()[:3] == [0, 1, 3]


def test_a_lap_without_a_stint_is_kept(laps, stints):
    df = add_tyres(laps, stints)
    assert len(df) == 4
    assert pd.isna(df["compound"].iloc[3])


def test_car_number_becomes_driver_and_team(laps):
    entries = pd.DataFrame({"car_number": [4], "race_key": [16], "driver_key": [34], "team_key": [9]})
    df = add_keys(laps, entries)
    assert df[["race_key", "driver_key", "team_key"]].iloc[0].tolist() == [16, 34, 9]
    assert "driver_number" not in df


def test_an_unknown_car_gets_an_empty_key(laps):
    entries = pd.DataFrame({"car_number": [81], "race_key": [16], "driver_key": [39], "team_key": [9]})
    assert add_keys(laps, entries)["driver_key"].isna().all()


def test_results_use_the_dimension_numbers():
    results = pd.DataFrame({
        "season": [2024], "round": [16], "driver_id": ["norris"], "constructor_id": ["mclaren"],
        "car_number": [4], "grid": [1], "position": [3], "position_text": ["3"], "points": [16.0],
        "laps": [53], "status": ["Finished"], "race_time_ms": [4_485_000],
        "fastest_lap_number": [53], "fastest_lap_seconds": [81.4]})
    races = pd.DataFrame({"season": [2024], "round": [16], "race_key": [39]})
    row = build_results(results, races, {"norris": 34}, {"mclaren": 9}).iloc[0]
    assert (row["race_key"], row["driver_key"], row["team_key"]) == (39, 34, 9)


@pytest.mark.parametrize("table", [fact_race_result, fact_sprint_result, fact_lap, fact_pit_stop])
def test_every_fact_points_to_race_driver_and_team(table):
    targets = {key.column.table.name for key in table.foreign_keys}
    assert targets == {"dim_race", "dim_driver", "dim_team"}
    assert table.name in metadata.tables
