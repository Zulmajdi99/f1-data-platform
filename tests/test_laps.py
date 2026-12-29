"""Tests for the lap table. The small races are made up; one test uses a database in memory."""
from datetime import date

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine

from f1platform import laps
from f1platform.checks import DataQualityError
from f1platform.tables import (
    dim_circuit,
    dim_driver,
    dim_race,
    dim_team,
    fact_lap,
    fact_pit_stop,
    metadata,
)


def make_race(drivers=6, race_laps=30, wear=0.05, fuel=-0.04, season=2025):
    """Every tyre loses `wear` per lap. Every lap, the car gets `fuel` seconds lighter.
    The drivers stop on different laps, so on one lap the tyres have different ages."""
    rows = []
    for number in range(drivers):
        stop, age = 8 + 3 * number, 0
        for lap in range(1, race_laps + 1):
            rows.append({
                "season": season, "round": 1, "race_name": "Test", "circuit_id": "test",
                "driver_id": f"d{number}", "constructor_id": "t", "lap_number": lap,
                "compound": "MEDIUM" if lap <= stop else "HARD", "tyre_age_laps": float(age),
                "stint_number": 1.0 if lap <= stop else 2.0, "is_pit_out_lap": lap == stop + 1,
                "pit_in": lap == stop,
                "lap_seconds": 90 + 0.3 * number + wear * age + fuel * lap})
            age = 0 if lap == stop else age + 1
    return pd.DataFrame(rows)


def label_of(table, driver, lap):
    return table.set_index(["driver_id", "lap_number"]).loc[(driver, lap), "label"]


def test_first_lap_and_pit_stops_are_labelled():
    table = laps.label_laps(make_race())
    assert label_of(table, "d0", 1) == "first lap"
    assert [label_of(table, "d0", lap) for lap in (7, 8, 9, 10)] == [
        "clean", "pit stop", "pit stop", "clean"]


def test_the_lap_after_a_stop_is_found_without_the_out_lap_column():
    race = make_race().assign(is_pit_out_lap=None)      # borrowed laps have no such column
    assert label_of(laps.label_laps(race), "d0", 9) == "pit stop"


def test_safety_car_and_slow_lap_are_different():
    race = make_race()
    race.loc[race["lap_number"] == 5, "lap_seconds"] *= 1.4                      # everybody
    race.loc[(race["lap_number"] == 6) & (race["driver_id"] == "d3"), "lap_seconds"] *= 1.2
    table = laps.label_laps(race)
    assert set(table.loc[table["lap_number"] == 5, "label"]) == {"safety car"}
    assert label_of(table, "d3", 6) == "slow lap"
    assert label_of(table, "d2", 6) == "clean"


def test_one_rain_tyre_makes_it_a_rain_race():
    race = make_race()
    race.loc[(race["lap_number"] == 20) & (race["driver_id"] == "d1"), "compound"] = "INTERMEDIATE"
    table = laps.label_laps(race)
    assert "clean" not in set(table["label"])
    assert not laps.check_enough_clean(table)       # a rain race is not a problem


def test_nothing_is_deleted():
    race = make_race()
    race.loc[3, "lap_seconds"] = None
    race.loc[4, "compound"] = "UNKNOWN"
    table = laps.label_laps(race)
    assert len(table) == len(race)
    assert table["label"].value_counts()[["no time", "no tyre"]].tolist() == [1, 1]


def test_fair_seconds_show_the_wear_that_the_fuel_hides():
    clean = laps.compare_laps(laps.label_laps(make_race(drivers=8, race_laps=40)))
    one = clean[(clean["driver_id"] == "d7") & (clean["compound"] == "MEDIUM")]
    line = {seconds: np.polyfit(one["tyre_age_laps"], one[seconds], 1)[0]
            for seconds in ("naive_seconds", "fair_seconds")}
    assert line["naive_seconds"] == pytest.approx(0.01)     # wear 0.05 and fuel -0.04 together
    assert line["fair_seconds"] > 0.02                      # the fuel is gone


def test_by_tyre_age_leaves_out_small_groups():
    clean = laps.compare_laps(laps.label_laps(make_race()))
    assert laps.by_tyre_age(clean, "fair_seconds", fewest=1).notna().any(axis=None)
    assert laps.by_tyre_age(clean, "fair_seconds", fewest=10_000).isna().all(axis=None)


def test_a_bad_table_is_not_saved(tmp_path):
    table = laps.label_laps(make_race())
    path = laps.save_laps(table, tmp_path / "laps.parquet")
    assert len(laps.read_laps(path)) == len(table)
    twice = pd.concat([table, table.head(1)])
    with pytest.raises(DataQualityError):
        laps.save_laps(twice, tmp_path / "bad.parquet")
    assert not (tmp_path / "bad.parquet").exists()


def test_load_laps_finds_the_stop_on_the_right_lap():
    engine = create_engine("sqlite://")
    metadata.create_all(engine)
    with engine.begin() as connection:
        connection.execute(dim_circuit.insert(), {"circuit_key": 1, "circuit_id": "monza",
                                                  "circuit_name": "Monza"})
        connection.execute(dim_race.insert(), {"race_key": 1, "season": 2025, "round": 1,
                                               "race_name": "Test", "circuit_key": 1,
                                               "race_date_local": date(2025, 3, 1)})
        connection.execute(dim_driver.insert(), [
            {"driver_key": key, "driver_id": name, "given_name": name, "family_name": name}
            for key, name in ((1, "a"), (2, "b"))])
        connection.execute(dim_team.insert(), {"team_key": 1, "constructor_id": "t",
                                               "team_name": "T"})
        connection.execute(fact_lap.insert(), [
            {"race_key": 1, "driver_key": driver, "team_key": 1, "lap_number": lap}
            for driver in (1, 2) for lap in (1, 2, 3)])
        connection.execute(fact_pit_stop.insert(), {"race_key": 1, "driver_key": 1, "team_key": 1,
                                                    "lap_number": 2})
    table = laps.load_laps(engine)
    assert len(table) == 6
    stops = table[table["pit_in"].astype(bool)]
    assert stops[["driver_id", "lap_number"]].to_numpy().tolist() == [["a", 2]]
