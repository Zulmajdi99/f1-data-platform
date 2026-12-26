"""Tests with a real PostgreSQL. They EMPTY the database they use, so they only run when
F1_TEST_DB_NAME names a special test database. GitHub Actions does that; on a laptop they skip."""
import os

import pandas as pd
import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from f1platform.database import make_engine
from f1platform.settings import Settings
from f1platform.silver import read_silver, write_silver
from f1platform.strange import race_numbers
from f1platform.tables import metadata
from f1platform.warehouse import check_warehouse, load_warehouse

SEASON = 2024
SESSION = {"year": SEASON, "session_key": 9001}


@pytest.fixture
def engine():
    """An empty warehouse for every test."""
    name = os.environ.get("F1_TEST_DB_NAME", "")
    if "test" not in name:      # never touch the real database
        pytest.skip("needs a test database (F1_TEST_DB_NAME)")
    engine = make_engine(Settings(db_name=name))
    metadata.drop_all(engine)
    metadata.create_all(engine)
    yield engine
    engine.dispose()


def result_rows(points):
    """Norris wins, Piastri is second."""
    shared = {"season": SEASON, "round": 1, "constructor_id": "mclaren", "grid": 1, "laps": 2,
              "position_text": "1", "status": "Finished", "race_time_ms": 180_000,
              "fastest_lap_number": 2, "fastest_lap_seconds": 89.0}
    return [{**shared, "driver_id": "norris", "car_number": 4, "position": 1, "points": points[0]},
            {**shared, "driver_id": "piastri", "car_number": 81, "position": 2, "points": points[1]}]


@pytest.fixture
def silver(tmp_path):
    """One tiny season: 1 race, 2 drivers, 2 laps each, 1 pit stop."""
    def save(source, table, rows, partitions=None):
        write_silver(pd.DataFrame(rows), source, table, partitions or {"season": SEASON}, tmp_path)

    start = pd.Timestamp("2024-09-01 13:00", tz="UTC")
    save("jolpica", "circuits", [{"circuit_id": "monza", "circuit_name": "Monza", "country": "Italy"}])
    save("jolpica", "constructors", [{"constructor_id": "mclaren", "constructor_name": "McLaren"}])
    save("jolpica", "drivers", [
        {"driver_id": "norris", "permanent_number": 4, "given_name": "Lando", "family_name": "Norris"},
        {"driver_id": "piastri", "permanent_number": 81, "given_name": "Oscar", "family_name": "Piastri"}])
    save("jolpica", "races", [{"season": SEASON, "round": 1, "race_name": "Test Grand Prix",
                               "circuit_id": "monza", "race_date_local": start.tz_localize(None),
                               "race_start_utc": start}])
    save("jolpica", "results", result_rows((25.0, 18.0)))
    save("jolpica", "sprint", result_rows((8.0, 7.0)))
    save("crosswalk", "races", [{"season": SEASON, "round": 1, "session_key": 9001}])
    save("openf1", "laps", [
        {"session_key": 9001, "driver_number": car, "lap_number": lap, "lap_seconds": 90.0 + lap}
        for car in (4, 81) for lap in (1, 2)], SESSION)
    save("openf1", "stints", [
        {"session_key": 9001, "driver_number": car, "stint_number": 1, "lap_start": 1, "lap_end": 2,
         "compound": "SOFT", "tyre_age_at_start": 0} for car in (4, 81)], SESSION)
    save("openf1", "pit", [{"session_key": 9001, "driver_number": 4, "lap_number": 1,
                            "pit_lane_seconds": 22.5}], SESSION)
    return tmp_path


def problems(engine, silver):
    report = check_warehouse(engine, [SEASON], silver)
    return {rule: found for rule, found in report.items() if found}


def test_loading_twice_gives_the_same_warehouse(engine, silver):
    first = load_warehouse(engine, silver_root=silver)
    second = load_warehouse(engine, silver_root=silver)
    assert first[0] == {"dim_circuit": 1, "dim_driver": 2, "dim_team": 1, "dim_race": 1}
    assert set(second[0].values()) == {0}          # nothing left to change
    assert first[1] == second[1] == {SEASON: {
        "fact_race_result": 2, "fact_sprint_result": 2, "fact_lap": 4, "fact_pit_stop": 1}}
    assert problems(engine, silver) == {}


def test_a_changed_lap_is_noticed_and_repaired(engine, silver):
    load_warehouse(engine, silver_root=silver)
    with engine.begin() as connection:
        connection.execute(text("UPDATE fact_lap SET lap_seconds = 1 WHERE lap_number = 2"))
    assert list(problems(engine, silver)) == ["2024 fact_lap matches silver"]

    load_warehouse(engine, silver_root=silver)
    assert problems(engine, silver) == {}


def test_a_failed_load_changes_nothing(engine, silver):
    load_warehouse(engine, silver_root=silver)
    unknown_car = [{"session_key": 9001, "driver_number": 99, "lap_number": 1, "pit_lane_seconds": 20.0}]
    good_pit = pd.DataFrame(unknown_car).assign(driver_number=4, pit_lane_seconds=22.5)
    write_silver(pd.DataFrame(unknown_car), "openf1", "pit", SESSION, silver)
    with pytest.raises(IntegrityError):
        load_warehouse(engine, silver_root=silver)

    write_silver(good_pit, "openf1", "pit", SESSION, silver)
    assert problems(engine, silver) == {}          # the old rows are all still there


def test_a_season_with_fastf1_timing(engine, silver):
    """The same tiny race, but in 2021. Its laps are in the fastf1 folder."""
    for table in ("circuits", "constructors", "drivers"):
        write_silver(read_silver("jolpica", table, {"season": SEASON}, silver),
                     "jolpica", table, {"season": 2021}, silver)
    for source, table in (("jolpica", "races"), ("jolpica", "results"), ("jolpica", "sprint"),
                          ("crosswalk", "races")):
        df = read_silver(source, table, {"season": SEASON}, silver).assign(season=2021)
        if source == "crosswalk":
            df["session_key"] = 6274
        write_silver(df, source, table, {"season": 2021}, silver)
    for table in ("laps", "stints", "pit"):
        df = read_silver("openf1", table, SESSION, silver).assign(session_key=6274)
        write_silver(df, "fastf1", table, {"year": 2021, "session_key": 6274}, silver)

    _, loaded = load_warehouse(engine, silver_root=silver)
    assert loaded[2021] == loaded[SEASON]
    report = check_warehouse(engine, [2021, SEASON], silver)
    assert len(report) == 8 and not any(report.values())


def test_the_numbers_of_a_race(engine, silver):
    """2 drivers with 2 laps each, and 1 pit stop. Lap times and tyres are all known."""
    load_warehouse(engine, silver_root=silver)
    [race] = race_numbers(engine, SEASON).to_dict("records")
    assert (race["drivers"], race["race_laps"], race["usual_laps"]) == (2, 2, 2)
    assert (race["pct_laps_found"], race["pct_no_time"], race["pct_no_tyre"]) == (100, 0, 0)
    assert (race["stops_per_driver"], race["middle_stop_seconds"]) == (0.5, 22.5)
