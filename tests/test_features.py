"""Tests for the feature table. The most important ones prove that no clue has seen the answer."""
import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine, insert
from sqlalchemy.exc import OperationalError
from sqlalchemy.pool import StaticPool

from f1platform import cli, features, laps
from f1platform.checks import DataQualityError
from f1platform.database import DatabaseNotConfiguredError
from f1platform.tables import (
    dim_circuit,
    dim_driver,
    dim_race,
    dim_team,
    fact_race_result,
    metadata,
)

START = pd.Timestamp("2024-09-01 13:00", tz="UTC")
DRIVERS = [f"driver_{number:02}" for number in range(12)]     # two drivers per team


def make_season(races=12, season=2024, seed=1):
    """A made-up season: 12 drivers in 6 teams, with a random result in every race."""
    dice = np.random.default_rng(seed)
    results, qualifying, weather = [], [], []
    for round_ in range(1, races + 1):
        race = {"season": season, "round": round_}
        finish, grid = dice.permutation(12) + 1, dice.permutation(12) + 1
        for number, driver in enumerate(DRIVERS):
            results.append({**race, "race_name": f"Race {round_}", "circuit_id": f"c{round_}",
                            "driver_id": driver, "constructor_id": f"team_{number // 2}",
                            "grid": grid[number], "position": finish[number],
                            "points": 13.0 - finish[number]})
            qualifying.append({**race, "driver_id": driver, "position": grid[number],
                               "q1_seconds": 80.0 + grid[number], "q2_seconds": None,
                               "q3_seconds": None})
        weather.append({**race, "air_temp_c": 20.0, "track_temp_c": 30.0,
                        "rain_before_start": False})
    return pd.DataFrame(results), pd.DataFrame(qualifying), pd.DataFrame(weather)


@pytest.fixture
def season():
    return make_season()


def row_of(table, round_, driver):
    return table[(table["round"] == round_) & (table["driver_id"] == driver)].iloc[0]


# ---------- No peeking ----------


def test_changing_the_last_result_changes_no_clue(season):
    results, qualifying, weather = season
    fake = results.copy()
    last = fake["round"] == 12
    fake.loc[last, "position"] = 13 - fake.loc[last, "position"]
    fake.loc[last, "points"] = 0.0

    real_table = features.build_pre_race(results, qualifying, weather)
    fake_table = features.build_pre_race(fake, qualifying, weather)
    pd.testing.assert_frame_equal(real_table[features.FEATURES], fake_table[features.FEATURES])
    assert not real_table["podium"].equals(fake_table["podium"])


def test_later_races_change_nothing_in_earlier_races(season):
    results, qualifying, weather = season
    everything = features.build_pre_race(results, qualifying, weather)
    only_five = features.build_pre_race(*(df[df["round"] <= 5] for df in season))
    pd.testing.assert_frame_equal(everything[everything["round"] <= 5], only_five)


# ---------- The clues ----------


def test_form_is_the_average_of_the_last_five_races(season):
    results, *_ = season
    table = features.build_pre_race(*season)
    mine = results[results["driver_id"] == "driver_03"].set_index("round")["position"]
    assert np.isnan(row_of(table, 1, "driver_03")["driver_form"])            # no past yet
    assert row_of(table, 2, "driver_03")["driver_form"] == mine[1]
    assert row_of(table, 8, "driver_03")["driver_form"] == pytest.approx(mine.loc[3:7].mean())


def test_team_form_uses_both_cars(season):
    results, *_ = season
    table = features.build_pre_race(*season)
    team = results[(results["constructor_id"] == "team_1") & (results["round"] == 1)]
    assert row_of(table, 2, "driver_03")["team_form"] == team["position"].mean()


def test_championship_starts_again_every_season():
    seasons = [make_season(season=2024), make_season(season=2025, seed=2)]
    table = features.build_pre_race(*(pd.concat(parts) for parts in zip(*seasons, strict=True)))
    assert table[table["round"] == 1]["championship_place"].isna().all()
    winner = seasons[1][0].query("round == 1 and position == 1")["driver_id"].item()
    second = table[(table["season"] == 2025) & (table["round"] == 2)]
    assert second.set_index("driver_id").loc[winner, "championship_place"] == 1


def test_a_pit_lane_start_goes_behind_everybody(season):
    results, qualifying, weather = season
    results.loc[0, "grid"] = 0
    row = row_of(features.build_pre_race(results, qualifying, weather), 1, results["driver_id"][0])
    assert row["pit_lane_start"] and row["grid"] == 12


def test_qualifying_gap_in_percent(season):
    table = features.build_pre_race(*season)
    first = table[table["round"] == 1].set_index("quali_position")["quali_gap_pct"]
    assert first[1] == 0
    assert first[12] == pytest.approx((92 / 81 - 1) * 100)


def test_a_driver_without_qualifying_stays_in_the_table(season):
    results, qualifying, weather = season
    table = features.build_pre_race(results, qualifying.iloc[1:], weather)
    assert len(table) == len(results)
    assert table["quali_position"].isna().sum() == 1


def test_weather_ignores_everything_after_the_start():
    minutes = [-30, -10, -1, 5]
    readings = pd.DataFrame({
        "reading_time_utc": [START + pd.Timedelta(minutes=m) for m in minutes],
        "air_temp_c": [20.0, 21.0, 22.0, 15.0], "track_temp_c": [30.0, 31.0, 32.0, 18.0],
        "rainfall": [1, 0, 0, 1]})               # rain too early, and rain after the start
    assert features.weather_before(readings, START) == {
        "air_temp_c": 22.0, "track_temp_c": 32.0, "rain_before_start": False}
    readings.loc[1, "rainfall"] = 1
    assert features.weather_before(readings, START)["rain_before_start"] is True
    assert features.weather_before(readings.iloc[3:], START)["air_temp_c"] is None


# ---------- Checks and saving ----------


def test_a_good_table_is_saved_and_read_back(season, tmp_path):
    table = features.build_pre_race(*season)
    path = features.save_pre_race(table, tmp_path / "features" / "pre_race.parquet")
    pd.testing.assert_frame_equal(features.read_pre_race(path), table)


def test_a_bad_table_is_not_saved(season, tmp_path):
    table = features.build_pre_race(*season)
    table["driver_form"] = table["finish_position"].astype(float)      # a clue that cheats
    path = tmp_path / "pre_race.parquet"
    with pytest.raises(DataQualityError, match="too good to be true"):
        features.save_pre_race(table, path)
    assert not path.exists()


def test_a_missing_podium_is_found(season):
    table = features.build_pre_race(*season)
    table.loc[table["podium"].idxmax(), "podium"] = False
    assert features.check_three_podiums(table)


# ---------- Reading from the database ----------


def small_warehouse():
    engine = create_engine("sqlite://", poolclass=StaticPool)
    metadata.create_all(engine, tables=[dim_circuit, dim_driver, dim_race, dim_team,
                                        fact_race_result])
    return engine


def test_load_results_translates_the_keys_back_into_names():
    engine = small_warehouse()
    with engine.begin() as connection:
        for table, row in [
            (dim_circuit, {"circuit_key": 1, "circuit_id": "monza", "circuit_name": "Monza"}),
            (dim_driver, {"driver_key": 7, "driver_id": "norris", "given_name": "Lando",
                          "family_name": "Norris"}),
            (dim_team, {"team_key": 3, "constructor_id": "mclaren", "team_name": "McLaren"}),
            (dim_race, {"race_key": 5, "season": 2024, "round": 16, "circuit_key": 1,
                        "race_name": "Italian Grand Prix", "race_date_local": START.date()}),
            (fact_race_result, {"race_key": 5, "driver_key": 7, "team_key": 3, "car_number": 4,
                                "grid": 1, "position": 3, "points": 16.0, "laps": 53}),
        ]:
            connection.execute(insert(table).values(row))
    assert features.load_results(engine).to_dict("records") == [
        {"season": 2024, "round": 16, "race_name": "Italian Grand Prix", "circuit_id": "monza",
         "driver_id": "norris", "constructor_id": "mclaren", "grid": 1, "position": 3,
         "points": 16.0}]


# ---------- The command ----------

ONE_LAP = {"season": 2024, "round": 1, "race_name": "Test", "circuit_id": "monza",
           "driver_id": "norris", "constructor_id": "mclaren", "lap_number": 5,
           "compound": "HARD", "tyre_age_laps": 4.0, "stint_number": 1.0, "lap_seconds": 80.0,
           "label": "clean"}

def test_the_command_saves_the_table(season, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(cli, "make_engine", lambda: "engine")
    monkeypatch.setattr(cli, "make_pre_race", lambda engine: features.build_pre_race(*season))
    monkeypatch.setattr(cli, "make_laps", lambda engine: pd.DataFrame([ONE_LAP]))
    monkeypatch.setattr(features, "PRE_RACE_PATH", tmp_path / "pre_race.parquet")
    monkeypatch.setattr(laps, "LAPS_PATH", tmp_path / "laps.parquet")
    assert cli.main(["features"]) == 0
    output = capsys.readouterr().out
    assert "144 rows from 12 races" in output
    assert "1 laps, 1 of them clean" in output
    assert (tmp_path / "pre_race.parquet").exists()
    assert (tmp_path / "laps.parquet").exists()


def test_an_empty_warehouse_gives_advice(monkeypatch, capsys):
    monkeypatch.setattr(cli, "make_engine", small_warehouse)
    assert cli.main(["features"]) == 1
    assert "python -m f1platform warehouse" in capsys.readouterr().out


@pytest.mark.parametrize(("error", "advice"), [
    (DatabaseNotConfiguredError("Add F1_DB_PASSWORD"), "F1_DB_PASSWORD"),
    (OperationalError("SELECT 1", {}, Exception("refused")), "Is it running"),
    (FileNotFoundError("qualifying/season=2024"), "missing in silver"),
])
def test_every_problem_gives_advice(monkeypatch, capsys, error, advice):
    def fail(engine):
        raise error

    monkeypatch.setattr(cli, "make_engine", lambda: "engine")
    monkeypatch.setattr(cli, "make_pre_race", fail)
    assert cli.main(["features"]) == 1
    assert advice in capsys.readouterr().out
