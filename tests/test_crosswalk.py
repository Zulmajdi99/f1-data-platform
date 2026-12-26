"""Tests for the crosswalks. Two fake races, ten teams with one driver each."""
import json

import pandas as pd
import pytest

from f1platform import cli, crosswalk
from f1platform.checks import DataQualityError
from f1platform.silver import file_sha256, read_silver, write_silver

NUMBERS = range(1, 11)
STARTS = {1: "2024-03-02T15:00:00+00:00", 2: "2024-11-03T17:00:00+00:00"}   # round -> start


def fake_season():
    """Round 1 is session 101 and round 2 is session 102, moved 90 minutes earlier by rain."""
    return {
        "calendar": [{"session_key": 101, "date_start": STARTS[1]},
                     {"session_key": 102, "date_start": "2024-11-03T15:30:00+00:00"}],
        "races": pd.DataFrame({
            "season": 2024, "round": [1, 2], "race_name": ["Bahrain", "Sao Paulo"],
            "race_start_utc": pd.to_datetime(list(STARTS.values()), utc=True)}),
        "results": pd.DataFrame([
            {"season": 2024, "round": rnd, "car_number": n, "driver_code": f"D{n:02d}",
             "driver_id": f"driver{n}", "constructor_id": f"team{n}"}
            for rnd in STARTS for n in NUMBERS]),
        "openf1_drivers": pd.DataFrame([
            {"session_key": key, "driver_number": n, "driver_code": f"D{n:02d}", "team_name": f"Team {n}"}
            for key in (101, 102) for n in NUMBERS]),
    }


def save(root, data):
    """Write the fake season where build_crosswalk will look for it."""
    folder = root / "bronze" / "openf1" / "sessions" / "year=2024"
    folder.mkdir(parents=True)
    text = json.dumps({"metadata": {}, "data": data["calendar"]})
    (folder / "20241231T000000_000000Z.json").write_text(text, encoding="utf-8")
    silver = root / "silver"
    write_silver(data["races"], "jolpica", "races", {"season": 2024}, silver)
    write_silver(data["results"], "jolpica", "results", {"season": 2024}, silver)
    for key, drivers in data["openf1_drivers"].groupby("session_key"):
        write_silver(drivers, "openf1", "drivers", {"year": 2024, "session_key": key}, silver)


def build(root):
    return crosswalk.build_crosswalk(2024, root / "bronze", root / "silver")


# ---------- matching ----------

def test_races_match_even_when_the_start_moved():
    data = fake_season()
    race_map = crosswalk.match_races(data["calendar"], data["races"])
    assert race_map[["round", "session_key", "minutes_apart"]].values.tolist() == [[1, 101, 0], [2, 102, -90]]


def test_cancelled_sessions_are_ignored():
    data = fake_season()
    data["calendar"][0]["is_cancelled"] = True
    assert crosswalk.match_races(data["calendar"], data["races"])["round"].tolist() == [2]


def test_one_driver_may_use_two_numbers(tmp_path):
    """Like Bearman in 2024: 38 for Ferrari, 50 for Haas."""
    data = fake_season()
    results, drivers = data["results"], data["openf1_drivers"]
    results.loc[(results["round"] == 2) & (results["car_number"] == 10), "car_number"] = 50
    drivers.loc[(drivers["session_key"] == 102) & (drivers["driver_number"] == 10), "driver_number"] = 50
    save(tmp_path, data)
    build(tmp_path)
    drivers = read_silver("crosswalk", "drivers", {"season": 2024}, tmp_path / "silver")
    assert drivers.loc[drivers["driver_id"] == "driver10", "driver_number"].tolist() == [10, 50]


# ---------- in the middle of a season ----------

def test_a_race_in_the_future_is_left_out(tmp_path):
    """Round 2 is on the calendar, but it has no timing data and no results yet."""
    data = fake_season()
    data["results"] = data["results"][data["results"]["round"] == 1]
    data["openf1_drivers"] = data["openf1_drivers"][data["openf1_drivers"]["session_key"] == 101]
    save(tmp_path, data)
    build(tmp_path)
    assert read_silver("crosswalk", "races", {"season": 2024}, tmp_path / "silver")["round"].tolist() == [1]


def test_a_race_that_jolpica_does_not_have_yet_waits(tmp_path):
    data = fake_season()
    data["results"] = data["results"][data["results"]["round"] == 1]
    save(tmp_path, data)
    build(tmp_path)
    assert read_silver("crosswalk", "races", {"season": 2024}, tmp_path / "silver")["round"].tolist() == [1]


# ---------- the whole build ----------

def test_build_writes_three_maps_and_is_idempotent(tmp_path):
    save(tmp_path, fake_season())
    before = {table: file_sha256(path) for table, path in build(tmp_path).items()}
    assert list(before) == ["races", "drivers", "teams"]
    assert {table: file_sha256(path) for table, path in build(tmp_path).items()} == before


def lose_a_race(data):
    data["races"] = data["races"].drop(index=1)


def lose_a_driver(data):
    data["results"] = data["results"].drop(index=0)


def change_a_code(data):
    data["openf1_drivers"].loc[0, "driver_code"] = "XXX"


def rename_a_team(data):
    data["openf1_drivers"].loc[0, "team_name"] = "New Name"


@pytest.mark.parametrize("break_it, rule", [
    (lose_a_race, "every session has a round"),
    (lose_a_driver, "every driver found in Jolpica"),
    (change_a_code, "driver codes agree"),
    (rename_a_team, "one team name per constructor"),
])
def test_each_problem_is_caught_and_nothing_is_written(tmp_path, break_it, rule):
    data = fake_season()
    break_it(data)
    save(tmp_path, data)
    with pytest.raises(DataQualityError, match=rule):
        build(tmp_path)
    assert not (tmp_path / "silver" / "crosswalk").exists()


# ---------- the command ----------

def test_command_success(monkeypatch, capsys):
    path = cli.SILVER_ROOT / "crosswalk" / "races" / "season=2024" / "part.parquet"
    monkeypatch.setattr(cli, "build_crosswalk", lambda season: {"races": path})
    assert cli.main(["crosswalk", "--season", "2024"]) == 0
    assert "crosswalk/races/season=2024/part.parquet" in capsys.readouterr().out


def test_command_says_what_to_run_first(monkeypatch, capsys):
    def fake_build(season):
        raise FileNotFoundError("nothing here")

    monkeypatch.setattr(cli, "build_crosswalk", fake_build)
    assert cli.main(["crosswalk", "--season", "2025"]) == 1
    assert "python -m f1platform openf1-sync --year 2025" in capsys.readouterr().out
