"""Tests for the FastF1 silver tables: a tiny fake race, written as raw timing streams."""
import json
from datetime import UTC, datetime

import pandas as pd
import pytest

from f1platform import silver_fastf1 as sf
from f1platform.checks import DataQualityError
from f1platform.silver import file_sha256, read_silver

KEY = {"year": 2021, "session_key": 6214}


def clock(second):
    """90.5 -> '00:01:30.500'"""
    return f"00:{int(second // 60):02}:{second % 60:06.3f}"


def fake_streams(cars=18):
    """The race starts at 100 s. Everybody drives 4 laps of 90 s and pits at the end of lap 2."""
    timing, tyres = [], []
    for car in range(1, cars + 1):
        def add(second, update, car=car):
            timing.append((second, {"Lines": {str(car): update}}))
        add(10, {"InPit": False})
        for lap in range(1, 5):
            start = 100 + 90 * (lap - 1)
            for sector in range(3):
                add(start + 30 * (sector + 1), {"Sectors": {str(sector): {"Value": "30.000"}}})
            add(start + 90, {"NumberOfLaps": lap, "LastLapTime": {"Value": "1:30.000"}})
        add(275, {"InPit": True})
        add(300, {"InPit": False})

        def tyre(second, stint, car=car, **update):
            tyres.append((second, {"Lines": {str(car): {"Stints": {stint: update}}}}))
        tyre(5, "0", Compound="SOFT", TotalLaps=3, StartLaps=3)
        tyre(280, "0", TotalLaps=5)
        tyre(300, "1", Compound="HARD", TotalLaps=0, StartLaps=0)
        tyre(460, "1", TotalLaps=2)
    return {
        "session_info": [(0, {"Key": 6214})],
        "session_status": [(1, {"Status": "Inactive"}), (100, {"Status": "Started"})],
        "driver_list": [(0, {str(car): {"Tla": f"D{car}"} for car in range(1, cars + 1)}),
                        (1, {"1": {"TeamName": "Team"}})],
        "timing_data": sorted(timing, key=lambda row: row[0]),
        "timing_app_data": sorted(tyres, key=lambda row: row[0]),
        "weather": [(60, {"AirTemp": "20.9", "Humidity": "56.4", "Pressure": "1014.8", "Rainfall": "0",
                          "TrackTemp": "29.9", "WindDirection": "6", "WindSpeed": "1.0"})],
        "race_control": [
            (50, {"Messages": [{"Utc": "2021-03-28T15:00:00", "Category": "Other", "Message": "A"}]}),
            (70, {"Messages": {"1": {"Utc": "2021-03-28T15:00:10", "Lap": 1, "Message": "B"}}})],
    }


def land(root, streams, round_=1):
    def save(endpoint, name, text):
        folder = root / "fastf1" / endpoint / "season=2021" / f"round={round_}"
        folder.mkdir(parents=True)
        (folder / name).write_bytes(text.encode("utf-8-sig"))

    for endpoint, rows in streams.items():
        save(endpoint, "20261223T000000_000000Z.jsonStream",
             "".join(f"{clock(second)}{json.dumps(update)}\r\n" for second, update in rows))
    save("session_data", "20261223T000000_000000Z.json", json.dumps(
        {"StatusSeries": [{"SessionStatus": "Started", "Utc": "2021-03-28T15:03:00.000Z"}]}))


@pytest.fixture
def race(tmp_path):
    land(tmp_path / "bronze", fake_streams())
    sf.build_fastf1_race(2021, 1, tmp_path / "bronze", tmp_path / "silver")
    return {table: read_silver("fastf1", table, KEY, tmp_path / "silver")
            for table in ("drivers", "laps", "stints", "pit", "weather", "race_control")}


def test_laps(race):
    laps = race["laps"][race["laps"]["driver_number"] == 1]
    assert laps["lap_number"].tolist() == [1, 2, 3, 4]
    assert laps["lap_seconds"].tolist() == [90.0] * 4
    assert laps["is_pit_out_lap"].tolist() == [False, False, True, False]
    assert laps["lap_start_utc"].iloc[0] == pd.Timestamp("2021-03-28T15:03:00Z")
    assert laps["lap_start_utc"].iloc[1] == pd.Timestamp("2021-03-28T15:04:30Z")


def test_stints_and_pit_stops(race):
    stints = race["stints"][race["stints"]["driver_number"] == 1]
    columns = ["stint_number", "lap_start", "lap_end", "compound", "tyre_age_at_start"]
    assert stints[columns].values.tolist() == [[1, 1, 2, "SOFT", 3], [2, 3, 4, "HARD", 0]]
    assert race["pit"]["pit_lane_seconds"].tolist() == [25.0] * 18


def test_drivers_weather_and_messages(race):
    assert race["drivers"]["driver_code"].iloc[0] == "D1"
    assert race["drivers"]["team_name"].iloc[0] == "Team"       # came in a later update
    assert race["weather"]["reading_time_utc"].iloc[0] == pd.Timestamp("2021-03-28T15:02:20Z")
    assert race["race_control"]["message"].tolist() == ["A", "B"]


def test_wrong_tyre_counter_falls_back_to_the_pit_stops(tmp_path):
    streams = fake_streams()
    # Car 1: the counter of the second set never moves (this happened in Austria 2022)
    streams["timing_app_data"] = [
        (second, update) for second, update in streams["timing_app_data"]
        if not (second == 460 and "1" in update["Lines"])]
    land(tmp_path, streams)
    _, tables = sf.build_tables(2021, 1, tmp_path)
    stints = tables["stints"]
    assert stints[stints["driver_number"] == 1]["lap_end"].tolist() == [2, 4]
    assert stints[stints["driver_number"] == 1]["compound"].tolist() == ["SOFT", "HARD"]


def test_a_stop_without_new_tyres_keeps_one_stint():
    laps = pd.DataFrame({"lap_number": [1, 2, 3],
                         "PitInTime": [pd.NaT, pd.Timedelta(200, "s"), pd.NaT]})
    updates = [(pd.Timedelta(5, "s"), 0, {"Compound": "HARD", "StartLaps": 0})]
    stints = sf.stints_by_pit_stops(updates, laps)
    assert [(stint["lap_start"], stint["lap_end"]) for stint in stints] == [(1, 3)]


def test_clock_zero():
    zero = sf.clock_zero({"StatusSeries": [{"Utc": "2021-03-28T15:03:00.500Z", "SessionStatus": "Started"}]},
                         [["00:00:00.000", {"Status": "Inactive"}], ["00:03:00.500", {"Status": "Started"}]])
    assert zero == datetime(2021, 3, 28, 15, 0, tzinfo=UTC)


def test_same_bronze_gives_identical_files(tmp_path):
    land(tmp_path / "bronze", fake_streams())
    runs = [sf.build_fastf1_race(2021, 1, tmp_path / "bronze", tmp_path / name) for name in ("a", "b")]
    assert [file_sha256(path) for path in runs[0].values()] == [file_sha256(path) for path in runs[1].values()]


def test_failed_gate_writes_nothing(tmp_path):
    land(tmp_path / "bronze", fake_streams(cars=5))      # 5 drivers cannot be a race
    with pytest.raises(DataQualityError):
        sf.build_fastf1_race(2021, 1, tmp_path / "bronze", tmp_path / "silver")
    assert not (tmp_path / "silver").exists()


def test_a_bad_race_does_not_stop_the_others(tmp_path):
    land(tmp_path / "bronze", fake_streams(cars=5), round_=1)
    land(tmp_path / "bronze", fake_streams(), round_=2)
    built, failed = sf.build_fastf1_season(2021, tmp_path / "bronze", tmp_path / "silver")
    assert built == [2] and list(failed) == [1]
