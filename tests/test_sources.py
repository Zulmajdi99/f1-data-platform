"""Tests for the seasons before OpenF1: where the timing data comes from, and the crosswalk."""
import json

import pandas as pd
import pytest

from f1platform import cli, crosswalk
from f1platform.silver import read_silver, write_silver
from f1platform.silver_fastf1 import fastf1_calendar
from f1platform.sources import timing_source


@pytest.mark.parametrize("season, source", [(2021, "fastf1"), (2022, "fastf1"), (2023, "openf1")])
def test_every_season_has_one_source(season, source):
    assert timing_source(season) == source


def land_info(root, round_, key, start, offset):
    """The two raw files that the calendar needs."""
    for endpoint, text in {
        "timing_data": "",
        "session_info": "00:00:00.000" + json.dumps({"Key": key, "StartDate": start, "GmtOffset": offset}),
    }.items():
        folder = root / "fastf1" / endpoint / "season=2021" / f"round={round_}"
        folder.mkdir(parents=True)
        (folder / "20261223T000000_000000Z.jsonStream").write_text(text, encoding="utf-8")


@pytest.mark.parametrize("offset, utc", [("03:00:00", "15:00"), ("-05:00:00", "23:00")])
def test_calendar_turns_local_time_into_utc(tmp_path, offset, utc):
    land_info(tmp_path, 1, 6214, "2021-03-28T18:00:00", offset)
    race, = fastf1_calendar(2021, tmp_path)
    assert race["session_key"] == 6214
    assert pd.Timestamp(race["date_start"]) == pd.Timestamp(f"2021-03-28T{utc}Z")


def test_crosswalk_for_a_fastf1_season(tmp_path):
    bronze, silver = tmp_path / "bronze", tmp_path / "silver"
    land_info(bronze, 1, 6214, "2021-03-28T18:00:00", "03:00:00")
    numbers = range(1, 11)
    write_silver(pd.DataFrame({
        "season": [2021], "round": [1], "race_name": ["Bahrain"],
        "race_start_utc": [pd.Timestamp("2021-03-28T15:00Z")]}), "jolpica", "races", {"season": 2021}, silver)
    write_silver(pd.DataFrame([
        {"season": 2021, "round": 1, "car_number": n, "driver_code": f"D{n}", "driver_id": f"driver{n}",
         "constructor_id": f"team{n}"} for n in numbers]), "jolpica", "results", {"season": 2021}, silver)
    write_silver(pd.DataFrame([
        {"session_key": 6214, "driver_number": n, "driver_code": f"D{n}", "team_name": f"Team {n}"}
        for n in numbers]), "fastf1", "drivers", {"year": 2021, "session_key": 6214}, silver)

    crosswalk.build_crosswalk(2021, bronze, silver)
    races = read_silver("crosswalk", "races", {"season": 2021}, silver)
    assert races[["round", "session_key", "minutes_apart"]].values.tolist() == [[1, 6214, 0]]


def test_command_names_the_right_downloads(monkeypatch, capsys):
    def fake_build(season):
        raise FileNotFoundError("nothing here")

    monkeypatch.setattr(cli, "build_crosswalk", fake_build)
    assert cli.main(["crosswalk", "--season", "2021"]) == 1
    output = capsys.readouterr().out
    assert "fastf1-sync --season 2021" in output and "openf1" not in output
