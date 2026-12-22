"""Tests for telemetry. A small fake race: laps of 10 seconds at a steady 180 km/h (50 m/s)."""
import functools

import pandas as pd
import pytest

from f1platform import bronze, cli, silver, telemetry
from f1platform.checks import DataQualityError, check_telemetry
from f1platform.incremental import landed_endpoints
from f1platform.silver_openf1 import laps_to_frame
from fakes import FakeApiClient

START = pd.Timestamp("2024-06-30T13:00:00Z")
RACE = {"year": 2024, "session_key": 1}


def at(seconds):
    return (START + pd.Timedelta(seconds=seconds)).isoformat()


def sample(seconds, **changes):
    row = {"session_key": 1, "driver_number": 14, "date": at(seconds), "speed": 180,
           "throttle": 99, "brake": 0, "n_gear": 7, "rpm": 11000, "drs": 0}
    return {**row, **changes}


def make_laps(last_lap_seconds=10.0):
    """Three laps. Lap 1 has no time, just like in many real races."""
    times = [None, 10.0, last_lap_seconds]
    return laps_to_frame([
        {"session_key": 1, "driver_number": 14, "lap_number": n + 1,
         "date_start": at(n * 10), "lap_duration": time} for n, time in enumerate(times)])


# One reading every half second, from 5 s before the start until 10 s after the finish
SAMPLES = [sample(s / 2) for s in range(-10, 80)]


def test_readings_get_the_right_lap_and_the_rest_is_dropped():
    df = telemetry.telemetry_to_frame(SAMPLES, make_laps())
    assert df.groupby("lap_number").size().to_dict() == {1: 20, 2: 20, 3: 20}
    assert df["sample_time_utc"].min() == START


def test_distance_restarts_every_lap():
    df = telemetry.telemetry_to_frame(SAMPLES, make_laps())
    # the last reading is at 9.5 s, and 9.5 s x 50 m/s = 475 m
    assert df.groupby("lap_number")["distance_m"].max().round(6).tolist() == [475, 475, 475]


def test_unfinished_last_lap_is_left_out():
    df = telemetry.telemetry_to_frame(SAMPLES, make_laps(last_lap_seconds=None))
    assert sorted(df["lap_number"].unique()) == [1, 2]


def test_sensor_glitches_become_empty():
    glitches = [sample(1, throttle=104), sample(2, brake=104), sample(3, n_gear=75), sample(4)]
    df = telemetry.telemetry_to_frame(glitches, make_laps())
    assert df["throttle_pct"].isna().tolist() == [True, False, False, False]
    assert df["brake_pct"].isna().tolist() == [False, True, False, False]
    assert df["gear"].isna().tolist() == [False, False, True, False]


def failed_rules(samples):
    laps = make_laps()
    report = check_telemetry(telemetry.telemetry_to_frame(samples, laps), laps)
    return [rule for rule, problems in report.items() if problems]


@pytest.mark.parametrize("samples, rule", [
    (SAMPLES + [SAMPLES[20]], "telemetry: one row per moment"),
    (SAMPLES[:50], "telemetry: every finished lap has data"),
    (SAMPLES[:60], "telemetry: every lap about equally long"),
    ([sample(s / 2, speed=900) for s in range(60)], "telemetry: speed 0..400 km/h"),
])
def test_each_rule_catches_its_problem(samples, rule):
    assert failed_rules(SAMPLES) == []
    assert rule in failed_rules(samples)


# ---------- the whole trip: API -> bronze -> silver ----------

@pytest.fixture
def world(tmp_path, monkeypatch):
    """Temporary bronze and silver folders, and a fake OpenF1 that only knows car 14."""
    lake, clean = tmp_path / "bronze", tmp_path / "silver"
    monkeypatch.setattr(telemetry, "write_bronze", functools.partial(bronze.write_bronze, root=lake))
    monkeypatch.setattr(telemetry, "read_manifest", functools.partial(bronze.read_manifest, lake))
    monkeypatch.setattr(cli, "build_telemetry", functools.partial(
        telemetry.build_telemetry, bronze_root=lake, silver_root=clean))
    monkeypatch.setattr(cli, "SILVER_ROOT", clean)
    silver.write_silver(make_laps(), "openf1", "laps", RACE, clean)

    client = FakeApiClient(lambda path, params: SAMPLES if params["driver_number"] == 14 else [])
    monkeypatch.setattr(cli, "make_openf1_client", lambda: client)
    client.lake, client.clean = lake, clean
    return client


COMMAND = ["telemetry", "--year", "2024", "--session-key", "1", "--drivers"]


def test_second_run_downloads_nothing_and_gives_the_same_file(world, capsys):
    path = silver.silver_path("openf1", "car_data", {**RACE, "driver_number": 14}, world.clean)
    assert cli.main([*COMMAND, "14"]) == 0
    first = silver.file_sha256(path)
    assert cli.main([*COMMAND, "14"]) == 0
    assert silver.file_sha256(path) == first
    assert len(world.calls) == 1
    assert "1 drivers built | 0 failed" in capsys.readouterr().out


def test_unknown_car_fails_but_does_not_stop_the_others(world, capsys):
    assert cli.main([*COMMAND, "99", "14"]) == 1
    out = capsys.readouterr().out
    assert "1 drivers built | 1 failed" in out
    assert "FAILED car 99" in out


def test_bad_data_is_not_written(world):
    telemetry.write_bronze(SAMPLES[:50], "openf1", "car_data", {**RACE, "driver_number": 14})
    with pytest.raises(DataQualityError):
        cli.build_telemetry(2024, 1, 14)
    assert not (world.clean / "openf1" / "car_data").exists()


def test_telemetry_does_not_disturb_the_race_sync(world):
    telemetry.land_telemetry(world, 2024, 1, [14])
    assert landed_endpoints(telemetry.read_manifest()) == {1: {"car_data"}}
