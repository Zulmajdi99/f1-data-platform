"""Tests for the silver layer. Fake bronze files are written to a temporary folder."""
import json
import math

import pandas as pd
import pytest

from f1platform import silver
from f1platform.checks import DataQualityError

SEASON = {"season": 2024}


# ---------- helpers: build a tiny fake season in bronze format ----------

def put_bronze(root, endpoint, data, filename="20240101T000000_000000Z.json"):
    """Write one bronze file (same envelope as the real bronze writer)."""
    folder = root / "jolpica" / endpoint / "season=2024"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / filename
    path.write_text(json.dumps({"metadata": {"endpoint": endpoint}, "data": data}), encoding="utf-8")
    return path


def fake_result(i):
    """Driver i finishes in position i (10 drivers -> passes the 10..40 rule)."""
    return {"number": str(i), "position": str(i), "positionText": str(i),
            "points": str(max(0, 11 - i)), "grid": str(i), "laps": "57", "status": "Finished",
            "Driver": {"driverId": f"d{i}", "code": f"D{i:02d}"},
            "Constructor": {"constructorId": "team"}}


def land_fake_season(root):
    race = {"season": "2024", "round": "1", "raceName": "Las Vegas Grand Prix",
            "Circuit": {"circuitId": "vegas", "Location": {"long": "-115.173"}},
            "date": "2024-11-23", "time": "06:00:00Z"}
    put_bronze(root, "races", [race])
    put_bronze(root, "results", [{"season": "2024", "round": "1",
                                  "Results": [fake_result(i) for i in range(1, 11)]}])
    put_bronze(root, "sprint", [])
    put_bronze(root, "qualifying", [{"season": "2024", "round": "1", "QualifyingResults": [
        {"number": "1", "position": "1", "Driver": {"driverId": "d1"},
         "Constructor": {"constructorId": "team"}, "Q1": "1:30.031", "Q2": "1:29.374", "Q3": "1:29.179"}]}])
    put_bronze(root, "drivers", [{"driverId": f"d{i}", "code": f"D{i:02d}", "givenName": "A",
                                  "familyName": f"Driver{i}", "dateOfBirth": "2000-01-01",
                                  "nationality": "X"} for i in range(1, 11)])
    put_bronze(root, "constructors", [{"constructorId": "team", "name": "Team", "nationality": "X"}])
    put_bronze(root, "circuits", [{"circuitId": "vegas", "circuitName": "Las Vegas Strip Circuit",
                                   "Location": {"lat": "36.1", "long": "-115.173",
                                                "locality": "Las Vegas", "country": "USA"}}])


# ---------- reading bronze ----------

def test_latest_bronze_file_picks_newest(tmp_path):
    put_bronze(tmp_path, "races", [1], "20240101T000000_000000Z.json")
    newest = put_bronze(tmp_path, "races", [2], "20240301T000000_000000Z.json")
    assert silver.latest_bronze_file("jolpica", "races", SEASON, tmp_path) == newest


def test_latest_bronze_file_on_empty_shelf_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        silver.latest_bronze_file("jolpica", "races", SEASON, tmp_path)


# ---------- cleaning ----------

@pytest.mark.parametrize("text, expected", [
    ("1:32.608", 92.608), ("58.1", 58.1), ("1:31:44.742", 5504.742)])
def test_lap_time_to_seconds(text, expected):
    assert silver.lap_time_to_seconds(text) == pytest.approx(expected)


@pytest.mark.parametrize("missing", [None, "", float("nan")])
def test_lap_time_to_seconds_missing_is_nan(missing):
    assert math.isnan(silver.lap_time_to_seconds(missing))


def test_results_have_real_types_and_sorted_rows():
    races = [{"season": "2024", "round": "1", "Results": [fake_result(2), fake_result(1)]}]
    df = silver.results_to_frame(races)
    assert df["position"].tolist() == [1, 2]                  # sorted, not bronze order
    assert str(df["position"].dtype) == "Int64"
    assert df["points"].dtype == "float64"
    assert df["race_time_ms"].isna().all()                    # missing column became empty


def test_old_season_without_codes_or_fastest_laps_still_works():
    old = [{"season": "1950", "round": "1", "Results": [
        {"number": "2", "position": "1", "positionText": "1", "points": "9",
         "Driver": {"driverId": "farina"}, "Constructor": {"constructorId": "alfa"},
         "grid": "1", "laps": "70", "status": "Finished"}]}]
    df = silver.results_to_frame(old)
    assert df.loc[0, "driver_id"] == "farina"
    assert df["driver_code"].isna().all()
    assert df["fastest_lap_seconds"].isna().all()


def test_las_vegas_2023_utc_date_is_kept():
    race = {"season": "2023", "round": "21", "raceName": "Las Vegas Grand Prix",
            "Circuit": {"circuitId": "vegas", "Location": {"long": "-115.173"}},
            "date": "2023-11-19", "time": "06:00:00Z"}
    df = silver.races_to_frame([race])
    assert df.loc[0, "race_start_utc"] == pd.Timestamp("2023-11-19 06:00", tz="UTC")
    assert df.loc[0, "race_date_local"] == pd.Timestamp("2023-11-18")   # Saturday evening there


def test_las_vegas_2024_mistake_in_jolpica_is_repaired():
    race = {"season": "2024", "round": "22", "raceName": "Las Vegas Grand Prix",
            "Circuit": {"circuitId": "vegas", "Location": {"long": "-115.173"}},
            "date": "2024-11-23", "time": "06:00:00Z"}
    df = silver.races_to_frame([race])
    assert df.loc[0, "race_start_utc"] == pd.Timestamp("2024-11-24 06:00", tz="UTC")
    assert df.loc[0, "race_date_local"] == pd.Timestamp("2024-11-23")


def test_qualifying_knocked_out_driver_has_empty_q2_q3():
    races = [{"season": "2024", "round": "1", "QualifyingResults": [
        {"number": "2", "position": "20", "Driver": {"driverId": "x"},
         "Constructor": {"constructorId": "y"}, "Q1": "1:31.000"}]}]
    df = silver.qualifying_to_frame(races)
    assert df.loc[0, "q1_seconds"] == pytest.approx(91.0)
    assert df[["q2_seconds", "q3_seconds"]].isna().all().all()


# ---------- writing silver + the big promise: reruns are identical ----------

def test_parquet_round_trip_keeps_types(tmp_path):
    races = [{"season": "2024", "round": "1", "Results": [fake_result(1)]}]
    df = silver.results_to_frame(races)
    silver.write_silver(df, "jolpica", "results", SEASON, tmp_path)
    back = silver.read_silver("jolpica", "results", SEASON, tmp_path)
    pd.testing.assert_frame_equal(back, df)


def test_build_twice_gives_identical_bytes(tmp_path):
    bronze_root, silver_root = tmp_path / "bronze", tmp_path / "silver"
    land_fake_season(bronze_root)

    first = silver.build_jolpica_season(2024, bronze_root, silver_root)
    first_prints = {t: silver.file_sha256(p) for t, p in first.items()}
    second = silver.build_jolpica_season(2024, bronze_root, silver_root)
    second_prints = {t: silver.file_sha256(p) for t, p in second.items()}

    assert first_prints == second_prints
    assert list(silver_root.rglob("*.tmp")) == []


def test_build_writes_nothing_when_a_check_fails(tmp_path):
    bronze_root, silver_root = tmp_path / "bronze", tmp_path / "silver"
    land_fake_season(bronze_root)
    put_bronze(bronze_root, "results", [{"season": "2024", "round": "1",   # newer file, only 1 driver
                                         "Results": [fake_result(1)]}], "20240201T000000_000000Z.json")
    with pytest.raises(DataQualityError):
        silver.build_jolpica_season(2024, bronze_root, silver_root)
    assert not silver_root.exists()
