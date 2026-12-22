"""Tests for the OpenF1 silver tables. A tiny fake race is written to a temporary folder."""
import json

import pandas as pd
import pytest

from f1platform import checks, silver
from f1platform import silver_openf1 as openf1
from f1platform.checks import DataQualityError

RACE = {"year": 2024, "session_key": 1}


# ---------- helpers: a fake race with 2 drivers and 4 laps ----------

def fake_race():
    """Raw OpenF1 rows. Each driver uses SOFT on laps 1-2 and HARD on laps 3-4."""
    drivers = [1, 44]
    return {
        "drivers": [{"session_key": 1, "driver_number": d, "name_acronym": f"D{d}",
                     "team_name": "Team"} for d in drivers],
        "laps": [{"session_key": 1, "driver_number": d, "lap_number": lap, "lap_duration": 90.5,
                  "date_start": "2024-03-02T15:00:00+00:00", "is_pit_out_lap": lap == 3}
                 for d in drivers for lap in range(1, 5)],
        "stints": [{"session_key": 1, "driver_number": d, "stint_number": n, "lap_start": start,
                    "lap_end": end, "compound": tyre, "tyre_age_at_start": 0}
                   for d in drivers for n, start, end, tyre in [(1, 1, 2, "SOFT"), (2, 3, 4, "HARD")]],
        "pit": [{"session_key": 1, "driver_number": d, "lap_number": 2, "lane_duration": 24.1,
                 "stop_duration": None, "date": "2024-03-02T15:03:00.5+00:00"} for d in drivers],
        "weather": [{"session_key": 1, "date": "2024-03-02T15:00:00+00:00", "track_temperature": 26.5}],
        "race_control": [],
        "session_result": [
            {"session_key": 1, "driver_number": 1, "position": 1, "duration": 362.0, "gap_to_leader": 0},
            {"session_key": 1, "driver_number": 44, "position": 2, "duration": None,
             "gap_to_leader": "+1 LAP"}],
    }


def land(root, race, key=1):
    """Write the fake race as bronze files (same envelope as the real bronze writer)."""
    for endpoint, data in race.items():
        folder = root / "openf1" / endpoint / "year=2024" / f"session_key={key}"
        folder.mkdir(parents=True)
        text = json.dumps({"metadata": {"endpoint": endpoint}, "data": data})
        (folder / "20240302T000000_000000Z.json").write_text(text, encoding="utf-8")


def clean_tables(race):
    return {table: build(race[table]) for table, build in openf1.OPENF1_RACE_BUILDERS.items()}


# ---------- cleaning ----------

def test_laps_get_proper_types():
    laps = openf1.laps_to_frame(fake_race()["laps"])
    assert str(laps["lap_start_utc"].dtype) == "datetime64[us, UTC]"
    assert str(laps["is_pit_out_lap"].dtype) == "boolean"
    assert str(laps["lap_number"].dtype) == "Int64"


def test_timestamps_with_and_without_fractions():
    rows = [{"session_key": 1, "date": "2024-03-02T15:00:01.500000+00:00", "message": "second"},
            {"session_key": 1, "date": "2024-03-02T15:00:01+00:00", "message": "first"}]
    assert openf1.race_control_to_frame(rows)["message"].tolist() == ["first", "second"]


def test_gap_is_split_into_seconds_and_laps():
    rows = [{"session_key": 1, "driver_number": n, "position": n, "gap_to_leader": gap}
            for n, gap in enumerate([0, 22.457, "+1 LAP", "+2 LAPS", None], start=1)]
    result = openf1.race_result_to_frame(rows)
    assert result["gap_seconds"].tolist()[:2] == [0.0, 22.457]
    assert result["gap_seconds"].isna().tolist() == [False, False, True, True, True]
    assert result["laps_down"].tolist()[2:4] == [1, 2]
    assert result["laps_down"].isna().tolist() == [True, True, False, False, True]


# ---------- quality gate ----------

def test_clean_race_passes_every_rule():
    report = checks.check_openf1_session(clean_tables(fake_race()))
    assert [rule for rule, problems in report.items() if problems] == []


@pytest.mark.parametrize("rule, break_it", [
    ("laps -> stints: exactly one tyre per completed lap", lambda race: race["stints"].pop()),
    ("laps: not empty", lambda race: race["laps"].clear()),
    ("result: not empty", lambda race: race["session_result"].clear()),
    ("laps: one row per driver per lap", lambda race: race["laps"].append(race["laps"][0])),
    ("laps -> drivers", lambda race: race["drivers"].pop()),
    ("result: exactly one winner", lambda race: race["session_result"][1].update(position=1)),
])
def test_each_problem_is_caught(rule, break_it):
    race = fake_race()
    break_it(race)
    assert checks.check_openf1_session(clean_tables(race))[rule] != []


def test_unfinished_last_lap_needs_no_tyre():
    """A retiring driver has one more lap than their last stint, and that lap has no time."""
    race = fake_race()
    race["laps"].append({"session_key": 1, "driver_number": 44, "lap_number": 5, "lap_duration": None})
    tables = clean_tables(race)
    assert checks.check_one_tyre_per_lap(tables["laps"], tables["stints"]) == []


def test_overlapping_stints_are_caught():
    tables = clean_tables(fake_race())
    tables["stints"].loc[0, "lap_end"] = 3   # lap 3 now has two tyres
    assert checks.check_one_tyre_per_lap(tables["laps"], tables["stints"]) != []


# ---------- bronze -> silver ----------

def test_build_writes_every_table_and_is_idempotent(tmp_path):
    land(tmp_path / "bronze", fake_race())
    first = openf1.build_openf1_race(**RACE, bronze_root=tmp_path / "bronze", silver_root=tmp_path / "silver")
    before = {table: silver.file_sha256(path) for table, path in first.items()}
    again = openf1.build_openf1_race(**RACE, bronze_root=tmp_path / "bronze", silver_root=tmp_path / "silver")
    assert set(before) == set(openf1.OPENF1_RACE_BUILDERS)
    assert {table: silver.file_sha256(path) for table, path in again.items()} == before
    assert len(pd.read_parquet(first["laps"])) == 8


def test_failed_gate_writes_nothing(tmp_path):
    race = fake_race()
    race["stints"].pop()
    land(tmp_path / "bronze", race)
    with pytest.raises(DataQualityError):
        openf1.build_openf1_race(**RACE, bronze_root=tmp_path / "bronze", silver_root=tmp_path / "silver")
    assert not (tmp_path / "silver").exists()


def test_build_year_continues_after_a_bad_race(tmp_path):
    bad = fake_race()
    bad["stints"].pop()
    land(tmp_path / "bronze", bad, key=1)
    land(tmp_path / "bronze", fake_race(), key=2)
    built, failed = openf1.build_openf1_year(2024, tmp_path / "bronze", tmp_path / "silver")
    assert built == [2]
    assert list(failed) == [1]


# ---------- Stints that claim the same lap ----------

def stint(number, start, end):
    return {"session_key": 1, "driver_number": 30, "stint_number": number,
            "lap_start": start, "lap_end": end, "compound": "SOFT", "tyre_age_at_start": 0}


def kept(stints):
    df = openf1.stints_to_frame(stints)
    return df[["stint_number", "lap_start", "lap_end"]].values.tolist()


def test_normal_stints_are_not_changed():
    assert kept([stint(1, 1, 20), stint(2, 21, 57)]) == [[1, 1, 20], [2, 21, 57]]


def test_melbourne_2025_later_stint_wins_and_impossible_stint_is_dropped():
    stints = [stint(1, 1, 1), stint(2, 2, 2), stint(3, 3, 1), stint(4, 2, 2), stint(5, 3, 3)]
    assert kept(stints) == [[1, 1, 1], [4, 2, 2], [5, 3, 3]]


def test_earlier_stint_is_cut_short():
    assert kept([stint(1, 1, 12), stint(2, 10, 30)]) == [[1, 1, 9], [2, 10, 30]]


def test_overlaps_are_never_mixed_between_drivers():
    other = {**stint(1, 1, 30), "driver_number": 44}
    assert kept([stint(1, 1, 30), other]) == [[1, 1, 30], [1, 1, 30]]
