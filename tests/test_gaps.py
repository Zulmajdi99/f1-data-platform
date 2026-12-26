"""Tests for filling gaps. One tiny race: OpenF1 has laps 1 and 3 of Norris, Jolpica has all 3."""
import pandas as pd
import pytest

from f1platform.checks import DataQualityError
from f1platform.gaps import fill_gap, read_timing
from f1platform.silver import write_silver
from f1platform.silver_openf1 import laps_to_frame, pit_to_frame
from fakes import FakeApiClient

SEASON, ROUND, KEY = 2025, 6, 9001


@pytest.fixture
def silver(tmp_path):
    season = {"season": SEASON}
    session = {"year": SEASON, "session_key": KEY}
    write_silver(pd.DataFrame({"round": [ROUND], "driver_id": ["norris"], "car_number": [4]}),
                 "jolpica", "results", season, tmp_path)
    write_silver(pd.DataFrame({"round": [ROUND], "session_key": [KEY]}),
                 "crosswalk", "races", season, tmp_path)
    laps = [{"session_key": KEY, "driver_number": 4, "lap_number": lap, "lap_duration": seconds}
            for lap, seconds in ((1, 95.0), (3, 90.0))]
    write_silver(laps_to_frame(laps), "openf1", "laps", session, tmp_path)
    write_silver(pit_to_frame([]), "openf1", "pit", session, tmp_path)
    return tmp_path


def jolpica(third_lap="1:30.000", driver="norris", **race):
    """A fake Jolpica with one race. Lap 1 differs from OpenF1, as in the real data."""
    times = {"1": "1:39.000", "2": "1:31.500", "3": third_lap}
    race = race or {"Laps": [{"number": number, "Timings": [{"driverId": driver, "time": time}]}
                             for number, time in times.items()]}
    answer = {"MRData": {"total": "3", "limit": "100", "offset": "0", "RaceTable": {
        "Races": [{"season": str(SEASON), "round": str(ROUND), **race}]}}}
    return FakeApiClient(lambda path, params: answer)


def fill(client, table, silver, bronze="bronze"):
    return fill_gap(client, table, SEASON, ROUND, silver / bronze, silver)


def test_only_the_missing_lap_is_borrowed(silver):
    assert fill(jolpica(), "laps", silver) == 1
    laps = read_timing("laps", SEASON, KEY, silver).sort_values("lap_number")
    assert laps["lap_seconds"].tolist() == [95.0, 91.5, 90.0]        # lap 1 is still ours
    assert laps["data_source"].tolist() == ["openf1", "jolpica", "openf1"]


def test_filling_twice_changes_nothing(silver):
    assert fill(jolpica(), "laps", silver) == 1
    assert fill(jolpica(), "laps", silver, "bronze2") == 1
    assert len(read_timing("laps", SEASON, KEY, silver)) == 3


def test_pit_stops_with_minutes(silver):
    stops = [{"driverId": "norris", "lap": "2", "duration": "22.500"},
             {"driverId": "norris", "lap": "3", "duration": "14:39.800"}]      # a red flag
    assert fill(jolpica(PitStops=stops), "pit", silver) == 2
    assert read_timing("pit", SEASON, KEY, silver)["pit_lane_seconds"].tolist() == [22.5, 879.8]


@pytest.mark.parametrize(("client", "rule"), [
    (jolpica(third_lap="1:33.000"), "same time"),       # the sources disagree: do not trust it
    (jolpica(driver="unknown"), "car number"),
])
def test_untrusted_rows_are_not_saved(silver, client, rule):
    with pytest.raises(DataQualityError, match=rule):
        fill(client, "laps", silver)
    assert len(read_timing("laps", SEASON, KEY, silver)) == 2


def test_a_race_without_a_gap_is_read_as_before(silver):
    laps = read_timing("laps", SEASON, KEY, silver)
    assert laps["data_source"].unique().tolist() == ["openf1"]
