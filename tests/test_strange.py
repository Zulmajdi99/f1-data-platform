"""Tests for the yellow cards. Every test takes one normal race and makes one number strange."""
import pandas as pd
import pytest

from f1platform.strange import find_strange

NOW = pd.Timestamp("2024-09-10", tz="UTC")
NORMAL = {"season": 2024, "round": 16, "race_name": "Italian Grand Prix",
          "race_start_utc": pd.Timestamp("2024-09-01 13:00", tz="UTC"),
          "drivers": 20.0, "race_laps": 53.0, "usual_laps": 53.0, "pct_laps_found": 100.1,
          "pct_no_time": 0.1, "pct_no_tyre": 0.1, "stops_per_driver": 1.5,
          "middle_stop_seconds": 24.7}


def cards(**changes):
    """{rule: strange races}, only for the rules that found something."""
    report = find_strange(pd.DataFrame([{**NORMAL, **changes}]), NOW)
    return {rule: found for rule, found in report.items() if found}


def test_a_normal_race_gets_no_card():
    assert cards() == {}


@pytest.mark.parametrize(("changes", "rule", "words"), [
    ({"pct_laps_found": 50.0}, "laps found", "50% of the laps"),
    ({"pct_laps_found": 300.0}, "laps found", "300% of the laps"),
    ({"race_laps": 28.0}, "race length", "28 laps, usually 53"),
    ({"pct_no_time": 12.0}, "laps without a time", "12.0% have no time"),
    ({"pct_no_tyre": 9.0}, "laps without a tyre", "9.0% have no tyre"),
    ({"stops_per_driver": 0.1}, "pit stops per driver", "0.10 stops"),
    ({"middle_stop_seconds": 1008.0}, "middle pit stop", "1008 s"),
])
def test_each_strange_number_gets_one_card(changes, rule, words):
    [(found_rule, [sentence])] = cards(**changes).items()
    assert found_rule.startswith(rule)
    assert sentence.startswith("round 16 Italian Grand Prix: ")
    assert words in sentence


NO_DATA = dict.fromkeys(["drivers", "race_laps", "pct_laps_found", "pct_no_time", "pct_no_tyre",
                         "stops_per_driver", "middle_stop_seconds"], float("nan"))


@pytest.mark.parametrize(("start", "is_strange"), [
    ("2024-09-01 13:00", True),      # 9 days ago: the data should be here
    ("2024-09-08 13:00", False),     # 2 days ago: give it some time
    ("2024-09-15 13:00", False),     # not raced yet
])
def test_missing_data_is_only_strange_after_a_few_days(start, is_strange):
    found = cards(**NO_DATA, race_start_utc=pd.Timestamp(start, tz="UTC"))
    assert bool(found) is is_strange
