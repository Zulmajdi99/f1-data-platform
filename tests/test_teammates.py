"""Tests for the teammate duels, with made-up races."""
import numpy as np
import pandas as pd
import pytest

from f1platform import teammates
from f1platform.silver import write_silver

KEYS = {"season": 2024, "round": 1, "constructor_id": "red"}


def make_qualifying(times: dict[str, list], **keys):
    rows = [{**KEYS, **keys, "driver_id": driver, **dict(zip(teammates.PARTS, parts, strict=True))}
            for driver, parts in times.items()]
    return pd.DataFrame(rows).astype(dict.fromkeys(teammates.PARTS, "float64"))


def make_results(places: dict[str, int], out=(), **keys):
    return pd.DataFrame([{**KEYS, **keys, "driver_id": driver, "position": place, "points": 1.0,
                          "finished": driver not in out} for driver, place in places.items()])


def make_laps(seconds: dict[str, list], label="clean"):
    return pd.DataFrame([{**KEYS, "driver_id": driver, "lap_number": number, "lap_seconds": time,
                          "label": label}
                         for driver, times in seconds.items()
                         for number, time in enumerate(times, start=1)])


def view(duels, driver):
    return duels[duels["driver_id"] == driver].iloc[0]


def test_the_gap_is_a_percentage_and_above_0_is_faster():
    duels = teammates.quali_duels(make_qualifying({"a": [80.0, None, None],
                                                   "b": [80.24, None, None]}))
    assert len(duels) == 2                                  # one duel, seen from both sides
    assert view(duels, "a")["quali_gap_pct"] == pytest.approx(0.3)
    assert view(duels, "b")["quali_gap_pct"] == pytest.approx(-0.3)


def test_the_last_part_they_share_counts():
    duels = teammates.quali_duels(make_qualifying({"a": [81.0, 80.0, 78.0],     # a went on to Q3
                                                   "b": [80.0, 80.4, None]}))
    assert view(duels, "a")["quali_part"] == "Q2"
    assert view(duels, "a")["quali_gap_pct"] == pytest.approx(0.5)


def test_no_shared_part_means_no_gap():
    duels = teammates.quali_duels(make_qualifying({"a": [80.0, 79.0, None],
                                                   "b": [None, None, None]}))
    assert duels["quali_gap_pct"].isna().all() and duels["quali_part"].isna().all()


def test_only_teammates_are_compared():
    both = pd.concat([make_qualifying({"a": [80, None, None], "b": [81, None, None]}),
                      make_qualifying({"c": [82, None, None]}, constructor_id="blue")])
    assert set(teammates.quali_duels(both)["driver_id"]) == {"a", "b"}      # c has no teammate


def test_a_car_that_stopped_gives_no_race_duel():
    fair = teammates.race_duels(make_results({"a": 3, "b": 7}))
    assert view(fair, "a")["finished_ahead"] == 1 and view(fair, "b")["finished_ahead"] == 0
    broken = teammates.race_duels(make_results({"a": 3, "b": 18}, out=["b"]))
    assert broken["finished_ahead"].isna().all()


def test_race_pace_uses_clean_laps_of_the_same_lap_number():
    laps = make_laps({"a": [100.0] * 12, "b": [101.0] * 11})        # 11 laps together
    laps.loc[(laps["driver_id"] == "a") & (laps["lap_number"] == 1), "lap_seconds"] = 50.0
    duels = teammates.pace_duels(laps)
    assert view(duels, "a")["pace_gap_pct"] == pytest.approx(1.0)   # one strange lap: no effect
    assert view(duels, "a")["laps_together"] == 11
    assert teammates.pace_duels(laps[laps["lap_number"] < 10]).empty        # only 9 laps
    assert teammates.pace_duels(laps.assign(label="rain race")).empty


def test_both_sides_of_the_table_mirror_each_other():
    duels = teammates.find_duels(make_results({"a": 1, "b": 2}),
                                 make_qualifying({"a": [80, 79, 78], "b": [80.5, 79.5, 78.5]}),
                                 make_laps({"a": [100.0] * 12, "b": [101.0] * 12}))
    assert len(duels) == 2
    assert duels[["quali_gap_pct", "pace_gap_pct"]].sum().abs().max() < 1e-9
    assert duels["finished_ahead"].sum() == 1


def test_the_range_shows_what_can_be_luck():
    always = teammates.middle_with_range(pd.Series([0.3, 0.4, 0.5] * 7))
    assert always["low"] > 0 and always["middle"] == pytest.approx(0.4)
    mixed = teammates.middle_with_range(pd.Series([-0.5, 0.1, 0.5] * 7))
    assert mixed["low"] <= 0 <= mixed["high"]
    assert np.isnan(teammates.middle_with_range(pd.Series([np.nan]))["middle"])


def test_add_up_counts_the_duels_won():
    duels = pd.DataFrame({"driver_id": ["a"] * 12 + ["new"] * 3,
                          "quali_gap_pct": [0.2] * 9 + [-0.1] * 2 + [np.nan] + [1.0] * 3,
                          "finished_ahead": [1.0] * 5 + [0.0] * 3 + [np.nan] * 7,
                          "pace_gap_pct": 0.1})
    table = teammates.add_up(duels, ["driver_id"], fewest=10)
    assert table["driver_id"].tolist() == ["a"]                     # "new" has only 3 duels
    row = table.iloc[0]
    assert (row["qualifyings"], row["faster"], row["races"], row["ahead"]) == (11, 9, 8, 5)
    with pytest.raises(ValueError):
        teammates.add_up(duels, ["driver_id"], fewest=50)


def test_finished_needs_both_columns_to_agree(tmp_path):
    results = pd.DataFrame({"season": 2024, "round": 1, "driver_id": list("abcd"),
                            "position_text": ["1", "2", "17", "R"],
                            "status": ["Finished", "+1 Lap", "Retired", "Lapped"],
                            "laps": [58, 57, 50, 9]})
    write_silver(results, "jolpica", "results", {"season": 2024}, tmp_path)
    loaded = teammates.load_results([2024], silver_root=tmp_path)
    assert loaded["finished"].tolist() == [True, True, False, False]


def test_finished_with_fewer_laps_than_the_winner_is_impossible():
    results = pd.DataFrame({"season": 2024, "round": 3, "driver_id": list("abcde"),
                            "position_text": ["1", "2", "3", "4", "R"], "laps": [58, 57, 56, 50, 9],
                            "status": ["Finished", "Lapped", "Finished", "Retired", "Retired"]})
    assert teammates.reached_finish(results).tolist() == [True, True, False, False, False]
