"""Tests for the surprise drives, with made-up races."""
import numpy as np
import pandas as pd
import pytest

from f1platform import surprises
from f1platform.features import FEATURES


def make_table(seasons=range(2022, 2027), races=6):
    dice = np.random.default_rng(3)
    rows = []
    for season in seasons:
        for round_ in range(1, races + 1):
            finish = np.argsort(np.argsort(np.arange(10) + dice.normal(0, 1, 10))) + 1
            for number in range(10):
                clues = {clue: float(dice.uniform(1, 10)) for clue in FEATURES}
                rows.append({"season": season, "round": round_, "race_name": f"Race {round_}",
                             "driver_id": f"d{number}", **clues, "grid": number + 1.0,
                             "finish_position": finish[number], "finished": True})
    return pd.DataFrame(rows)


def test_finished_needs_both_columns_to_agree(monkeypatch):
    results = pd.DataFrame({
        "season": 2024, "round": 1, "driver_id": list("abcdef"),
        "position_text": ["1", "2", "3", "17", "R", "R"],
        "status": ["Finished", "Lapped", "+1 Lap", "Retired", "Retired", "Lapped"],
        "laps": [58, 57, 57, 50, 9, 9]})
    monkeypatch.setattr(surprises, "read_silver", lambda *_: results)
    table = surprises.add_finished(results[["season", "round", "driver_id"]])
    assert table["finished"].tolist() == [True, True, True, False, False, False]


def test_drivers_who_stopped_are_left_out():
    table = make_table()
    table.loc[(table["season"] == 2025) & (table["driver_id"] == "d3"), "finished"] = False
    drives = surprises.find_surprises(table)
    assert "d3" not in set(drives.loc[drives["season"] == 2025, "driver_id"])
    assert set(drives["season"]) == set(surprises.SEASONS)


def test_every_race_has_an_average_surprise_of_zero():
    drives = surprises.find_surprises(make_table())
    assert drives.groupby(["season", "round"])["surprise"].mean().abs().max() < 1e-9
    difference = drives["expected_place"] - drives["finish_position"]
    assert difference.to_numpy() == pytest.approx(drives["surprise"].to_numpy())


def test_a_great_drive_is_found():
    table = make_table()
    race = (table["season"] == 2026) & (table["round"] == 6)
    table.loc[race, "finish_position"] = [2, 3, 4, 5, 6, 7, 8, 9, 10, 1]    # the last one wins
    drives = surprises.find_surprises(table)
    best = surprises.biggest(drives, how_many=1).iloc[0]
    assert (best["season"], best["driver_id"], best["finish_position"]) == (2026, "d9", 1)
    assert surprises.biggest(drives, how_many=1, worst=True)["surprise"].iloc[0] < 0


def test_by_driver_leaves_out_drivers_with_few_races():
    drives = pd.DataFrame({"driver_id": ["fast"] * 40 + ["new"] * 3,
                           "surprise": [1.0, 2.0] * 20 + [9.0] * 3})
    table = surprises.by_driver(drives)
    assert table["driver_id"].tolist() == ["fast"]
    assert not table["luck"].iloc[0]
