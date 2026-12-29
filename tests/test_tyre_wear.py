"""Tests for tyre wear, with made-up races where we know the real wear."""
import numpy as np
import pandas as pd
import pytest

from f1platform import tyre_wear


def make_laps(wear, season=2024, round_=1, circuit="monza", drivers=8, race_laps=40):
    """Tyres lose `wear` seconds per 10 laps, the fuel makes the car 0.04 seconds per lap faster,
    and every driver has a different speed. New softs are 0.5 seconds faster."""
    rows = []
    for number in range(drivers):
        stop, age = 6 + 3 * number, 0
        for lap in range(1, race_laps + 1):
            tyre = "SOFT" if lap > stop and number % 2 else "MEDIUM"
            rows.append({"season": season, "round": round_, "race_name": circuit.title(),
                         "circuit_id": circuit, "driver_id": f"d{number}", "lap_number": lap,
                         "compound": tyre, "tyre_age_laps": float(age), "label": "clean",
                         "lap_seconds": (90 + 0.3 * number - 0.04 * lap + wear / 10 * age
                                         - 0.5 * (tyre == "SOFT"))})
            age = 0 if lap == stop else age + 1
    return pd.DataFrame(rows)


def test_the_real_wear_is_found():
    laps = pd.concat([make_laps(0.6), make_laps(0.1, round_=2, circuit="spa")], ignore_index=True)
    races = tyre_wear.measure_wear(laps)
    assert races["wear"].to_numpy() == pytest.approx([0.6, 0.1], abs=0.01)
    assert races["clean_laps"].tolist() == [320, 320]


def test_laps_that_are_not_clean_are_ignored():
    laps = make_laps(0.6)
    laps.loc[laps["lap_number"] == 10, ["lap_seconds", "label"]] = [130.0, "safety car"]
    assert tyre_wear.measure_wear(laps, fewest=1)["wear"].iloc[0] == pytest.approx(0.6, abs=0.01)


def test_a_race_with_few_clean_laps_is_left_out():
    assert tyre_wear.measure_wear(make_laps(0.6), fewest=1000).empty


RACES = pd.DataFrame({
    "season": [2022, 2023, 2022], "round": [1, 1, 2],
    "circuit_id": ["spa", "spa", "monza"], "wear": [1.0, 1.0, 0.1]})
NEXT = pd.DataFrame({"season": 2024, "round": [1, 2, 3], "circuit_id": ["spa", "monza", "new"],
                     "wear": [1.0, 0.1, 0.7]}, index=[10, 11, 12])


def test_the_three_methods():
    assert tyre_wear.same_everywhere(RACES, NEXT).tolist() == pytest.approx([0.7, 0.7, 0.7])
    assert tyre_wear.this_circuit_only(RACES, NEXT).tolist() == pytest.approx([1.0, 0.1, 0.7])
    # spa: (1.0 + 1.0 + 2 x 0.7) / 4, monza: (0.1 + 2 x 0.7) / 3
    assert tyre_wear.blend(RACES, NEXT).tolist() == pytest.approx([0.85, 0.5, 0.7])


def test_score_wear():
    guess = pd.Series([1.0, 0.3, 0.8], index=NEXT.index)
    assert tyre_wear.score_wear(NEXT, guess) == {"races": 3, "seconds_off": pytest.approx(0.1)}


def test_by_circuit_puts_the_most_wear_first():
    table = tyre_wear.by_circuit(pd.concat([RACES, RACES.assign(season=2021)]))
    assert table.index.tolist() == ["spa", "monza"]
    assert np.isclose(table.loc["spa", "average"], 1.0)
