"""Tests for the final exam. They use made-up seasons, so they say nothing about the real 2026."""
import numpy as np
import pandas as pd
import pytest

from f1platform import final_exam
from f1platform.features import FEATURES


def make_table(seasons=range(2023, 2027), races=8):
    dice = np.random.default_rng(5)
    rows = []
    for season in seasons:
        for round_ in range(1, races + 1):
            finish = np.argsort(np.argsort(np.arange(12) + dice.normal(0, 2, 12))) + 1
            for number in range(12):
                clues = {clue: float(dice.uniform(1, 12)) for clue in FEATURES}
                clues |= {"grid": number + 1.0, "quali_position": number + 1.0}
                rows.append({"season": season, "round": round_, "race_name": f"Race {round_}",
                             "driver_id": f"d{number:02}", **clues,
                             "finish_position": finish[number], "podium": finish[number] <= 3})
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def table():
    return make_table()


@pytest.fixture(scope="module")
def exam(table):
    return final_exam.open_final_exam(table)


def test_only_2026_is_in_the_exam(exam):
    assert set(exam["season"]) == {2026}
    assert exam.groupby("round")[["grid_picks", "model_picks"]].sum().eq(3).all(axis=None)


def test_the_models_never_see_the_answers_of_2026(table, exam):
    fake = table.copy()
    last = fake["season"] == 2026
    fake.loc[last, "finish_position"] = 13 - fake.loc[last, "finish_position"]
    fake.loc[last, "podium"] = ~fake.loc[last, "podium"]
    predictions = ["grid_chance", "model_chance", "grid_place", "model_place"]
    pd.testing.assert_frame_equal(final_exam.open_final_exam(fake)[predictions], exam[predictions])


def test_the_races_add_up_to_the_final_scores(exam):
    scores, races = final_exam.final_scores(exam), final_exam.race_by_race(exam)
    assert races["model_right"].sum() == scores.loc["models", "right"]
    assert races["grid_right"].sum() == scores.loc["simple guess", "right"]
    assert races["model_places_off"].mean() == pytest.approx(scores.loc["models", "places_off"])


def test_luck_check():
    clear = final_exam.luck_check(pd.Series([1.0, 2.0, 1.0, 2.0, 1.0, 2.0]))
    assert 0 < clear["low"] <= clear["average"] == 1.5 <= clear["high"]
    unclear = final_exam.luck_check(pd.Series([1.0, -1.0, 1.0, -1.0, 0.0]))
    assert unclear["low"] < 0 < unclear["high"]
