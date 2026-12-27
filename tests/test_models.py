"""Tests for the models, on made-up seasons where we know what the model should find."""
import numpy as np
import pandas as pd
import pytest

from f1platform import models, scoring

CLUES = ["grid", "driver_form", "air_temp_c"]


def make_table(seasons=range(2021, 2026), races=10):
    """The grid decides (almost) everything here. Form and temperature are pure noise."""
    dice = np.random.default_rng(7)
    rows = []
    for season in seasons:
        for round_ in range(1, races + 1):
            grid = np.arange(1, 13)
            finish = np.argsort(np.argsort(grid + dice.normal(0, 1.5, 12))) + 1
            for number in range(12):
                rows.append({"season": season, "round": round_, "driver_id": f"d{number:02}",
                             "grid": float(grid[number]), "driver_form": dice.uniform(1, 12),
                             "air_temp_c": dice.uniform(10, 30),
                             "finish_position": finish[number], "podium": finish[number] <= 3})
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def table():
    return make_table()


def test_chances_are_between_0_and_1_and_fit_the_exam(table):
    _, past, exam = next(scoring.practice_exams(table))
    chance = models.podium_model(CLUES)(past, exam)
    assert chance.index.equals(exam.index)
    assert chance.between(0, 1).all()


def test_the_model_finds_the_clue_that_matters(table):
    learned = models.weights(models.train_podium(table, CLUES), CLUES)
    assert learned.index[0] == "grid"
    assert learned["grid"] < 0                      # a higher starting place = a smaller chance
    assert abs(learned["grid"]) > 5 * learned.drop("grid").abs().max()


def test_the_models_beat_a_lazy_guess(table):
    podium = scoring.scoreboard(table, {"model": models.podium_model(CLUES),
                                        "noise": models.podium_model(["air_temp_c"])}, scoring.score_podium)
    finish = scoring.scoreboard(table, {"model": models.finish_model(CLUES),
                                        "middle": scoring.finish_in_the_middle}, scoring.score_finish)
    miss, places = (board.groupby("method")[mark].mean()
                    for board, mark in [(podium, "miss"), (finish, "places_off")])
    assert miss["model"] < miss["noise"]
    assert places["model"] < places["middle"]


def test_empty_clues_do_not_break_the_model(table):
    _, past, exam = next(scoring.practice_exams(table))
    past, exam = past.copy(), exam.copy()
    past.loc[past.index[::5], "driver_form"] = np.nan
    exam["driver_form"] = np.nan
    assert models.podium_model(CLUES)(past, exam).notna().all()


def test_the_answers_of_the_exam_are_never_used(table):
    _, past, exam = next(scoring.practice_exams(table))
    upside_down = exam.assign(podium=~exam["podium"], finish_position=13 - exam["finish_position"])
    for model in (models.podium_model(CLUES), models.finish_model(CLUES)):
        pd.testing.assert_series_equal(model(past, exam), model(past, upside_down))
