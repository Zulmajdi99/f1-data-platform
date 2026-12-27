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


# ---------- Trees ----------


def test_the_tree_models_beat_a_lazy_guess(table):
    podium = scoring.scoreboard(table, {"trees": models.podium_trees(CLUES),
                                        "noise": models.podium_trees(["air_temp_c"])}, scoring.score_podium)
    finish = scoring.scoreboard(table, {"trees": models.finish_trees(CLUES),
                                        "middle": scoring.finish_in_the_middle}, scoring.score_finish)
    miss, places = (board.groupby("method")[mark].mean()
                    for board, mark in [(podium, "miss"), (finish, "places_off")])
    assert miss["trees"] < miss["noise"]
    assert places["trees"] < places["middle"]


def test_trees_learn_an_if_rule_that_weights_cannot():
    """Podium only if exactly one of the two clues is high. No fixed weight can describe that."""
    dice = np.random.default_rng(3)
    past = pd.DataFrame({"grid": dice.uniform(0, 1, 400), "driver_form": dice.uniform(0, 1, 400)})
    past["podium"] = (past["grid"] > 0.5) != (past["driver_form"] > 0.5)
    clues = ["grid", "driver_form"]
    correct = {name: ((method(past, past) > 0.5) == past["podium"]).mean() for name, method in [
        ("weights", models.podium_model(clues)), ("trees", models.podium_trees(clues))]}
    assert correct["weights"] < 0.65
    assert correct["trees"] > 0.9


def test_learning_by_heart_is_great_on_the_past_and_worse_in_the_exam(table):
    _, past, exam = next(scoring.practice_exams(table))
    by_heart = models.podium_trees(CLUES, models.BY_HEART)
    careful = models.podium_trees(CLUES)

    def miss(method, rows):
        return scoring.score_podium(rows, method(past, rows))["miss"]

    assert miss(by_heart, past) < miss(careful, past)
    assert miss(by_heart, exam) > miss(careful, exam)


def test_trees_accept_empty_clues_and_never_see_the_answers_of_the_exam(table):
    _, past, exam = next(scoring.practice_exams(table))
    exam = exam.assign(driver_form=np.nan)
    upside_down = exam.assign(podium=~exam["podium"], finish_position=13 - exam["finish_position"])
    for model in (models.podium_trees(CLUES), models.finish_trees(CLUES)):
        assert model(past, exam).notna().all()
        pd.testing.assert_series_equal(model(past, exam), model(past, upside_down))


def test_the_reasons_add_up_to_the_prediction(table):
    podium, finish = models.train_podium_trees(table, CLUES), models.train_finish_trees(table, CLUES)
    rows = table.head(12)
    total = models.reasons(podium, rows, CLUES).sum(axis=1)
    chance = podium.predict_proba(rows[CLUES])[:, 1]
    assert (1 / (1 + np.exp(-total))).to_numpy() == pytest.approx(chance, abs=1e-4)
    places = models.reasons(finish, rows, CLUES).sum(axis=1)
    assert places.to_numpy() == pytest.approx(finish.predict(rows[CLUES]), abs=1e-3)
