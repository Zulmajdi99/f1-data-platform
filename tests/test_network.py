"""Tests for the neural network, on small made-up data. They only use the normal processor."""
import numpy as np
import pandas as pd
import pytest
import torch

from f1platform import network, scoring

CLUES = ["grid", "driver_form"]


def make_races(season, races=15, seed=1):
    """The grid decides almost everything, driver_form is noise."""
    dice = np.random.default_rng(seed)
    rows = []
    for round_ in range(1, races + 1):
        grid = np.arange(1, 13)
        finish = np.argsort(np.argsort(grid + dice.normal(0, 1.5, 12))) + 1
        rows += [{"season": season, "round": round_, "driver_id": f"d{number:02}",
                  "grid": float(grid[number]), "driver_form": dice.uniform(1, 12),
                  "podium": finish[number] <= 3} for number in range(12)]
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def past():
    return make_races(2023)


@pytest.fixture(scope="module")
def exam():
    return make_races(2024, seed=2)


def test_the_network_learns_that_the_front_is_better(past, exam):
    chance = network.podium_network(CLUES, team=2)(past, exam)
    assert chance.index.equals(exam.index)
    assert chance.between(0, 1).all()
    assert chance[exam["grid"] <= 2].min() > chance[exam["grid"] >= 10].max()
    same_for_all = pd.Series(past["podium"].mean(), index=exam.index)
    assert scoring.score_podium(exam, chance)["miss"] < scoring.score_podium(exam, same_for_all)["miss"]


def test_the_same_start_gives_the_same_network(past, exam):
    method = network.podium_network(CLUES, team=1, epochs=20)
    pd.testing.assert_series_equal(method(past, exam), method(past, exam))


def test_empty_clues_and_the_answers_of_the_exam(past, exam):
    past, exam = past.copy(), exam.assign(driver_form=np.nan)
    past.loc[past.index[::4], "driver_form"] = np.nan
    method = network.podium_network(CLUES, team=1, epochs=20)
    chance = method(past, exam)
    assert chance.notna().all()
    pd.testing.assert_series_equal(chance, method(past, exam.assign(podium=~exam["podium"])))


def test_learning_makes_the_mistake_smaller(past):
    x = network.to_tensor(network.prepare(past, CLUES).transform(past[CLUES]), "cpu")
    y = network.to_tensor(past["podium"].to_numpy(dtype="float32"), "cpu")

    def mistake(epochs):
        trained = network.train_network(x, y, epochs=epochs)
        return ((torch.tensor(network.chances(trained, x)) - y) ** 2).mean().item()

    assert mistake(100) < mistake(1)


def test_watch_learning_keeps_a_diary(past, exam):
    diary = network.watch_learning(past, exam, CLUES, epochs=30, neurons=8, every=10)
    assert diary.index.tolist() == [10, 20, 30]
    assert diary.columns.tolist() == ["on the past", "in the exam"]


def test_without_a_graphics_card_the_processor_is_used(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert network.best_device() == "cpu"
