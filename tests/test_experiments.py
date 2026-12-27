"""Tests for the recipe book. They write in a temporary folder, never in your real book."""
import pandas as pd
import pytest

from f1platform import experiments, scoring


@pytest.fixture(scope="module")
def book(tmp_path_factory):
    """One small book for all tests, because making the MLflow database takes a few seconds."""
    return tmp_path_factory.mktemp("mlflow")


@pytest.fixture(scope="module")
def table():
    """One race per season. Everybody finishes where they start, except in 2025: 3 and 4 swap."""
    rows = []
    for season in range(2021, 2026):
        finish = [1, 2, 4, 3, 5] if season == 2025 else [1, 2, 3, 4, 5]
        rows += [{"season": season, "round": 1, "driver_id": driver, "grid": float(start),
                  "finish_position": place, "podium": place <= 3}
                 for start, (driver, place) in enumerate(zip("abcde", finish, strict=True), start=1)]
    return pd.DataFrame(rows)


def test_the_scores_and_settings_are_saved(book, table):
    total = experiments.write_down("grid", scoring.chance_by("grid"), table,
                                   settings={"clues": ["grid"], "depth": 2}, folder=book)
    assert (total["right"], total["picks"]) == (8, 9)
    saved = experiments.read_book(folder=book).set_index("recipe").loc["grid"]
    assert saved["right"] == 8
    assert saved["miss"] == pytest.approx(total["miss"])
    assert (saved["clues"], saved["depth"]) == ("grid", "2")       # MLflow keeps settings as text


def test_the_best_recipe_comes_first_and_a_retry_is_shown_once(book, table):
    def reversed_grid(past, exam):
        return exam["grid"] / 5

    for name, method in [("grid", scoring.chance_by("grid")), ("silly", reversed_grid),
                         ("silly", reversed_grid)]:
        experiments.write_down(name, method, table, folder=book)
    assert experiments.read_book(folder=book)["recipe"].tolist() == ["grid", "silly"]


def test_the_finishing_place_has_its_own_chapter(book, table):
    total = experiments.write_down("start", scoring.finish_as_you_start, table,
                                   experiments.FINISH, folder=book)
    assert total["places_off"] == pytest.approx(0.4 / 3)
    assert experiments.read_book(experiments.FINISH, book)["recipe"].tolist() == ["start"]


def test_an_empty_chapter(book):
    assert experiments.read_book("nothing here", book).empty
