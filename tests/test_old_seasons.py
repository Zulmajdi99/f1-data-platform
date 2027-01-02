"""Tests for the short and the long memory. Made-up seasons, so they say nothing about real F1."""
import pandas as pd
import pytest
from test_features import make_season

from f1platform import old_seasons


@pytest.fixture(scope="module")
def table():
    parts = [make_season(races=6, season=season, seed=season)[:2] for season in range(2018, 2025)]
    results, qualifying = (pd.concat(tables, ignore_index=True) for tables in
                           zip(*parts, strict=True))
    return old_seasons.make_clues(results, qualifying)


@pytest.fixture(scope="module")
def exams(table):
    return old_seasons.take_exams(table, [2022, 2023, 2024])


def test_the_weather_is_not_a_clue(table):
    assert not set(old_seasons.WEATHER) & set(table.columns)
    assert len(old_seasons.CLUES) == 7
    assert set(old_seasons.CLUES) <= set(table.columns)


def test_each_memory_learns_only_from_its_own_seasons(table, monkeypatch):
    seen = []

    def spy(past, exam):
        seen.append((int(past["season"].min()), int(past["season"].max()), set(exam["season"])))
        return pd.Series(0.5, index=exam.index)
    monkeypatch.setattr(old_seasons, "PODIUM_MODEL", spy)
    monkeypatch.setattr(old_seasons, "FINISH_MODEL", lambda past, exam: exam["grid"])
    old_seasons.take_exams(table, [2022, 2024])
    assert seen == [(2021, 2021, {2022}), (2018, 2021, {2022}),
                    (2021, 2023, {2024}), (2018, 2023, {2024})]


def test_old_results_change_only_the_long_memory(table, exams):
    fake = table.copy()
    old = fake["season"] < 2021
    fake.loc[old, "finish_position"] = 13 - fake.loc[old, "finish_position"]
    fake.loc[old, "podium"] = fake.loc[old, "finish_position"] <= 3
    again = old_seasons.take_exams(fake, [2022, 2023, 2024])
    for column in ["short_chance", "short_place"]:
        pd.testing.assert_series_equal(again[column], exams[column])
    assert not again["long_place"].equals(exams["long_place"])


def test_the_answers_of_the_exam_change_no_prediction(table, exams):
    fake = table.copy()
    last = fake["season"] == 2024
    fake.loc[last, "finish_position"] = 13 - fake.loc[last, "finish_position"]
    fake.loc[last, "podium"] = fake.loc[last, "finish_position"] <= 3
    columns = ["short_chance", "short_place", "long_chance", "long_place"]
    again = old_seasons.take_exams(fake, [2022, 2023, 2024])
    pd.testing.assert_frame_equal(again[columns], exams[columns])


def perfect(exams, name):
    """This memory knows everything, the other one guesses."""
    other = {"short": "long", "long": "short"}[name]
    return exams.assign(**{f"{name}_chance": exams["podium"].astype("float64"),
                           f"{name}_place": exams["finish_position"],
                           f"{other}_chance": 0.25, f"{other}_place": 6.5})


def test_a_perfect_long_memory_wins_and_a_perfect_short_one_does_not(exams, monkeypatch):
    monkeypatch.setattr(old_seasons, "NEED", 3)             # these made-up exams are 3 seasons
    good = old_seasons.verdict(perfect(exams, "long"))
    assert good["long_wins"].all() and (good["seasons_won"] == 3).all()
    bad = old_seasons.verdict(perfect(exams, "short"))
    assert not bad["long_wins"].any() and (bad["better_by"] < 0).all()


def test_winning_too_few_seasons_is_not_enough(exams):
    good = old_seasons.verdict(perfect(exams, "long"))      # 3 seasons won, but 4 are needed
    assert (good["low"] > 0).all() and not good["long_wins"].any()


def test_different_picks_shows_only_the_differences(exams):
    picks = old_seasons.different_picks(exams)
    assert (picks["short"] != picks["long"]).all()
    same = exams.assign(long_chance=exams["short_chance"])
    assert old_seasons.different_picks(same).empty
