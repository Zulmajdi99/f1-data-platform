"""Tests for the forecast before the season, with made-up seasons."""
import numpy as np
import pandas as pd
import pytest
from test_honest_test import make_seasons

from f1platform import season_forecast, winter

POINTS, RESULTS = make_seasons(range(2018, 2023))
LINEUP = winter.first_lineup(RESULTS[RESULTS["season"] == 2022])
CALENDAR = POINTS.loc[POINTS["season"] == 2022, ["season", "round", "event"]].drop_duplicates()


def play(points=POINTS, results=RESULTS):
    return season_forecast.play_season(points, results, LINEUP, CALENDAR, 2022, throws=300)


def test_every_game_has_one_champion():
    games = play()
    for who in ("drivers", "teams"):
        assert ((games[who].rank == 1).sum(axis=1) == 1).all()
        assert (games[who].now == 0).all()                      # nobody has points yet
    assert games["drivers"].end.sum(axis=1) == pytest.approx(games["teams"].end.sum(axis=1))


def test_the_season_itself_is_never_used():
    points, results = POINTS.copy(), RESULTS.copy()
    points.loc[points["season"] == 2022, "points"] = 99
    late = results["season"] == 2022
    results.loc[late, "position"] = results.loc[late, "position"].to_numpy()[::-1]
    one, two = play()["drivers"], play(points, results)["drivers"]
    np.testing.assert_array_equal(one.end, two.end)


def test_teammates_share_the_surprise_of_the_car():
    known = pd.DataFrame({"constructor_id": ["a", "a", "b"], "car": [1.0, 1.0, 0.0],
                          "driver": 0.0, "new_driver": 0.0, "new_team": 0.0})
    learned = winter.Winter(pd.Series([0.9, 1, 0, 0], winter.PARTS), 0.4, 0.0)
    strengths = season_forecast.draw_season(known, learned, 5_000, np.random.default_rng(0))
    assert (strengths[:, 0] == strengths[:, 1]).all()
    assert strengths.mean(axis=0) == pytest.approx([0.9, 0.9, 0], abs=0.03)
    assert strengths.std(axis=0) == pytest.approx([0.4] * 3, abs=0.03)


def test_the_rule_champion_wins_again():
    won = pd.Series({2010: "a", 2011: "a", 2012: "b", 2013: "c"})       # again: 1 of 2 winters
    names = pd.Series(["a", "b", "c"])
    assert season_forecast.again_rule(names, won, 2013) == pytest.approx([0.25, 0.5, 0.25])
    gone = season_forecast.again_rule(pd.Series(["a", "c"]), won, 2013)        # b stopped
    assert gone == pytest.approx([0.5, 0.5])


def make_story():
    return pd.DataFrame({"season": [2020, 2020, 2021, 2021], "driver_id": list("abab"),
                         "title": [0.8, 0.2, 0.6, 0.4], "equal": 0.5, "again": [1, 0, 1, 0],
                         "champion": [True, False, False, True]})


def test_the_miss_by_hand():
    misses = season_forecast.misses(make_story())
    assert misses["title"].tolist() == pytest.approx([0.08, 0.72])
    assert misses["equal"].tolist() == pytest.approx([0.5, 0.5])
    assert misses["again"].tolist() == [0, 2]


def test_a_champion_who_came_later_costs_everybody_the_same():
    story = make_story().query("season == 2020").assign(champion=False)
    assert season_forecast.misses(story)["title"].tolist() == pytest.approx([0.68 + 1])


def test_the_favourites():
    table = season_forecast.favourites(make_story())
    assert table["favourite"].tolist() == ["a", "a"] and table["champion"].tolist() == ["a", "b"]
    assert table["our_place"].tolist() == [1, 2]
    assert table["chance_champion"].tolist() == [0.8, 0.4]


def test_old_seasons_from_start_to_end():
    stories = season_forecast.try_seasons(POINTS, RESULTS, [2021, 2022], throws=200)
    for story in stories.values():
        sums = story.groupby("season")[["title", "equal", "again", "champion"]].sum()
        assert sums.to_numpy() == pytest.approx(1)
        assert story["real_end"].gt(0).any()


def test_the_grid_and_the_calendar_of_2027():
    lineup, calendar = season_forecast.next_lineup(), season_forecast.next_calendar()
    assert len(lineup) == 22 and lineup["driver_id"].is_unique
    assert (lineup.groupby("constructor_id").size() == 2).all()
    assert calendar["event"].value_counts().to_dict() == {"grand prix": 24, "sprint": 10}
    assert not calendar.duplicated().any()


def test_both_titles_in_the_same_game():
    games = play()
    both = season_forecast.both_titles(games)
    assert both.to_numpy().sum() == pytest.approx(1)
    table = games["drivers"].table().set_index("driver_id")["title"]
    assert both.sum(axis=1).to_dict() == pytest.approx(table[table > 0].to_dict())


def test_2027_from_start_to_end():
    parts = make_seasons(range(2023, 2027))
    points, results = (table.replace({"t0": "mercedes", "d0": "antonelli"}) for table in parts)
    games = season_forecast.play_next(points, results, throws=200)
    assert games["drivers"].end.shape == (200, 22) and games["teams"].end.shape == (200, 11)
    table = season_forecast.next_table(games["drivers"], points)
    assert table["title"].sum() == pytest.approx(1) == table["again"].sum()
