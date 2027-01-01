"""Tests for the old seasons and for the honest test of the simulator."""
import numpy as np
import pandas as pd
import pytest
from test_simulator import RULES, make_season

from f1platform import dice, history, honest_test, landing, simulator
from f1platform.silver import silver_path
from f1platform.title_fight import points_left


def make_seasons(seasons, **settings):
    parts = [make_season(season, seed=season, sprints=(), **settings) for season in seasons]
    return tuple(pd.concat(tables, ignore_index=True) for tables in zip(*parts, strict=True))


def make_qualifying(results):
    return results.drop(columns="finished")


# ---------- Old seasons ----------

def test_a_season_lands_in_the_folder_that_we_choose(tmp_path, monkeypatch):
    monkeypatch.setattr(landing, "JOLPICA_SEASON_ENDPOINTS", {"results": lambda *_: [{"a": 1}]})
    paths = landing.land_jolpica_season(None, 2010, tmp_path)
    assert paths[0].is_relative_to(tmp_path)


def test_only_missing_seasons_are_downloaded(tmp_path, monkeypatch):
    there = silver_path("jolpica", "circuits", {"season": 2010}, tmp_path / "silver")
    there.parent.mkdir(parents=True)
    there.touch()
    asked = []
    monkeypatch.setattr(history, "land_jolpica_season", lambda _, season, root: asked.append(season))
    monkeypatch.setattr(history, "build_jolpica_season", lambda *_: None)
    assert history.download([2010, 2011], client="no internet", root=tmp_path) == [2011]
    assert asked == [2011]


@pytest.mark.parametrize("season, left", [(2010, [50, 25, 0]), (2014, [75, 50, 0]),
                                          (2019, [52, 26, 0]), (2025, [50, 25, 0])])
def test_the_points_that_are_left_in_old_seasons(season, left):
    points, _ = make_season(season, rounds=3, sprints=())
    assert points_left(points).tolist() == left


def test_the_last_race_of_2014_gives_double_points():
    games = simulator.play(*make_season(2014, sprints=()), 4, RULES, throws=20)["drivers"]
    assert (games.end.sum(axis=1) - games.now.sum()).tolist() == [3 * 101] * 20


# ---------- The ideas ----------

def test_the_bag_of_jumps_has_the_right_size_and_no_direction():
    size = dice.Dice(0.7, 0.3, 0.1, 0.3, 0.4, 0.1)
    bag = dice.learn_jumps(make_seasons(range(2015, 2018))[1], size)
    assert bag.mean() == pytest.approx(0, abs=1e-9)
    assert np.sqrt((bag**2).mean()) == pytest.approx(0.4)


def test_a_qualifying_counts_as_a_race_but_not_too_early():
    _, results = make_season(rounds=2, sprints=())
    both = honest_test.with_qualifying(results, make_qualifying(results))
    assert sorted(both["round"].unique()) == [0.5, 1, 1.5, 2]
    assert len(both) == 2 * len(results)


@pytest.mark.parametrize("version", ["now", "jumps", "qualifying"])
def test_every_version_plays_without_looking_ahead(version):
    points, results = make_seasons(range(2015, 2018))
    other = results.copy()
    late = (other["season"] == 2017) & (other["round"] > 3)
    other.loc[late, "position"] = other.loc[late, "position"].to_numpy()[::-1]
    stories = [honest_test.title_chances(points, one, 2017, 2015, version, make_qualifying(one), 30)
               for one in (results, other)]
    three = [story[story["round"] == 3].drop(columns="season") for story in stories]
    pd.testing.assert_frame_equal(*three)


# ---------- The misses ----------

def test_the_miss_of_one_round():
    story = pd.DataFrame({"round": [3, 3, 4, 4], "driver_id": list("abab"),
                          "title": [0.7, 0.3, 1.0, 0.0]})
    assert honest_test.miss_of(story, "a").tolist() == pytest.approx([0.18, 0])
    assert honest_test.miss_of(story, "b").tolist() == pytest.approx([0.98, 2])


def test_the_simple_rules():
    table = pd.DataFrame({"season": [2020] * 4 + [2021] * 3, "round": [3, 4, 5, 6, 3, 4, 5],
                          "leader": list("aabb") + list("aba"), "second": list("bbaa") + list("bac"),
                          "champion": ["b"] * 4 + ["b"] * 3,
                          "safe": [0.0, 0.1, 0.5, 0.9, 0.2, 0.2, 0.2]})
    misses = honest_test.simple_misses(table, 2021)
    chance = honest_test.gap_rule(table, 2021)[0]
    assert misses["leader"].tolist() == [2, 0, 2]
    assert misses["gap"].tolist() == pytest.approx(
        [2 * chance**2, 2 * (1 - chance)**2, chance**2 + (1 - chance)**2 + 1])


def test_a_season_counts_once():
    misses = pd.DataFrame({"season": [1, 1, 1, 2], "new": [0.1, 0.1, 0.1, 0.5],
                           "old": [0.2, 0.2, 0.2, 0.4]})
    result = honest_test.compare(misses, "new", "old")
    assert result["better_by"] == pytest.approx(0)
    assert result["seasons_won"] == 1 and result["low"] < 0 < result["high"]


def test_from_the_seasons_to_the_table():
    points, results = make_seasons(range(2014, 2019))
    story = honest_test.play_seasons(points, results, [2017, 2018], 2014, throws=30)
    misses = honest_test.all_misses(points, {"now": story})
    assert misses[["season", "round"]].drop_duplicates().shape[0] == len(misses) == 6
    assert misses["now"].between(0, 2).all()
    assert 0 <= honest_test.inside_range(story) <= 1
    assert honest_test.said_and_happened(story)["how_many"].sum() == len(story)
