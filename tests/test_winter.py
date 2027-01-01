"""Tests for the winter. In the made-up league we know how much of the strength survives."""
import numpy as np
import pandas as pd
import pytest
from test_dice import TRUE, make_league

from f1platform import winter


def make_winters(keep=0.8, seasons=range(2010, 2022), seed=5):
    """Every winter a car keeps a part of its strength. Drivers keep everything."""
    random, rows = np.random.default_rng(seed), []
    car, driver, team = random.normal(0, 0.8, 10), random.normal(0, 0.3, 20), np.arange(20) // 2
    for season in seasons:
        for number in range(1, 16):
            score = car[team] + driver + random.normal(0, 0.5, 20)
            place = (-score).argsort().argsort() + 1
            rows += [{"season": season, "round": number, "driver_id": f"d{one}", "finished": True,
                      "constructor_id": f"t{team[one]}", "position": place[one]}
                     for one in range(20)]
        car = keep * car + random.normal(0, 0.8 * np.sqrt(1 - keep**2), 10)
    return pd.DataFrame(rows)


def test_a_factory_keeps_its_name():
    teams = pd.DataFrame({"constructor_id": ["sauber", "alfa", "audi", "ferrari"]})
    assert winter.same_team(teams)["constructor_id"].tolist() == ["audi"] * 3 + ["ferrari"]
    assert not set(winter.SAME_TEAM.values()) & set(winter.SAME_TEAM)       # only newest names


def test_car_and_driver_come_apart():
    rows = [{"season": 2024, "round": number, "driver_id": one, "constructor_id": team,
             "position": place, "finished": True} for number in range(1, 21)
            for place, (one, team) in enumerate([("a", "red"), ("b", "red"), ("c", "blue"),
                                                 ("d", "blue")], start=1)]
    car, driver = winter.apart(pd.DataFrame(rows), TRUE)
    assert car["red"] > 0 > car["blue"]
    assert driver["a"] > driver["b"] and driver["c"] > driver["d"]


def test_what_we_know_before_round_1():
    last = make_league([2023])
    lineup = pd.DataFrame({"driver_id": ["d0", "rookie", "d2"],
                           "constructor_id": ["t0", "t0", "brand new"]})
    known = winter.before(last, lineup, TRUE)
    assert known["new_driver"].tolist() == [0, 1, 0]
    assert known["new_team"].tolist() == [0, 0, 1]
    assert known.loc[1, "driver"] == 0 and known.loc[2, "car"] == 0
    assert known.loc[0, "car"] == known.loc[1, "car"] != 0


def test_it_learns_how_much_survives():
    table = winter.winters(make_winters(), TRUE)
    learned = winter.learn_winter(table, TRUE)
    assert learned.keep["car"] == pytest.approx(0.8, abs=0.15)
    assert learned.car_surprise > 0.25 and learned.car_surprise > 2 * learned.driver_surprise


def test_nothing_new_means_no_surprise():
    table = winter.winters(make_winters(keep=1.0), TRUE)
    learned = winter.learn_winter(table, TRUE)
    assert learned.keep["car"] == pytest.approx(1, abs=0.1)
    assert learned.car_surprise < 0.15


def test_only_earlier_winters_of_the_same_kind():
    table = pd.DataFrame({"season": [2013, 2014, 2016, 2017, 2018]})
    table["big_rules"] = table["season"].isin(winter.BIG_RULES)
    assert winter.like_this_season(table, 2017)["season"].tolist() == [2014]
    assert winter.like_this_season(table, 2018)["season"].tolist() == [2013, 2016]
    assert winter.like_this_season(table, 2014)["season"].tolist() == [2013]    # no big one yet


def test_the_future_is_not_used():
    league = make_league([2020, 2021, 2022])
    changed = league.copy()
    late = changed["season"] == 2022
    changed.loc[late, "position"] = changed.loc[late, "position"].to_numpy()[::-1]
    one, two = (winter.like_this_season(winter.winters(results, TRUE), 2022)
                for results in (league, changed))
    pd.testing.assert_frame_equal(one, two)


def test_the_jumps_of_the_cars():
    table = pd.DataFrame({"season": 2014, "constructor_id": ["a", "a", "b"], "big_rules": True,
                          "car": [0.5, 0.5, 0.0], "driver": [0.1, -0.1, 0.0],
                          "real": [1.1, 0.9, -1.0], "new_team": [0.0, 0.0, 1.0]})
    jumps = winter.car_jumps(table)
    assert jumps["constructor_id"].tolist() == ["a"]                 # b is new: no car before
    assert jumps.loc[0, "jump"] == pytest.approx(0.5)
