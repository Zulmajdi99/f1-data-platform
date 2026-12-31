"""Tests for the what-if championship, with made-up races."""
import pandas as pd
import pytest

from f1platform import what_if

TEAMS = {"a": "red", "b": "blue", "c": "red", "d": "blue"}


def make_race(order: str, round_=1, event="grand prix", season=2023, factor=1.0, fastest=None,
              out=""):
    """order "abc" = a wins, b is second. The drivers in out did not finish."""
    rows = [{"season": season, "round": round_, "event": event, "driver_id": driver,
             "constructor_id": TEAMS[driver], "place": place,
             "points": what_if.points_for(season, event, place, factor) + (driver == fastest)}
            for place, driver in enumerate(order, start=1)]
    rows += [{"season": season, "round": round_, "event": event, "driver_id": driver,
              "constructor_id": TEAMS[driver], "place": None, "points": 0.0} for driver in out]
    return pd.DataFrame(rows).astype({"place": "Int64"})


def won(points):
    return points.groupby("driver_id")["points"].sum().to_dict()


def test_the_points_for_a_place():
    assert what_if.points_for(2025, "grand prix", 1) == 25
    assert what_if.points_for(2021, "grand prix", 1, 0.5) == 12.5
    assert what_if.points_for(2021, "sprint", 1) == 3
    assert what_if.points_for(2022, "sprint", 8) == 1
    assert what_if.points_for(2022, "grand prix", 11) == 0
    assert what_if.points_for(2022, "grand prix", None) == 0


def test_take_out_moves_everybody_behind_up():
    points = make_race("abc", out="d")
    assert won(what_if.take_out(points, 1, "b")) == {"a": 25, "b": 0, "c": 18, "d": 0}
    assert won(points) == {"a": 25, "b": 18, "c": 15, "d": 0}         # the real points are safe


def test_taking_out_a_car_that_did_not_finish_changes_nothing():
    points = make_race("abc", out="d")
    assert won(what_if.take_out(points, 1, "d")) == won(points)


def test_swap_trades_the_places_but_not_the_fastest_lap():
    points = make_race("abc", fastest="a")
    assert won(what_if.swap(points, 1, "a", "b")) == {"a": 19, "b": 25, "c": 15}
    assert won(what_if.swap(points, 1, "b", "a")) == {"a": 19, "b": 25, "c": 15}


def test_a_driver_who_is_taken_out_also_loses_the_fastest_lap():
    assert won(what_if.take_out(make_race("ab", fastest="a"), 1, "a")) == {"a": 0, "b": 25}


def test_half_points_stay_half_points():
    points = make_race("abc", season=2021, factor=0.5)
    assert won(what_if.swap(points, 1, "a", "c")) == {"a": 7.5, "b": 9, "c": 12.5}


def test_a_sprint_and_a_race_in_the_same_weekend():
    points = pd.concat([make_race("ab", event="sprint"), make_race("ab")], ignore_index=True)
    assert won(what_if.swap(points, 1, "a", "b", event="sprint")) == {"a": 32, "b": 26}
    assert won(what_if.without_sprints(points)) == {"a": 25, "b": 18}
    assert won(what_if.cancel(points, 1)) == {"a": 0, "b": 0}


def test_a_wrong_name_or_round_gives_a_clear_message():
    points = make_race("ab")
    with pytest.raises(ValueError, match="c was not in the grand prix of round 1"):
        what_if.take_out(points, 1, "c")
    with pytest.raises(ValueError, match="c was not in"):
        what_if.swap(points, 1, "a", "c")
    with pytest.raises(ValueError, match="no sprint in round 1"):
        what_if.take_out(points, 1, "a", event="sprint")


def test_compare_shows_both_tables():
    points = pd.concat([make_race("ab"), make_race("ba", 2), make_race("ab", 3)],
                       ignore_index=True)
    both = what_if.compare(points, what_if.swap(points, 3, "a", "b")).set_index("driver_id")
    assert both.index.tolist() == ["b", "a"]
    assert both.loc["b", ["rank_real", "rank_what_if", "difference"]].tolist() == [2, 1, 7]
    teams = what_if.compare(points, points, "teams")
    assert teams["difference"].tolist() == [0, 0]


def test_cancel_every_weekend_one_at_a_time():
    points = pd.concat([make_race("acb"), make_race("ba", 2), make_race("ba", 3)],
                       ignore_index=True)                 # a 61, b 65
    each = what_if.cancel_each(points)
    assert each["champion"].tolist() == ["b", "a", "a"]
    assert each["other_champion"].tolist() == [False, True, True]
