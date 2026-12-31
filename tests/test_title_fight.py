"""Tests for the championship table, with a made-up season."""
import pandas as pd
import pytest

from f1platform import title_fight
from f1platform.silver import write_silver

TEAMS = {"a": "red", "b": "blue", "c": "red"}


def make_points(rounds: list[dict], season=2023, event="grand prix"):
    """rounds = one dict per round: driver -> (place, points). Place None = did not finish."""
    return pd.DataFrame([{"season": season, "round": number, "event": event, "driver_id": driver,
                          "constructor_id": TEAMS[driver], "place": place, "points": float(points)}
                         for number, cars in enumerate(rounds, start=1)
                         for driver, (place, points) in cars.items()])


def order(table, round_, name="driver_id"):
    return table[table["round"] == round_].sort_values("rank")[name].tolist()


def test_the_points_add_up_after_every_round():
    table = title_fight.season_table(make_points([{"a": (1, 25), "b": (2, 18)},
                                                  {"a": (None, 0), "b": (1, 25)}]))
    a, b = (table[table["driver_id"] == driver].set_index("round") for driver in "ab")
    assert a["total"].tolist() == [25, 25]
    assert b["total"].tolist() == [18, 43]
    assert b["behind"].tolist() == [7, 0]
    assert order(table, 2) == ["b", "a"]


def test_only_the_last_round():
    points = make_points([{"a": (1, 25), "b": (2, 18)}, {"a": (3, 15), "b": (1, 25)}])
    whole = title_fight.season_table(points)
    last = title_fight.season_table(points, only_last=True)
    pd.testing.assert_frame_equal(last, whole[whole["round"] == 2].reset_index(drop=True))


def test_a_sprint_counts_for_the_points_but_not_for_the_wins():
    points = pd.concat([make_points([{"a": (1, 8), "b": (2, 7)}], event="sprint"),
                        make_points([{"a": (2, 18), "b": (1, 25)}])])
    table = title_fight.season_table(points).set_index("driver_id")
    assert table.loc["a", "weekend"] == 26
    assert table["wins"].to_dict() == {"a": 0, "b": 1}


def test_same_points_then_wins_and_then_second_places_decide():
    wins = make_points([{"a": (3, 25), "b": (1, 25)}])
    assert order(title_fight.season_table(wins), 1) == ["b", "a"]
    second = make_points([{"a": (3, 10), "b": (2, 10)}])
    assert order(title_fight.season_table(second), 1) == ["b", "a"]


def test_a_team_gets_the_points_of_both_cars():
    table = title_fight.season_table(make_points([{"a": (2, 18), "b": (1, 25), "c": (3, 15)}]),
                                     "teams")
    assert order(table, 1, "constructor_id") == ["red", "blue"]
    assert table["total"].tolist() == [33, 25]


def test_somebody_who_joins_late_or_misses_a_race():
    table = title_fight.season_table(make_points([{"a": (1, 25)}, {"b": (1, 25)}]))
    assert order(table, 1) == ["a"]                         # b was not there yet
    assert sorted(order(table, 2)) == ["a", "b"]            # a missed it, but keeps the points


@pytest.mark.parametrize("season, who, expected", [
    (2021, "drivers", 29), (2023, "drivers", 34), (2025, "drivers", 33),
    (2021, "teams", 49), (2023, "teams", 59), (2025, "teams", 58)])
def test_the_most_points_that_are_left(season, who, expected):
    points = pd.concat([make_points([{"a": (1, 25)}, {"a": (1, 25)}], season),
                        make_points([{}, {"a": (1, 8)}], season, "sprint")])
    assert title_fight.points_left(points, who).tolist() == [expected, 0]


def test_the_story_of_a_season():
    rounds = [{"a": (1, 25), "b": (2, 18)}, {"a": (None, 0), "b": (1, 25)},
              {"a": (None, 0), "b": (1, 25)}, {"a": (1, 25), "b": (2, 18)}]
    story = title_fight.compare_seasons(make_points(rounds)).iloc[0]
    assert (story["champion"], story["second"]) == ("b", "a")
    assert story["lead_changes"] == 1
    assert story["biggest_hole"] == 7
    assert story["gap_at_the_end"] == 36
    assert story["decided_after"] == 3                      # 43 ahead, and only 26 left


def test_exactly_as_many_points_left_is_not_decided_yet():
    rounds = [{"a": (1, 26), "b": (2, 0)}, {"a": (None, 0), "b": (2, 18)}]
    assert title_fight.compare_seasons(make_points(rounds)).iloc[0]["decided_after"] == 2


def test_loading_from_silver(tmp_path):
    for table, points in [("results", 25.0), ("sprint", 8.0)]:
        write_silver(pd.DataFrame({
            "season": [2024] * 2, "round": [1] * 2, "driver_id": ["a", "b"],
            "constructor_id": ["red", "blue"], "position": [1, 2], "position_text": ["1", "R"],
            "points": [points, 0.0]}), "jolpica", table, {"season": 2024}, tmp_path)
    points = title_fight.load_points([2024], tmp_path)
    assert points["event"].tolist() == ["sprint"] * 2 + ["grand prix"] * 2
    assert points["place"].notna().tolist() == [True, False] * 2        # R = retired
    assert title_fight.season_table(points)["total"].tolist() == [33, 0]
    assert title_fight.all_tables(points)["season"].tolist() == [2024, 2024]
