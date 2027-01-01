"""Tests for the championship simulator, with a small made-up season."""
import numpy as np
import pandas as pd
import pytest

from f1platform import simulator
from f1platform.dice import Dice
from f1platform.what_if import points_for

TEAM = np.arange(20) // 2
SAFE = Dice(car=0.7, driver=0.3, team_luck=0.2, driver_luck=0.5, car_change=0.2, not_finish=0.0)
RULES = simulator.Rules(SAFE, sprint_out=0.0, fastest=np.full(10, 0.1))


def make_season(season=2025, rounds=6, sprints=(5,), seed=1):
    """Driver d0 is usually the best, d19 the worst. Gives points and results."""
    random, points, results = np.random.default_rng(seed), [], []
    for number in range(1, rounds + 1):
        for event in ["sprint"] * (number in sprints) + ["grand prix"]:
            place = (np.arange(20) + random.normal(0, 4, 20)).argsort().argsort() + 1
            for one in range(20):
                row = {"season": season, "round": number, "driver_id": f"d{one}",
                       "constructor_id": f"t{TEAM[one]}"}
                points.append({**row, "event": event, "place": float(place[one]),
                               "points": points_for(season, event, place[one])})
                if event == "grand prix":
                    results.append({**row, "position": place[one], "finished": True})
    return pd.DataFrame(points), pd.DataFrame(results)


def test_the_extra_point_is_found_until_2024():
    points, _ = make_season(2024, rounds=1, sprints=())
    points.loc[points["place"] == 4, "points"] += 1
    assert simulator.extra_points(points).tolist() == [4]
    assert simulator.extra_points(points.assign(season=2025)).empty


def test_the_rules_never_see_this_season_or_later():
    old, new = make_season(2023, seed=1), make_season(2024, seed=2)
    changed = make_season(2024, seed=9)
    one = simulator.learn_rules(pd.concat([old[0], new[0]]), pd.concat([old[1], new[1]]), 2024)
    two = simulator.learn_rules(pd.concat([old[0], changed[0]]),
                                pd.concat([old[1], changed[1]]), 2024)
    assert one.dice == two.dice and one.sprint_out == two.sprint_out
    assert one.fastest.tolist() == two.fastest.tolist()


def test_the_calendar_holds_no_results():
    left = simulator.what_is_left(make_season()[0], after=4)
    assert list(left.columns) == ["round", "event"]
    assert left["event"].tolist() == ["sprint", "grand prix", "grand prix"]


def test_what_really_happened_later_does_not_matter():
    points, results = make_season()
    other = points.copy()
    other.loc[other["round"] > 3, ["place", "points"]] = [1.0, 99.0]
    one = simulator.play(points, results, 3, RULES, throws=50)["drivers"].table()
    two = simulator.play(other, results, 3, RULES, throws=50)["drivers"].table()
    pd.testing.assert_frame_equal(one, two)


@pytest.mark.parametrize("season, per_race", [(2025, 101), (2024, 102)])
def test_every_race_gives_the_right_number_of_points(season, per_race):
    games = simulator.play(*make_season(season), 3, RULES, throws=40)["drivers"]
    new = games.end.sum(axis=1) - games.now.sum()
    sprint = 36
    # the place of the fastest lap is always one of the first ten, and here everybody finishes
    assert new.tolist() == [3 * per_race + sprint] * 40


def test_a_team_has_the_points_of_its_drivers():
    games = simulator.play(*make_season(), 3, RULES, throws=30)
    drivers, teams = games["drivers"], games["teams"]
    both = pd.DataFrame(drivers.end.T).groupby([f"t{int(name[1:]) // 2}" for name in
                                                drivers.names]).sum().loc[teams.names]
    assert np.allclose(both.to_numpy().T, teams.end)


def test_a_lead_that_nobody_can_catch_is_always_enough():
    points, results = make_season()
    points.loc[(points["round"] == 1) & (points["driver_id"] == "d7"), "points"] = 500
    table = simulator.play(points, results, 5, RULES, throws=100)["drivers"].table()
    assert table.loc[0, "driver_id"] == "d7" and table.loc[0, "title"] == 1


def test_one_champion_per_game():
    table = simulator.play(*make_season(), 2, RULES, throws=100)["drivers"].table()
    assert table["title"].sum() == pytest.approx(1)
    assert table["top_3"].sum() == pytest.approx(3)
    assert (table["low"] <= table["average_end"]).all()


def test_with_the_same_points_the_most_wins_decide():
    bank = pd.DataFrame({"points": [50.0, 50.0, 50.0], 1: [1.0, 2.0, 1.0], 2: [3.0, 0.0, 4.0],
                         3: [0.0, 0.0, 0.0]}, index=["a", "b", "c"])
    nothing = np.zeros((1, 3))
    games = simulator.finish("drivers", bank, nothing, [nothing] * 3)
    assert games.rank.tolist() == [[3, 1, 2]]


def test_a_driver_who_left_keeps_the_old_points():
    points, results = make_season()
    gone = (points["driver_id"] == "d3") & (points["round"] == 3)
    games = simulator.play(points[~gone], results[~((results["driver_id"] == "d3")
                                                    & (results["round"] == 3))], 3, RULES, 20)
    table = games["drivers"].table().set_index("driver_id")
    assert table.loc["d3", "low"] == table.loc["d3", "high"] == table.loc["d3", "now"]


def test_more_doubt_about_the_car_makes_the_range_wider():
    wild = simulator.Rules(Dice(0.7, 0.3, 0.2, 0.5, 1.0, 0.0), 0.0, RULES.fastest)
    season = make_season()
    ranges = [(table["high"] - table["low"]).mean() for table in
              (simulator.play(*season, 2, rules, 500)["drivers"].table()
               for rules in (RULES, wild))]
    assert ranges[1] > ranges[0]


def test_one_table_after_every_round():
    story = simulator.chances_per_round(*make_season(), RULES, throws=20)
    assert story["round"].unique().tolist() == [3, 4, 5]
    assert story.groupby("round")["title"].sum().tolist() == pytest.approx([1, 1, 1])
