"""Tests for the dice of one race. In the made-up league we know the size of every die."""
import numpy as np
import pandas as pd
import pytest

from f1platform import dice

TRUE = dice.Dice(car=0.8, driver=0.3, team_luck=0.2, driver_luck=0.5, car_change=0.0,
                 not_finish=0.1)


def make_league(seasons, rounds=20, change=0.0, seed=3):
    """Ten teams with two drivers. Every score is made of the parts in TRUE."""
    random, rows = np.random.default_rng(seed), []
    team = np.arange(20) // 2
    for season in seasons:
        car, driver = random.normal(0, TRUE.car, 10), random.normal(0, TRUE.driver, 20)
        better = random.normal(0, change, 10)
        for number in range(1, rounds + 1):
            score = (car[team] + driver + better[team] * (number > rounds / 2)
                     + random.normal(0, TRUE.team_luck, 10)[team]
                     + random.normal(0, TRUE.driver_luck, 20))
            score[random.random(20) < TRUE.not_finish] -= 100
            place = (-score).argsort().argsort() + 1
            rows += [{"season": season, "round": number, "driver_id": f"d{one}",
                      "constructor_id": f"t{team[one]}", "position": place[one],
                      "finished": score[one] > -50} for one in range(20)]
    return pd.DataFrame(rows)


def make_strength(averages, teams):
    table = pd.DataFrame({"driver_id": [f"d{one}" for one in range(len(teams))],
                          "constructor_id": teams, "strength": averages})
    return dice.Strength(table, np.array(averages, float), np.zeros((len(teams),) * 2))


def test_the_winner_gets_the_best_score_and_the_middle_is_0():
    results = pd.DataFrame({"season": 2024, "round": 1, "driver_id": list("abcd"),
                            "constructor_id": "x", "position": [1, 2, 3, 4],
                            "finished": [True, True, True, False]})
    scores = dice.add_scores(results)
    assert scores["driver_id"].tolist() == ["a", "b", "c"]          # d did not finish
    assert scores["score"].tolist() == pytest.approx([0.967, 0, -0.967], abs=0.001)


def test_the_sizes_come_back():
    learned = dice.learn_dice(make_league(range(2010, 2015)))
    assert learned.not_finish == pytest.approx(0.1, abs=0.02)
    # the scores always have the same total spread, so only the order of the sizes is comparable
    assert learned.car > learned.driver_luck > learned.driver > learned.team_luck
    assert learned.car_change < 0.15


def test_a_car_that_really_changes_is_seen():
    scores = dice.add_scores(make_league(range(2010, 2015), change=0.8))
    assert dice.learn_change(scores, 0.2, 0.5) > 0.4


def test_the_strength_gets_surer_with_more_races():
    league = make_league([2023])
    early = dice.rate(league[league["round"] <= 2], TRUE).table
    late = dice.rate(league, TRUE).table
    assert (early["high"] - early["low"]).mean() > 1.5 * (late["high"] - late["low"]).mean()
    assert late["strength"].is_monotonic_decreasing


def test_a_driver_sits_in_the_newest_car():
    results = make_league([2023], rounds=4)
    results.loc[(results["driver_id"] == "d0") & (results["round"] == 4), "constructor_id"] = "t9"
    table = dice.rate(results, TRUE).table.set_index("driver_id")
    assert table.loc["d0", "constructor_id"] == "t9"


def test_every_place_is_given_once():
    team = np.array([0, 0, 1, 1])
    places = dice.throw_race(np.zeros((500, 4)), team, TRUE, np.random.default_rng(0))
    for game in places:
        finished = sorted(game[game > 0])
        assert finished == list(range(1, len(finished) + 1))
    assert (places == 0).mean() == pytest.approx(TRUE.not_finish, abs=0.03)


def test_the_strong_driver_wins_most_but_not_always():
    chances = dice.next_race(make_strength([1.0, 0.0, 0.0], ["x", "y", "z"]), TRUE)
    assert 0.6 < chances["win"][0] < 0.95
    assert chances["win"].sum() == pytest.approx(1, abs=0.01)
    assert chances["win"][1] == pytest.approx(chances["win"][2], abs=0.03)


def test_the_same_seed_gives_the_same_dice():
    strength = make_strength([0.5, 0.0], ["x", "y"])
    pd.testing.assert_frame_equal(dice.next_race(strength, TRUE), dice.next_race(strength, TRUE))


def test_a_car_can_change_but_both_drivers_feel_it():
    size = dice.Dice(0.8, 0.3, 0.2, 0.5, car_change=0.4, not_finish=0.1)
    strengths = dice.draw_strengths(make_strength([0, 0, 0], ["x", "x", "y"]), size, 5_000,
                                    np.random.default_rng(0), halves=1)
    assert strengths[:, 0] == pytest.approx(strengths[:, 1], abs=1e-6)
    assert strengths[:, 0].std() == pytest.approx(0.4, abs=0.03)


def test_the_check_never_uses_the_future(monkeypatch):
    league, seen = make_league([2021, 2022], rounds=6), []
    monkeypatch.setattr(dice, "learn_dice", lambda past: seen.append(past["season"].max()) or TRUE)
    checks = dice.check_next_races(league, [2022], throws=200)
    assert seen == [2021]
    assert sorted(checks["round"].unique()) == [4, 5, 6]
    changed = league.copy()
    changed.loc[changed["round"] == 6, "position"] = 21 - changed["position"]
    again = dice.check_next_races(changed, [2022], throws=200)
    assert again["podium"].tolist() == checks["podium"].tolist()


def test_said_and_happened():
    checks = pd.DataFrame({"season": 2022, "podium": [0.1, 0.1, 0.9, 0.9],
                           "on_podium": [False, False, True, True], "simple": [0.5] * 4})
    table = dice.said_and_happened(checks)
    assert table["how_many"].tolist() == [2, 2]
    assert table["happened"].tolist() == [0, 1]
    assert dice.misses(checks)["better_by"][0] == pytest.approx(0.24)
