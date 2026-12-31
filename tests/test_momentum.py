"""Tests for the momentum test, with made-up seasons where we know the truth."""
import numpy as np
import pandas as pd
import pytest

from f1platform import momentum


def make_season(places: dict[str, list], season=2023, teams=None):
    """places = driver -> the place in round 1, 2, 3 ... None = did not finish."""
    teams = teams or {}
    return pd.DataFrame([{"season": season, "round": number, "driver_id": driver,
                          "constructor_id": teams.get(driver, f"team_{driver}"),
                          "position": place or 20, "finished": place is not None}
                         for driver, row in places.items()
                         for number, place in enumerate(row, start=1)])


def row_of(table, round_, driver="a"):
    return table[(table["round"] == round_) & (table["driver_id"] == driver)].iloc[0]


def make_league(memory: float, seasons=range(2021, 2027), rounds=24, seed=1):
    """20 drivers with a fixed strength. memory = how much of the last race stays in the next one."""
    dice = np.random.default_rng(seed)
    rows = []
    for season in seasons:
        strength, extra = dice.normal(0, 3, 20), np.zeros(20)
        for number in range(1, rounds + 1):
            extra = memory * extra + dice.normal(0, 2, 20)
            order = (strength + extra).argsort().argsort() + 1
            rows += [{"season": season, "round": number, "driver_id": f"d{car}",
                      "constructor_id": f"t{car // 2}", "position": int(order[car]),
                      "finished": True} for car in range(20)]
    return pd.DataFrame(rows)


def test_the_clues_only_use_earlier_races():
    table = momentum.make_momentum_table(make_season({"a": [10, 10, 4, 4, 4, 1, 20]}))
    six = row_of(table, 6)
    assert six["place"] == 1
    assert six["driver_average"] == pytest.approx(6.4)          # rounds 1-5, not round 6
    assert six["driver_form"] == pytest.approx(2.4)             # 6.4 - 4 = better than usual
    assert table["round"].min() == momentum.FIRST_ROUND


def test_a_changed_future_does_not_change_the_clues():
    one = momentum.make_momentum_table(make_season({"a": [5, 6, 7, 8, 9, 1, 1]}))
    two = momentum.make_momentum_table(make_season({"a": [5, 6, 7, 8, 9, 19, 19]}))
    clues = [*momentum.MODEL_B, "team_form"]
    assert row_of(one, 6)[clues].tolist() == row_of(two, 6)[clues].tolist()


def test_a_broken_engine_is_not_form():
    results = make_season({"a": [5, 5, 5, None, 5, 5]})
    six = row_of(momentum.make_momentum_table(results), 6)
    assert (six["driver_average"], six["driver_form"]) == (5, 0)
    every_car = row_of(momentum.make_momentum_table(results, finishers_only=False), 6)
    assert every_car["driver_average"] == 8                     # the 20 counts here


def test_no_finish_in_the_last_three_races_means_form_0():
    table = momentum.make_momentum_table(make_season({"a": [5, 7, None, None, None, 5]}))
    assert row_of(table, 6)["driver_form"] == 0
    assert row_of(table, 6)["driver_average"] == 6


def test_the_team_average_uses_both_cars():
    results = make_season({"a": [2] * 6, "b": [6] * 6}, teams={"a": "red", "b": "red"})
    assert row_of(momentum.make_momentum_table(results), 6)["team_average"] == 4


def test_a_new_season_starts_empty():
    results = pd.concat([make_season({"a": [1] * 6}, 2022), make_season({"a": [9] * 6}, 2023)])
    table = momentum.make_momentum_table(results)
    assert table.set_index("season")["driver_average"].to_dict() == {2022: 1, 2023: 9}


def test_the_test_finds_momentum_that_is_really_there():
    table = momentum.make_momentum_table(make_league(memory=0.9))
    result = momentum.compare_models(table, momentum.MODEL_A, momentum.MODEL_B)
    assert momentum.verdict(result)["helps"]
    assert momentum.weight_of(table, momentum.MODEL_B, "driver_form") > 0.3


def test_the_test_finds_nothing_when_there_is_no_momentum():
    table = momentum.make_momentum_table(make_league(memory=0))
    result = momentum.compare_models(table, momentum.MODEL_A, momentum.MODEL_B)
    assert not momentum.verdict(result)["helps"]
    assert abs(result["better_by"].mean()) < 0.03


def test_the_first_season_is_never_guessed():
    table = momentum.make_momentum_table(make_league(memory=0))
    guesses = momentum.guess(table, momentum.MODEL_A)
    assert guesses[table["season"] == 2021].isna().all()
    assert guesses[table["season"] > 2021].notna().all()


@pytest.mark.parametrize("better, helps", [
    ([0.1, 0.1, 0.1, 0.1, 0.1], True), ([0.1, 0.1, 0.1, -0.1, -0.1], False),
    ([0.01, 0.01, 0.01, 0.01, -0.5], False)])
def test_the_rule_needs_both_parts(better, helps):
    assert momentum.verdict(pd.DataFrame({"better_by": better}))["helps"] is helps
