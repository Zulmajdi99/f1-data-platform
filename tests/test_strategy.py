"""Tests for the strategy simulator. The small circuits are made up, so we can check the sums."""
from itertools import product

import numpy as np
import pandas as pd
import pytest
from test_pit_stops import make_laps

from f1platform import strategy


def make_circuit(**changes):
    tyres = pd.DataFrame({"start": [-0.3, 0.0, 0.2], "wear": [1.3, 1.0, 0.8],
                          "longest": [0.6, 0.8, 1.0]}, index=["SOFT", "MEDIUM", "HARD"])
    facts = {"race_laps": 30, "stop_cost": 20.0, "wear": 0.05, "tyres": tyres,
             "options": ["SOFT", "MEDIUM", "HARD"]}
    return strategy.Circuit(**facts | changes)


def test_the_seconds_of_a_stint_are_right():
    lost = strategy.stint_seconds(make_circuit(), factor=1.0)
    # hard, 3 laps: 3 x 0.2 for the slow start, and 0.05 x 0.8 x (0 + 1 + 2) for the wear
    assert lost["HARD"][3] == pytest.approx(0.6 + 0.12)
    assert np.isinf(lost["SOFT"][19])           # the longest stint is 60% of 30 laps


def test_the_stops_are_the_best_of_all_possible_stops():
    """Compare the clever way with simply trying everything."""
    lost = strategy.stint_seconds(make_circuit(), factor=2.0)
    stints = [lost["SOFT"], lost["MEDIUM"], lost["HARD"]]
    seconds, stops = strategy.best_stops(stints)
    everything = {(a, b): stints[0][a] + stints[1][b - a] + stints[2][30 - b]
                  for a, b in product(range(31), range(31)) if a <= b}
    assert seconds == pytest.approx(min(everything.values()))
    assert everything[tuple(stops)] == pytest.approx(seconds)


def test_cheap_stops_and_much_wear_give_more_stops():
    calm = strategy.all_strategies(make_circuit(wear=0.02))
    busy = strategy.all_strategies(make_circuit(wear=0.3, stop_cost=10.0))
    assert calm["stops"].iloc[0] == 1
    assert busy["stops"].iloc[0] > 1
    assert calm["slower_by"].iloc[0] == 0


def test_the_rules_of_the_race():
    table = strategy.all_strategies(make_circuit(options=["MEDIUM", "HARD"]))
    assert not table["tyres"].str.contains("SOFT").any()
    assert table["tyres"].map(lambda tyres: len(set(tyres.split(" - ")))).min() == 2


def test_the_curve_and_the_table_agree():
    circuit = make_circuit()
    table = strategy.all_strategies(circuit).set_index("tyres")
    curve = strategy.one_stop_curve(circuit, "MEDIUM", "HARD")
    assert [curve.idxmin()] == table.loc["MEDIUM - HARD", "stop_laps"]


def test_learn_from_made_up_races():
    laps = make_laps()
    known = strategy.learn(laps)
    circuit = known.circuit("test")
    assert circuit.race_laps == 40
    assert circuit.stop_cost == pytest.approx(22, abs=0.6)
    assert circuit.options == ["MEDIUM", "HARD"]
    with pytest.raises(ValueError, match="race_laps"):
        known.circuit("new_place")
    assert strategy.what_teams_did(laps)["real_stops"].tolist() == [1, 1, 1]


def test_the_factor_is_chosen_from_earlier_seasons_only():
    advice = pd.DataFrame({"season": [2022, 2023, 2024], "real_stops": [2.0, 1.0, 1.0],
                           "always one stop": 1, "same as earlier here": 2.0,
                           1.0: 1, 1.25: 1, 1.5: 1, 1.75: 1, 2.0: 2})
    scores = strategy.practise_factors(advice)
    assert scores["factor"].tolist() == [2.0, 1.0]
    assert scores["simulator"].tolist() == [1.0, 0.0]
