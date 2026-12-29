"""Tests for safety cars and luck, with made-up races and a hat that we fill ourselves."""
import numpy as np
import pandas as pd
import pytest
from test_pit_stops import make_laps
from test_strategy import make_circuit

from f1platform import luck, strategy


def make_luck(**changes):
    facts = {"counts": pd.DataFrame({"circuit_id": ["a", "a", "b"], "safety_cars": [2, 2, 0]}),
             "safety_cars": pd.DataFrame({"first_lap": [20], "race_laps": [40], "length": [3]}),
             "saved": 5.0, "wear_spread": 0.0, "stop_spread": np.array([0.0])}
    return luck.Luck(**facts | changes)


def drive(circuit, tyres, out, saved=5.0):
    """One race, with safety cars on the laps in out."""
    table = np.zeros((1, circuit.race_laps + 1), dtype=bool)
    table[0, list(out)] = True
    return luck.drive(circuit, luck.make_plan(circuit, tyres), make_luck(saved=saved), table,
                      np.array([circuit.wear]), np.zeros((1, 3)))[0]


def test_safety_cars_are_found_in_the_lap_times():
    laps = make_laps(seasons=(2023, 2024), safety_car=(5, 6, 30))
    found = luck.find_safety_cars(laps)
    assert found["first_lap"].tolist() == [5, 30, 5, 30]
    assert found["length"].tolist() == [2, 1, 2, 1]
    assert luck.count_safety_cars(laps)["safety_cars"].tolist() == [2, 2]
    assert luck.count_safety_cars(make_laps())["safety_cars"].tolist() == [0, 0, 0]


def test_the_expected_number_is_pulled_to_the_average():
    counts = make_luck().counts
    assert 4 / 3 < luck.expected_safety_cars(counts, "a") < 2
    assert luck.expected_safety_cars(counts, "new") == pytest.approx(4 / 3)


def test_without_luck_we_get_the_calm_race_of_part_1():
    circuit = make_circuit(wear=0.1)
    table = strategy.all_strategies(circuit).set_index("tyres")["slower_by"]
    names = ["MEDIUM - HARD", "SOFT - MEDIUM - HARD", "SOFT - MEDIUM - MEDIUM - HARD"]
    lost = pd.Series({name: drive(circuit, name.split(" - "), []) for name in names})
    assert (lost - lost.iloc[0]).to_numpy() == pytest.approx(
        (table[names] - table[names[0]]).to_numpy())


def test_a_safety_car_at_the_right_moment_helps():
    circuit = make_circuit()
    planned = strategy.one_stop_curve(circuit, "MEDIUM", "HARD").idxmin()
    calm = drive(circuit, ["MEDIUM", "HARD"], [])
    assert drive(circuit, ["MEDIUM", "HARD"], [planned]) == pytest.approx(calm - 5)
    # one lap before the plan we stop early: nearly the same 5 seconds
    assert calm - 5 < drive(circuit, ["MEDIUM", "HARD"], [planned - 1]) < calm - 4
    # after the stop it is too late
    assert drive(circuit, ["MEDIUM", "HARD"], [planned + 1]) == pytest.approx(calm)


def test_the_curve_says_when_to_stop():
    circuit = make_circuit(wear=0.1)
    win = luck.safety_car_curve(circuit, make_luck(), "MEDIUM", "HARD")
    planned = strategy.one_stop_curve(circuit, "MEDIUM", "HARD").idxmin()
    assert win.iloc[0] < 0 < win[planned - 1] < 5


def test_the_hat_gives_safety_cars_in_the_right_place():
    out = luck.draw_safety_cars("new", 60, make_luck(), 2000, np.random.default_rng(1))
    assert set(np.flatnonzero(out.any(axis=0))) == {30, 31, 32}
    assert out[:, 30].mean() == pytest.approx(1 - np.exp(-4 / 3), abs=0.04)


def test_play_many_races():
    laps = make_laps(safety_car=(5, 6, 30))
    known, hat = strategy.learn(laps), luck.learn_luck(laps)
    known.tyres["longest"] = 0.8            # these small races have too few stops to learn it
    played = luck.play(known, hat, "test", races=200)
    assert len(played) == 200
    pd.testing.assert_frame_equal(played, luck.play(known, hat, "test", races=200))
    assert luck.summary(played)["wins"].sum() == pytest.approx(100)
    assert luck.chance_of_stops(played).sum() == pytest.approx(100)
