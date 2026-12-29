"""Tests for the pit stops, with made-up races where every stop costs 22 seconds."""
import numpy as np
import pandas as pd
import pytest

from f1platform import pit_stops
from f1platform.laps import label_laps

LAPS = 40


def make_laps(seasons=(2022, 2023, 2024), drivers=14, cost=22.0, safety_car=()):
    """Driver d0 stops on lap 12, d1 on lap 13, and so on. The laps of safety_car take 120 s."""
    rows = []
    for season in seasons:
        for number in range(drivers):
            stop, age = 12 + number, 0
            for lap in range(1, LAPS + 1):
                seconds = (120.0 if lap in safety_car else 90.0) + 0.2 * number
                rows.append({
                    "season": season, "round": 1, "race_name": "Test", "circuit_id": "test",
                    "driver_id": f"d{number}", "constructor_id": "t", "lap_number": lap,
                    "compound": "MEDIUM" if lap <= stop else "HARD", "tyre_age_laps": float(age),
                    "stint_number": 1.0 if lap <= stop else 2.0, "pit_in": lap == stop,
                    "is_pit_out_lap": lap == stop + 1,
                    "lap_seconds": seconds + (cost / 2 if lap in (stop, stop + 1) else 0)})
                age = 0 if lap == stop else age + 1
    return label_laps(pd.DataFrame(rows)).drop(columns=["pit_in", "is_pit_out_lap"])


@pytest.fixture(scope="module")
def table():
    return pit_stops.make_stop_table(make_laps())


def test_the_cost_of_a_stop_is_found():
    stops = pit_stops.measure_stops(make_laps())
    assert len(stops) == 3 * 14
    assert stops["cost"].to_numpy() == pytest.approx(22.0, abs=0.6)
    assert not stops["safety_car"].any()


def test_a_stop_behind_the_safety_car_is_marked():
    stops = pit_stops.measure_stops(make_laps(seasons=(2024,), safety_car=(20, 21)))
    marked = stops.loc[stops["safety_car"].astype(bool), "lap_number"]
    assert set(marked) == {19, 20, 21}
    assert pit_stops.cost_per_race(stops)["stops"].tolist() == [11]


def test_the_two_ways_to_guess_the_cost():
    past = pd.DataFrame({"circuit_id": ["monza", "monza", "monaco"], "cost": [25.0, 27.0, 17.0]})
    exam = pd.DataFrame({"circuit_id": ["monza", "new"], "cost": [26.0, 23.0]})
    assert pit_stops.same_cost_everywhere(past, exam).tolist() == [23.0, 23.0]
    assert pit_stops.cost_of_this_circuit(past, exam).tolist() == [26.0, 23.0]
    assert pit_stops.score_cost(exam, pd.Series([25.0, 23.0]))["seconds_off"] == 0.5


def test_stops_soon_is_true_for_the_last_3_laps_before_the_stop(table):
    d0 = table[(table["season"] == 2024) & (table["driver_id"] == "d0")]
    assert d0.loc[d0["stops_soon"], "lap_number"].tolist() == [9, 10, 11]
    assert 12 not in set(d0["lap_number"])          # the stop itself is not a question any more
    assert d0["lap_number"].max() == LAPS - pit_stops.SOON


def test_the_clues_never_see_the_future(table):
    laps = make_laps()
    now = (laps["season"] == 2024) & (laps["lap_number"] == 20)
    later = (laps["season"] == 2024) & (laps["lap_number"] > 20)
    laps.loc[later | (now & (laps["driver_id"] != "d0")), "lap_seconds"] += 3
    after = pit_stops.make_stop_table(laps)
    before, after = (t[(t["season"] == 2024) & (t["driver_id"] == "d0") & (t["lap_number"] == 20)]
                     for t in (table, after))
    pd.testing.assert_frame_equal(before[pit_stops.CLUES], after[pit_stops.CLUES])


@pytest.mark.parametrize("method", [pit_stops.usual_chance, pit_stops.stop_trees])
def test_the_methods_give_chances(method):
    table = pit_stops.make_stop_table(make_laps(seasons=range(2010, 2025)))
    past, exam = table[table["season"] < 2024], table[table["season"] == 2024]
    chance = method(past, exam)
    assert chance.index.equals(exam.index)
    assert chance.between(0, 1).all()
    assert pit_stops.score_stops(exam, chance)["right_pair"] > 60


def test_is_it_honest():
    exam = pd.DataFrame({"stops_soon": [True, False, False, False]})
    row = pit_stops.is_it_honest(exam, pd.Series([0.25] * 4)).iloc[0]
    assert (row["said"], row["happened"], row["moments"]) == (25, 25, 4)
    assert np.isclose(pit_stops.score_stops(exam, pd.Series([0.25] * 4))["miss"], 0.1875)
