"""Tests for you against the real teams, with made-up races where we know every strategy."""
from dataclasses import replace

import pandas as pd
import pytest
from test_luck import make_luck
from test_pit_stops import make_laps
from test_strategy import make_circuit

from f1platform import replay as game
from f1platform import strategy
from f1platform.luck import learn_luck


def make_replay(safety_laps=(), **changes):
    circuit = make_circuit(**({"wear": 0.1} | changes))
    return game.Replay(circuit, circuit, make_luck(), set(safety_laps))


def test_the_real_plans_are_found():
    plans = game.real_plans(make_laps(seasons=(2024,))).set_index("driver_id")
    assert len(plans) == 14
    assert plans.loc["d0", "tyres"] == ["MEDIUM", "HARD"]
    assert plans.loc["d0", "stop_laps"] == [12]
    assert plans.loc["d5", "stop_laps"] == [17]


def test_new_tyres_without_a_pit_stop_do_not_count():
    laps = make_laps(seasons=(2024,))
    laps["label"] = laps["label"].replace("pit stop", "clean")
    plans = game.real_plans(laps)
    assert plans["stop_laps"].map(len).sum() == 0
    assert plans["not_seen"].tolist() == [1] * 14
    assert game.old_races(laps, plans).empty


def test_a_lap_where_everybody_stops_is_a_red_flag():
    laps = make_laps(seasons=(2024,))
    plans = game.real_plans(laps)
    assert len(game.old_races(laps, plans)) == 1
    plans["stop_laps"] = [[12] for _ in range(len(plans))]
    assert game.old_races(laps, plans).empty


def test_free_tyres_at_a_red_flag_are_not_a_normal_race():
    laps = make_laps(seasons=(2024,))
    plans = game.real_plans(laps)
    plans["tyres"] = [["HARD"] if car < 5 else ["MEDIUM", "HARD"] for car in range(len(plans))]
    assert game.old_races(laps, plans).empty


def test_many_stops_behind_a_safety_car_are_still_a_normal_race():
    laps = make_laps(seasons=(2024,))
    plans = game.real_plans(laps)
    plans["stop_laps"] = [[12] if car < 11 else [20] for car in range(len(plans))]     # 11 of 14
    assert len(game.old_races(laps, plans)) == 1


def test_every_hidden_race_has_a_reason():
    laps = make_laps(seasons=(2024, 2025))
    laps.loc[(laps["season"] == 2025) & (laps["lap_number"] == 5), "label"] = "rain race"
    races = game.check_races(laps, game.real_plans(laps)).set_index("season")
    assert races["reason"].to_dict() == {2024: "", 2025: game.WET}


def test_the_seconds_are_right():
    race = make_replay(safety_laps=[10])
    # soft 10 laps and hard 20 laps, with 1.5 x 0.1 wear per lap, and a stop of 20 seconds
    tyres = -0.3 * 10 + 0.15 * 1.3 * 45 + 0.2 * 20 + 0.15 * 0.8 * 190
    assert game.seconds_lost(race, ["SOFT", "HARD"], [10]) == pytest.approx(tyres + 20 - 5)
    assert game.seconds_lost(make_replay(), ["SOFT", "HARD"], [10]) == pytest.approx(tyres + 20)


def test_the_question_comes_only_when_you_can_still_stop():
    plan = ["MEDIUM", "HARD"]
    assert game.next_question(make_replay([12, 13]), plan, [15]) == (12, [12])
    assert game.next_question(make_replay([12, 13]), plan, [11]) is None        # already stopped
    assert game.next_question(make_replay([12]), plan, [12]) is None            # stops anyway
    assert game.next_question(make_replay(), plan, [15]) is None
    assert game.next_question(make_replay([7]), plan, [15]) is None             # tyres too new
    three = game.next_question(make_replay([14]), ["SOFT", "MEDIUM", "HARD"], [6, 18])
    assert three == (14, [6, 14])


def test_the_computer_reacts_but_does_not_know_the_future():
    tyres, calm = game.computer_drives(make_replay())
    assert calm == strategy.all_strategies(make_circuit(wear=0.1)).iloc[0]["stop_laps"]
    assert game.computer_drives(make_replay([calm[0] - 1])) == (tyres, [calm[0] - 1, *calm[1:]])
    # a safety car after its stop changes nothing
    assert game.computer_drives(make_replay([29])) == (tyres, calm)


def test_the_computer_cannot_learn_from_the_race_itself():
    laps = make_laps()
    race = game.old_races(laps, game.real_plans(laps)).iloc[1]
    luck = learn_luck(laps)
    with pytest.raises(ValueError, match="before this race"):
        game.make_replay(laps, race, strategy.learn(laps), luck)
    known = strategy.learn(laps[laps["season"] < race["season"]])
    replay = game.make_replay(laps, race, known, luck)
    assert replay.real.stop_cost == pytest.approx(22, abs=0.6)


def test_all_drivers_are_sorted():
    laps = make_laps(seasons=(2024,))
    race = make_replay()
    race = replace(race, real=replace(race.real, race_laps=40))
    drivers = game.all_drivers(race, game.real_plans(laps))
    assert drivers["seconds"].is_monotonic_increasing
    assert game.nice_name("max_verstappen") == "Max Verstappen"


def test_teammates_are_compared_once():
    drivers = pd.DataFrame({"season": 2024, "round": 1, "driver_id": ["a", "b", "c"],
                            "seconds": [10.0, 20.0, 21.0]})
    results = pd.DataFrame({"season": 2024, "round": 1, "driver_id": ["a", "b", "c"],
                            "constructor_id": ["x", "x", "y"], "finish_position": [3, 5, 1]})
    pairs = game.compare_teammates(drivers, results)
    assert len(pairs) == 1
    assert pairs["better_in_front"].tolist() == [True]
