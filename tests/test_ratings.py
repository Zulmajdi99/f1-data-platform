"""Tests for the chain of teammates, with made-up drivers whose real rating we know."""
import numpy as np
import pandas as pd
import pytest

from f1platform import ratings
from f1platform.teammates import PARTS

TALENT = {"a": 0.4, "b": 0.0, "c": 0.2, "d": -0.6, "x": 0.0, "y": 0.1}
CARS = {"red": 1.0, "blue": -1.0}
SEATS = {2021: {"red": ("a", "b"), "blue": ("c", "d")}, 2022: {"red": ("a", "d"),
                                                             "blue": ("b", "c")}}


def make_duels(seats=SEATS, races=20, noise=0.05):
    dice = np.random.default_rng(1)
    rows = []
    for season, teams in seats.items():
        for team, (first, second) in teams.items():
            for round_ in range(1, races + 1):
                gap = TALENT[first] - TALENT[second] + dice.normal(0, noise)
                for driver, mate, sign in [(first, second, 1), (second, first, -1)]:
                    rows.append({"season": season, "round": round_, "constructor_id": team,
                                 "driver_id": driver, "teammate_id": mate, "gap": sign * gap})
    return pd.DataFrame(rows)


# a and d never share a car: a - b - c - d
CHAIN = {2021: {"red": ("a", "b")}, 2022: {"red": ("b", "c")}, 2023: {"red": ("c", "d")}}


def test_more_duels_make_a_gap_more_exact():
    duels = make_duels()
    short = duels[(duels["season"] == 2021) | (duels["round"] <= 5)]        # 20 and 5 races
    gaps = ratings.season_gaps(short, "gap").set_index("season")
    assert len(gaps) == 4                                   # one row per pair, not two
    assert gaps.loc[2022, "noise"].iloc[0] == pytest.approx(2 * gaps.loc[2021, "noise"].iloc[0])


def test_the_chain_finds_drivers_who_never_met():
    rated = ratings.rate_drivers(ratings.season_gaps(make_duels(CHAIN), "gap"))
    gap = rated.column("a", 2021) - rated.column("d", 2023)
    low, high = np.percentile(gap, [2.5, 97.5])
    assert low < TALENT["a"] - TALENT["d"] < high
    assert gap.mean() > 0.3         # careful with only 3 links: closer to 0 than the real 1.0


def test_every_link_adds_uncertainty():
    rated = ratings.rate_drivers(ratings.season_gaps(make_duels(CHAIN, noise=0.2), "gap"))
    one_link = rated.column("a", 2021) - rated.column("b", 2021)
    three_links = rated.column("a", 2021) - rated.column("d", 2023)
    assert three_links.std() > one_link.std()


def test_an_island_gets_no_rating():
    seats = {2021: {**SEATS[2021], "green": ("x", "y")}, 2022: SEATS[2022]}
    gaps = ratings.season_gaps(make_duels(seats), "gap")
    islands = ratings.find_islands(gaps)
    assert islands[["a", "b", "c", "d"]].eq(0).all() and islands[["x", "y"]].eq(1).all()
    assert set(ratings.rate_drivers(gaps).table["driver_id"]) == {"a", "b", "c", "d"}


def test_the_average_driver_is_zero_and_chances_add_up_to_1():
    rated = ratings.rate_drivers(ratings.season_gaps(make_duels(), "gap"))
    assert rated.table["rating"].mean() == pytest.approx(0, abs=1e-9)
    best = ratings.chance_best(rated, 2022)
    assert best["driver_id"].iloc[0] == "a"
    assert best["chance_best"].sum() == pytest.approx(1)
    with pytest.raises(KeyError):
        rated.column("a", 1999)


def test_hidden_duels_are_guessed_from_the_rest():
    gaps = ratings.season_gaps(make_duels(), "gap")
    test = ratings.hide_and_guess(gaps)
    assert len(test) == 4 and test["right_driver"].all()        # the square stays linked


def test_a_pair_without_another_link_cannot_be_guessed():
    """In a chain without a circle, hiding one link cuts the chain in two."""
    gaps = ratings.season_gaps(make_duels(CHAIN), "gap")
    assert len(ratings.hide_and_guess(gaps)) == 0


def test_most_improved_finds_the_change():
    duels = make_duels()
    later = duels["season"] == 2022
    duels.loc[later & (duels["driver_id"] == "a"), "gap"] += 1.0
    duels.loc[later & (duels["teammate_id"] == "a"), "gap"] -= 1.0
    steps = ratings.most_improved(ratings.rate_drivers(ratings.season_gaps(duels, "gap")))
    assert steps["driver_id"].iloc[0] == "a" and steps["change"].iloc[0] > 0
    assert (steps["from"] + 1 == steps["to"]).all()


def test_quali_pace_takes_out_the_track_that_gets_faster():
    """d is out after Q1. The track is 1% faster in Q2, and that must not count against d."""
    race = pd.DataFrame({"season": 2024, "round": 1, "constructor_id": "red",
                         "driver_id": list("abcd"), PARTS[0]: [100.0, 101.0, 102.0, 103.0],
                         PARTS[1]: [99.0, 99.99, 100.98, None], PARTS[2]: np.nan})
    pace = ratings.quali_pace(race).set_index("driver_id")["pace_pct"]
    assert pace["a"] - pace["d"] == pytest.approx(3.0, abs=0.1)     # and not 4


def test_the_car_is_the_pace_without_the_driver():
    rated = ratings.rate_drivers(ratings.season_gaps(make_duels(), "gap"))
    pace = pd.DataFrame([{"season": season, "round": round_, "constructor_id": team,
                          "driver_id": driver, "pace_pct": CARS[team] + TALENT[driver]}
                         for season, teams in SEATS.items() for team, pair in teams.items()
                         for driver in pair for round_ in range(1, 6)])
    cars = ratings.rate_cars(pace, rated)
    table = cars.table.set_index(["season", "constructor_id"])["rating"]
    assert table[2021, "red"] - table[2021, "blue"] == pytest.approx(2.0, abs=0.15)
    assert table[2021, "red"] + table[2021, "blue"] == pytest.approx(0, abs=1e-9)
    spread = ratings.compare_spread(rated, cars).set_index(["season", "what"])["spread_pct"]
    assert spread[2021, "car"] > spread[2021, "driver"]


def test_the_luck_of_the_races_makes_the_range_of_a_car_wider():
    rated = ratings.rate_drivers(ratings.season_gaps(make_duels(), "gap"))
    dice = np.random.default_rng(5)
    pace = pd.DataFrame([{"season": 2022, "constructor_id": team, "driver_id": driver,
                          "pace_pct": CARS[team] + TALENT[driver] + dice.normal(0, 0.5)}
                         for team, pair in SEATS[2022].items() for driver in pair
                         for _ in range(8)])
    calm, luck = (ratings.rate_cars(pace, rated, race_luck=choice).table
                  for choice in (False, True))
    assert ((luck["high"] - luck["low"]) > (calm["high"] - calm["low"])).all()


def test_race_pace_is_against_the_field_on_the_same_lap():
    laps = pd.DataFrame([{"season": 2024, "round": 1, "constructor_id": "red", "lap_number": lap,
                          "driver_id": driver, "lap_seconds": time - lap * 0.1, "label": "clean"}
                         for driver, time in [("a", 99.0), ("b", 100.0), ("c", 101.0)]
                         for lap in range(1, 20)])
    pace = ratings.race_pace(laps).set_index("driver_id")["pace_pct"]
    assert pace["b"] == pytest.approx(0) and pace["a"] == pytest.approx(1.0, abs=0.05)
