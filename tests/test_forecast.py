"""Tests for the lap-time forecast, with made-up races."""
import numpy as np
import pandas as pd
import pytest

from f1platform import forecast


def make_laps(seasons=(2022, 2023, 2024), drivers=14, race_laps=30):
    """Every lap is a bit different (dice). Each driver stops once, and lap 1 is not clean."""
    dice = np.random.default_rng(2)
    rows = []
    for season in seasons:
        for number in range(drivers):
            stop, age = 10 + number, 0
            for lap in range(1, race_laps + 1):
                rows.append({
                    "season": season, "round": 1, "race_name": "Test", "circuit_id": "test",
                    "driver_id": f"d{number}", "lap_number": lap,
                    "compound": "MEDIUM" if lap <= stop else "HARD", "tyre_age_laps": float(age),
                    "stint_number": 1.0 if lap <= stop else 2.0,
                    "lap_seconds": 90 + 0.2 * number + 0.08 * age + dice.normal(0, 0.1),
                    "label": "first lap" if lap == 1 else
                             "pit stop" if lap in (stop, stop + 1) else "clean"})
                age = 0 if lap == stop else age + 1
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def laps():
    return make_laps()


def at(table, lap, driver="d0", season=2024):
    chosen = (table["season"] == season) & (table["driver_id"] == driver)
    return table[chosen & (table["lap_number"] == lap)].iloc[0]


def test_the_answer_is_the_lap_a_few_laps_later(laps):
    table = forecast.make_forecast_table(laps, ahead=2)
    times = laps[(laps["season"] == 2024) & (laps["driver_id"] == "d0")].set_index("lap_number")
    now = at(table, 20)
    assert now["future_lap"] == times.loc[22, "lap_seconds"]
    assert now["last_lap"] == times.loc[20, "lap_seconds"]
    assert now["average_3"] == pytest.approx(times.loc[18:20, "lap_seconds"].mean())


def test_no_forecast_over_a_pit_stop_or_without_3_laps(laps):
    table = forecast.make_forecast_table(laps, ahead=2)         # d0 stops on lap 10
    lap_numbers = table[(table["season"] == 2024) & (table["driver_id"] == "d0")]["lap_number"]
    assert lap_numbers.tolist() == [4, 5, 6, 7, *range(14, 29)]


def test_the_clues_never_see_the_future(laps):
    """Change everything after lap 20. What is known at the end of lap 20 must stay the same."""
    changed = laps.copy()
    later = (changed["season"] == 2024) & (changed["lap_number"] > 20)
    changed.loc[later, "lap_seconds"] += 5
    before, after = (at(forecast.make_forecast_table(data), 20) for data in (laps, changed))
    pd.testing.assert_series_equal(before[forecast.CLUES], after[forecast.CLUES])
    assert after["future_lap"] == pytest.approx(before["future_lap"] + 5)


def test_other_cars_on_the_same_lap_are_not_known_yet(laps):
    changed = laps.copy()
    others = (changed["season"] == 2024) & (changed["lap_number"] == 20) & (
        changed["driver_id"] != "d0")
    changed.loc[others, "lap_seconds"] += 5
    before, after = (at(forecast.make_forecast_table(data), 20) for data in (laps, changed))
    pd.testing.assert_series_equal(before[forecast.CLUES], after[forecast.CLUES])


def test_the_first_season_has_no_expected_wear(laps):
    wear = forecast.expected_wear(laps).set_index("season")["expected_wear"]
    assert np.isnan(wear[2022])
    assert wear[2024] > 0


@pytest.mark.parametrize("method", [forecast.weights, forecast.trees])
def test_the_models_give_a_time_for_every_row(laps, method):
    table = forecast.make_forecast_table(laps)
    past, exam = table[table["season"] < 2024], table[table["season"] == 2024]
    times = method(past, exam)
    assert times.index.equals(exam.index)
    assert times.between(85, 100).all()


def test_the_score():
    exam = pd.DataFrame({"future_lap": [90.0, 91.0], "last_lap": [90.5, 90.0]})
    guess = forecast.same_as_last_lap(exam, exam)
    assert forecast.score_seconds(exam, guess) == {"laps": 2, "seconds_off": 0.75}
