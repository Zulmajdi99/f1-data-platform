"""Tests for wet and dry, hot and cold, and the track families, with made-up races."""
import numpy as np
import pandas as pd
import pytest

from f1platform import conditions


def make_laps(seconds: dict[str, float], compound="HARD", laps=30, round_=1, slow=()):
    """Every driver does one stint with the same lap time. slow = laps behind the safety car."""
    return pd.DataFrame([{
        "season": 2024, "round": round_, "circuit_id": "spa", "constructor_id": "red",
        "driver_id": driver, "lap_number": lap, "stint_number": 1.0, "compound": compound,
        "lap_seconds": time * (1.5 if lap in slow else 1)}
        for driver, time in seconds.items() for lap in range(1, laps + 1)])


def make_duels(gaps: np.ndarray, wet_rounds, season=2024):
    """Two teammates, a and b. gaps = how much faster a was in every race."""
    rows = []
    for round_, gap in enumerate(gaps, start=1):
        for driver, mate, sign in [("a", "b", 1), ("b", "a", -1)]:
            rows.append({"season": season, "round": round_, "constructor_id": "red",
                         "driver_id": driver, "teammate_id": mate, "gap_pct": sign * gap,
                         "weather": "wet" if round_ in wet_rounds else "dry"})
    return pd.DataFrame(rows)


def test_pit_stops_and_safety_car_laps_are_left_out():
    laps = conditions.usable_laps(make_laps({"a": 100.0, "b": 101.0}, slow=[10, 11]))
    assert not {1, 10, 11, 30} & set(laps["lap_number"])        # 30 = the end of the stint
    assert laps["lap_number"].nunique() == 26


def test_a_drying_track_is_not_a_safety_car():
    laps = make_laps({"a": 100.0, "b": 101.0}, compound="INTERMEDIATE")
    laps["lap_seconds"] -= laps["lap_number"]                   # 30% faster at the end
    assert conditions.usable_laps(laps)["lap_number"].nunique() == 28


def test_from_a_wet_race_only_the_laps_on_rain_tyres_count():
    dry = make_laps({"a": 100.0, "b": 100.5})
    wet = make_laps({"a": 110.0, "b": 112.2}, compound="INTERMEDIATE", round_=2)
    late = (wet["driver_id"] == "a") & (wet["lap_number"] > 20)
    wet.loc[late, "compound"] = "SOFT"                          # a gambles on slicks
    duels = conditions.pace_duels(conditions.laps_together(pd.concat([dry, wet])))
    a = duels[duels["driver_id"] == "a"].set_index("weather")
    assert a.loc["dry", "gap_pct"] == pytest.approx(0.5)
    assert a.loc["wet", "gap_pct"] == pytest.approx(2.0)
    assert (a.loc["dry", "laps"], a.loc["wet", "laps"]) == (28, 19)


def test_shorten_dry_gives_dry_duels_as_many_laps_as_wet_ones():
    together = conditions.laps_together(pd.concat([
        make_laps({"a": 100.0, "b": 100.5}, laps=50),
        make_laps({"a": 110.0, "b": 111.0}, compound="WET", laps=15, round_=2)]))
    before = conditions.pace_duels(together).groupby("weather")["laps"].first()
    after = conditions.pace_duels(conditions.shorten_dry(together))
    assert before.to_dict() == {"dry": 48, "wet": 13}
    assert set(after["laps"]) == {13}
    assert after["gap_pct"].sum() == pytest.approx(0, abs=1e-9)     # still two mirrored sides


def test_heat_is_only_for_dry_races():
    duels = pd.concat([make_duels(np.zeros(4), wet_rounds=[4])])
    pre_race = pd.DataFrame({"season": 2024, "round": [1, 2, 3, 4],
                             "track_temp_c": [45.0, 30.0, 35.0, 50.0]})
    heat = conditions.add_heat(duels, pre_race).drop_duplicates("round")["heat"]
    assert heat.iloc[:2].tolist() == ["hot", "cold"] and heat.iloc[2:].isna().all()


def test_a_track_without_a_family_stays_empty():
    laps = pd.concat([make_laps({"a": 1.0}), make_laps({"a": 1.0}, round_=2).assign(
        circuit_id="ricard")])
    duels = make_duels(np.zeros(2), wet_rounds=[])
    families = conditions.add_family(duels, laps, pd.Series({"spa": "Fast tracks"}))["family"]
    assert families.notna().tolist() == [True, True, False, False]


def test_how_big_ignores_who_is_faster():
    duels = make_duels(np.array([0.5, -0.5, 0.5, -0.5, 2.0, -2.0]), wet_rounds=[5, 6])
    size = conditions.how_big(duels, "weather").set_index("weather")
    assert size.loc["dry", "size_pct"] == 0.5 and size.loc["wet", "size_pct"] == 2.0
    assert size.loc["wet", "duels"] == 2 and size.loc["dry", "races"] == 4


def test_a_real_rain_driver_is_found():
    dice = np.random.default_rng(1)
    gaps = dice.normal(0, 0.1, 24)
    gaps[:6] += 1.0
    drivers, luck = conditions.who_changes(make_duels(gaps, range(1, 7)), "weather", "wet")
    assert drivers["driver_id"].tolist() == ["a", "b"]
    assert drivers["change"].iloc[0] == pytest.approx(1.0, abs=0.15)
    assert drivers[["races", "other_races"]].iloc[0].tolist() == [6, 18]
    assert luck < 0.01


def test_always_faster_is_not_a_change():
    """a is much faster in every race. That is talent, but not a talent for rain."""
    gaps = 1 + np.random.default_rng(4).normal(0, 0.1, 24)
    drivers, luck = conditions.who_changes(make_duels(gaps, range(1, 7)), "weather", "wet")
    assert drivers["change"].abs().max() < 0.15 and luck > 0.05


def test_too_few_races_is_an_error():
    with pytest.raises(ValueError):
        conditions.who_changes(make_duels(np.zeros(20), [1, 2]), "weather", "wet")
