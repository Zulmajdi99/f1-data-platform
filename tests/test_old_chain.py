"""Tests for the chain with a short and a long memory. Made-up drivers with a known talent."""
import numpy as np
import pandas as pd
import pytest

from f1platform import old_chain, ratings

TALENT = {"a": 0.4, "b": 0.0, "c": 0.2, "d": -0.6}
# Since 2021 a square (a-b-d-c-a). Before 2021: a and b were teammates too, and a met d.
SEATS = {2019: {"red": "ab", "blue": "cd"}, 2020: {"red": "ad", "blue": "bc"},
         2021: {"red": "ab", "blue": "cd"}, 2022: {"red": "ac", "blue": "bd"}}


def make_qualifying(seats=SEATS, races=12):
    dice = np.random.default_rng(1)
    return pd.DataFrame([
        {"season": season, "round": round_, "constructor_id": team, "driver_id": driver,
         "q1_seconds": 80 * (1 - TALENT[driver] / 100) + dice.normal(0, 0.02),
         "q2_seconds": None, "q3_seconds": None}
        for season, teams in seats.items() for team, drivers in teams.items()
        for driver in drivers for round_ in range(1, races + 1)])


@pytest.fixture(scope="module")
def chains():
    return old_chain.make_chains(make_qualifying())


@pytest.fixture(scope="module")
def pairs(chains):
    return old_chain.guess_pairs(chains)


def test_the_two_memories_start_in_their_own_year(chains):
    assert set(chains["short"]["season"]) == {2021, 2022}
    assert set(chains["long"]["season"]) == {2019, 2020, 2021, 2022}


def test_the_short_memory_is_the_test_that_we_already_had(chains, pairs):
    """The same answers as ratings.hide_and_guess, so we compare with the page of today."""
    before = ratings.hide_and_guess(chains["short"]).set_index(["driver_id", "teammate_id"])
    now = pairs.dropna(subset=["short"]).set_index(["driver_id", "teammate_id"])
    assert len(before) == len(now) == 4
    pd.testing.assert_series_equal(now["short"], before["guess"], check_names=False)
    pd.testing.assert_series_equal(now["real_gap"], before["real_gap"])


def test_old_duels_of_a_hidden_pair_do_not_help(chains, pairs):
    """a and b were also teammates in 2019. That must be hidden too."""
    fake = chains["long"].copy()
    fake.loc[(fake["driver_id"] == "a") & (fake["teammate_id"] == "b"), "gap"] += 5
    hidden = chains["short"].query("driver_id == 'a' and teammate_id == 'b'")
    real = pairs.query("driver_id == 'a' and teammate_id == 'b'")["long"].iloc[0]
    assert old_chain.guess_gap(fake, hidden) == pytest.approx(real)


def test_without_another_way_there_is_no_guess():
    seats = {2020: SEATS[2020], 2021: {"red": "ab"}, 2022: {"red": "ac", "blue": "bd"}}
    pairs = old_chain.guess_pairs(old_chain.make_chains(make_qualifying(seats)))
    assert pairs["short"].isna().all() and pairs["long"].notna().any()
    assert old_chain.fair_pairs(pairs).empty


def make_fair(short_off, long_off, pairs=21):
    dice = np.random.default_rng(3)
    real = dice.normal(0.2, 0.05, pairs)
    return old_chain.fair_pairs(pd.DataFrame({"real_gap": real, "short": real + short_off,
                                              "long": real + long_off}))


def test_the_verdict_needs_enough_pairs_and_a_clear_range():
    assert old_chain.verdict(make_fair(0.2, 0.1))["long_wins"]
    assert not old_chain.verdict(make_fair(0.1, 0.2))["long_wins"]
    assert not old_chain.verdict(make_fair(0.2, 0.1, pairs=13))["long_wins"]    # only 13 pairs
    mixed = np.where(np.arange(21) < 14, 0.19, 1.0)         # closer in 14, but 7 big mistakes
    result = old_chain.verdict(make_fair(0.2, mixed))
    assert result["closer"] == 14 and not result["long_wins"]


def test_marks_count_the_right_driver():
    marks = old_chain.marks(make_fair(-1.0, 0.1)).set_index("memory")
    assert marks.loc["short", "right_driver"] == 0 and marks.loc["long", "right_driver"] == 21
    assert marks.loc["long", "off"] == pytest.approx(0.1)
