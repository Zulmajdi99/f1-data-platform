"""Tests for the final exam of part 2. The seasons are made up, so they say nothing about 2026."""
import numpy as np
import pandas as pd
import pytest
from test_pit_stops import make_laps

from f1platform import race_engineer_exam as final


def answers(real, guess, model, rounds=None):
    rounds = rounds or list(range(1, len(real) + 1))
    return pd.DataFrame({"season": 2026, "round": rounds, "race_name": "Test",
                         "real": real, "guess": guess, "model": model})


@pytest.fixture(scope="module")
def laps():
    """Half of the drivers start on HARD, and tyres wear, so there is something to learn."""
    laps = make_laps(seasons=(2023, 2024, 2025, 2026))
    odd = laps["driver_id"].str[1:].astype(int) % 2 == 1
    laps.loc[odd, "compound"] = laps["compound"].map({"MEDIUM": "HARD", "HARD": "MEDIUM"})
    dice = np.random.default_rng(3)
    laps["lap_seconds"] += 0.05 * laps["tyre_age_laps"] + dice.normal(0, 0.3, len(laps))
    return laps


@pytest.fixture(scope="module")
def exam(laps):
    return final.open_exam(laps)


def test_only_2026_is_in_the_exam(exam):
    assert len(exam) == 7
    for table in exam.values():
        assert set(table["season"]) <= {2026}
        assert {"race_name", *final.ANSWERS} <= set(table.columns)


def test_the_predictions_do_not_change_when_2026_ends_differently(laps, exam):
    """Every lap of 2026 becomes slower. What we said BEFORE the races must stay the same."""
    fake = laps.copy()
    last = fake["season"] == 2026
    fake.loc[last, "lap_seconds"] *= np.linspace(1.0, 1.02, last.sum())
    changed = final.open_exam(fake)
    for question in ["tyre wear", "cost of a stop", "number of stops"]:
        pd.testing.assert_frame_equal(changed[question][["guess", "model"]],
                                      exam[question][["guess", "model"]])


def test_a_rehearsal_cannot_see_later_seasons(laps):
    with_2026 = final.open_exam(laps, season=2025)
    without = final.open_exam(laps[laps["season"] < 2026], season=2025)
    for question, table in with_2026.items():
        pd.testing.assert_frame_equal(table, without[question])


def test_the_misses():
    table = answers([1.0, 0.0], [0.5, 0.5], [0.9, 0.2])
    assert final.misses("tyre wear", table)["model"].tolist() == pytest.approx([0.1, 0.2])
    assert final.misses("undercut", table)["model"].tolist() == pytest.approx([0.01, 0.04])


def test_a_missing_answer_is_an_error():
    with pytest.raises(ValueError, match="missing"):
        final.misses("tyre wear", answers([1.0], [None], [1.0]))


def test_pass_draw_and_fail():
    zero, near, far = [0.0] * 6, [0.1, 0.2] * 3, [1.0, 1.2] * 3
    mixed = [0.1, 2.0] * 3
    table = final.marks({"good": answers(zero, far, near), "bad": answers(zero, near, far),
                         "unclear": answers(zero, far, mixed)})
    assert table["verdict"].tolist() == ["PASS", "FAIL", "DRAW"]
    assert table.loc["good", "better_by"] == pytest.approx(0.95)


def test_a_race_is_drawn_as_a_whole():
    """Many answers from one race are not many races."""
    low, high = final.redraw(pd.DataFrame({"total": [100.0, -1.0], "count": [100, 1]}))
    assert (low, high) == (-1.0, 1.0)


def test_the_replay_gets_a_percent(laps):
    races, total = final.replay_exam(laps)
    assert races["season"].eq(2026).all()
    assert 0 <= total["low"] <= total["percent"] <= total["high"] <= 100
