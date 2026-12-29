"""Tests for the network with memory, with made-up races. They use the normal processor."""
import numpy as np
import pandas as pd
import pytest
import torch
from test_forecast import make_laps

from f1platform import memory
from f1platform.forecast import score_seconds


@pytest.fixture(scope="module")
def laps():
    return make_laps()


@pytest.fixture(scope="module")
def table(laps):
    return memory.make_story_table(laps)


def moment(table, lap, driver="d0", season=2024):
    chosen = (table["season"] == season) & (table["driver_id"] == driver)
    return table[chosen & (table["lap_number"] == lap)]


def test_a_story_has_the_laps_in_order(laps, table):
    now = moment(table, 25)                                     # d0 stops on lap 10
    times = laps[(laps["season"] == 2024) & (laps["driver_id"] == "d0")].set_index("lap_number")
    story = memory.read_stories(now)[0]
    expected = times.loc[16:25, "lap_seconds"] - now["average_3"].iloc[0]
    assert story[:, 0] == pytest.approx(expected.to_numpy(), abs=1e-4)


def test_laps_on_the_old_tyres_are_not_in_the_story(table):
    story = memory.read_stories(moment(table, 14))[0]           # laps 12, 13 and 14 are clean
    assert story[:, 2].tolist() == [0] * 7 + [1] * 3
    assert not story[:7].any()


def test_a_story_never_sees_the_future(laps, table):
    changed = laps.copy()
    later = (changed["season"] == 2024) & (changed["lap_number"] > 20)
    others = (changed["season"] == 2024) & (changed["lap_number"] == 20) & (
        changed["driver_id"] != "d0")
    changed.loc[later | others, "lap_seconds"] += 5
    after = moment(memory.make_story_table(changed), 20)
    assert np.array_equal(memory.read_stories(moment(table, 20)), memory.read_stories(after))


def test_the_network_can_remember_the_first_lap():
    """The answer is the oldest lap of the story. Without memory this is impossible."""
    dice = torch.Generator().manual_seed(0)
    story = torch.randn(2000, memory.STORY, 3, generator=dice)
    no_clues, answer = torch.zeros(2000, 1), story[:, 0, 0]
    network = memory.train_memory(story, no_clues, answer, epochs=40)
    with torch.no_grad():
        miss = (network(story, no_clues) - answer).abs().mean()
    assert miss < 0.3 * answer.abs().mean()


def test_the_method_gives_the_same_times_twice(table):
    past, exam = table[table["season"] < 2024], table[table["season"] == 2024]
    method = memory.memory_network(team=2, epochs=2, device="cpu")
    first, second = method(past, exam), method(past, exam)
    pd.testing.assert_series_equal(first, second)
    assert first.index.equals(exam.index)
    assert score_seconds(exam, first)["seconds_off"] < 1


def test_together_is_the_average():
    exam = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 6.0]})
    method = memory.together(lambda past, exam: exam["a"], lambda past, exam: exam["b"])
    assert method(None, exam).tolist() == [2.0, 4.0]
