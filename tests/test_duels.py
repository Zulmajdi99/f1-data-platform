"""Tests for undercut and overcut. In the made-up races we know exactly who wins what."""
import numpy as np
import pytest
from test_pit_stops import make_laps
from test_strategy import make_circuit

from f1platform import duels, look


def hat(*luck):
    return duels.Duels({laps: np.array(luck or [0.0]) for laps in range(1, duels.MOST_LAPS + 1)})


def test_the_tyre_gain_is_right():
    circuit = make_circuit(wear=0.1)
    # 2 laps: old mediums of 20 and 21 laps against new mediums of 0 and 1 lap = 2.0 + 2.0 s.
    # Then the second car has new tyres too, and the tyres of the first car are 2 laps old.
    gain = duels.tyre_gain(circuit, "MEDIUM", 20, "MEDIUM", "MEDIUM", 2)
    assert gain == pytest.approx(4.0 - 0.2)


def test_pairs_in_made_up_races():
    """Every stop costs the same and tyres do not wear, so nobody wins anything."""
    pairs = duels.find_pairs(make_laps(seasons=(2024,)))
    assert pairs["laps_between"].between(1, 6).all()
    assert pairs["fair_gain"].to_numpy() == pytest.approx(0, abs=0.01)
    one = pairs[(pairs["driver_id_first"] == "d0") & (pairs["driver_id_second"] == "d1")].iloc[0]
    assert one["lap_number_first"] == 12
    assert one["old_age"] == 12                     # d1 is on lap 13, on tyres of 12 laps
    assert one["gap"] == pytest.approx(-0.2 * 11)   # d0 is 0.2 s faster on every lap


def test_a_faster_second_car_changes_the_gain():
    laps = make_laps(seasons=(2024,))
    in_between = (laps["driver_id"] == "d1") & (laps["lap_number"] == 13)
    laps.loc[in_between, "lap_seconds"] += 2.0      # d1 is slow on its last lap on old tyres
    pairs = duels.find_pairs(laps).set_index(["driver_id_first", "driver_id_second"])
    assert pairs.loc[("d0", "d1"), "fair_gain"] == pytest.approx(2.0, abs=0.01)


def test_no_duels_behind_the_safety_car():
    pairs = duels.find_pairs(make_laps(seasons=(2024,), safety_car=(15,)))
    first, last = pairs["lap_number_first"], pairs["lap_number_first"] + pairs["laps_between"] + 1
    assert not ((first <= 15) & (last >= 15)).any()


def test_the_chances_make_sense():
    circuit, luck = make_circuit(wear=0.1), hat(-2.0, -1.0, 0.0, 1.0, 2.0)
    close = duels.compare_moves(circuit, luck, 0.5, "MEDIUM", 20, "HARD", 1)
    far = duels.compare_moves(circuit, luck, 5.0, "MEDIUM", 20, "HARD", 1)
    assert close.loc["undercut", "chance"] > far.loc["undercut", "chance"]
    assert close.loc["undercut", "chance"] > close.loc["overcut", "chance"]
    assert close.loc["undercut", "seconds_won"] == -close.loc["overcut", "seconds_won"]
    # with no gap, one of the two cars must be in front
    level = duels.compare_moves(circuit, luck, 0.0, "MEDIUM", 20, "HARD", 1)
    assert level["chance"].sum() == pytest.approx(1)


def test_the_exam_uses_earlier_seasons_only(monkeypatch):
    laps = make_laps(seasons=(2022, 2023, 2024))
    seen = []
    real_learn = duels.learn
    monkeypatch.setattr(duels, "learn", lambda past: seen.append(past["season"].max())
                        or real_learn(past))
    exam = duels.practise_duels(laps, seasons=(2024,))
    assert seen == [2023]
    assert exam["chance"].between(0, 1).all()


@pytest.mark.parametrize("move", ["undercut", "overcut"])
@pytest.mark.parametrize("gap_after", [-1.0, 1.0])
def test_the_picture_tells_the_right_story(move, gap_after):
    picture = look.duel_picture(move, gap_after, 2)
    first = "YOU STOP" if move == "undercut" else "THE RIVAL STOPS"
    assert f"{first} FIRST" in picture
    assert "2 LAPS LATER" in picture
    assert "overflow: hidden" in picture           # no scroll bar next to the drawing


def test_text_in_a_card_can_never_become_html():
    assert "<script>" not in look.card("<script>", "", {"a": "<b>"}, "red", 0.5)
