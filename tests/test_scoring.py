"""Tests for the scores. Small made-up races, so every answer can be checked by hand."""
import pandas as pd
import pytest

from f1platform import scoring


def race(finish, season=2024, round_=1):
    """One race where driver a starts 1st, b 2nd, c 3rd ... finish = their finishing places."""
    return pd.DataFrame({
        "season": season, "round": round_, "driver_id": list("abcde")[:len(finish)],
        "grid": [float(place) for place in range(1, len(finish) + 1)],
        "finish_position": finish, "podium": [place <= 3 for place in finish]})


def test_practice_exams_only_learn_from_earlier_seasons():
    table = pd.concat([race([1, 2, 3, 4, 5], season) for season in range(2021, 2027)])
    exams = list(scoring.practice_exams(table))
    assert [season for season, _, _ in exams] == [2023, 2024, 2025]
    for season, past, exam in exams:
        assert past["season"].max() == season - 1
        assert set(exam["season"]) == {season}


def test_the_final_exam_stays_locked():
    table = pd.concat([race([1, 2, 3, 4, 5], season) for season in range(2021, 2027)])
    for _, past, exam in scoring.practice_exams(table):
        assert scoring.FINAL_SEASON not in set(past["season"]) | set(exam["season"])


def test_pick_the_three_highest_chances_in_every_race():
    exam = pd.concat([race([1, 2, 3, 4, 5]), race([1, 2, 3, 4, 5], round_=2)], ignore_index=True)
    chance = pd.Series([0.1, 0.9, 0.8, 0.7, 0.0, 0.9, 0.0, 0.8, 0.0, 0.7])
    picked = scoring.pick_podium(exam, chance)
    assert exam[picked]["driver_id"].tolist() == ["b", "c", "d", "a", "c", "e"]


def test_score_podium_by_hand():
    exam = race([1, 4, 2, 3, 5])                       # a, c and d get the podium
    result = scoring.score_podium(exam, pd.Series([1.0, 0.5, 0.5, 0.0, 0.0]))   # picks a, b, c
    assert (result["right"], result["picks"]) == (2, 3)
    assert result["percent"] == pytest.approx(66.67, abs=0.01)
    assert result["miss"] == pytest.approx((0 + 0.25 + 0.25 + 1 + 0) / 5)


def test_score_finish_by_hand():
    exam = race([2, 1, 3, 5, 4])                       # four drivers are one place wrong
    assert scoring.score_finish(exam, exam["grid"]) == {"places_off": pytest.approx(0.8)}


def test_chance_by_learns_only_from_the_past():
    past = pd.concat([race([1, 2, 3, 4, 5]), race([1, 4, 2, 3, 5], round_=2)])
    chance = scoring.chance_by("grid")(past, race([5, 4, 3, 2, 1], season=2025))
    assert chance.tolist() == [1.0, 0.5, 1.0, 0.5, 0.0]


def test_chance_by_with_an_unknown_and_an_empty_clue():
    past, exam = race([1, 2, 3, 4, 5]), race([1, 2, 3, 4, 5], season=2025)
    exam["grid"] = [1.0, 22.0, None, 4.0, 5.0]
    chance = scoring.chance_by("grid")(past, exam)
    assert chance.tolist() == [1.0, 0.0, 0.6, 0.0, 0.0]        # never seen: 0, empty: average


def test_scoreboard_has_one_row_per_method_per_exam():
    table = pd.concat([race([1, 2, 3, 4, 5], season) for season in range(2021, 2027)],
                      ignore_index=True)
    board = scoring.scoreboard(table, {"start": scoring.finish_as_you_start,
                                       "middle": scoring.finish_in_the_middle}, scoring.score_finish)
    assert len(board) == 6
    assert board.groupby("method")["places_off"].mean().round(2).to_dict() == {"start": 0.0, "middle": 1.2}
