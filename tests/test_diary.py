"""Tests for the prediction diary: nobody may change it, and nobody may write too late."""
import json
from datetime import UTC, datetime

import pandas as pd
import pytest
from test_forecast_page import make_small_forecast
from test_simulator import RULES, make_season

from f1platform import (
    cli,
    diary,
    driver_car,
    forecast_page,
    silver,
    simulator,
    teammates,
    title_fight,
)

DEADLINE = "2027-04-11T05:00:00+00:00"
EARLY, LATE = datetime(2027, 4, 6, tzinfo=UTC), datetime(2027, 4, 11, 6, tzinfo=UTC)


@pytest.fixture
def path(tmp_path):
    path = tmp_path / "diary" / "2027.jsonl"
    for after in (3, 4, 5):
        diary.add(path, {"after_round": after, "title": {"é": 0.5}}, DEADLINE, EARLY)
    return path


def test_every_page_follows_the_page_before(path):
    pages = diary.read(path)
    assert [page["page"] for page in pages] == [1, 2, 3]
    assert pages[1]["before"] == pages[0]["fingerprint"]
    assert diary.check_chain(pages) == []


def test_windows_line_endings_do_not_break_it(path):
    path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
    assert diary.check_chain(diary.read(path)) == []


def test_a_cheater_is_found(path):
    pages = diary.read(path)
    pages[1]["title"]["é"] = 0.9
    assert diary.check_chain(pages) == ["Page 2 was changed after it was written"]
    pages[1]["fingerprint"] = diary.fingerprint(pages[1])       # a smart cheater
    assert diary.check_chain(pages) == ["Page 3 does not follow the page before it"]
    path.write_text("\n".join(json.dumps(page) for page in pages), "utf-8")
    with pytest.raises(ValueError, match="damaged"):
        diary.add(path, {"after_round": 6}, DEADLINE, EARLY)


def test_too_late_or_twice_is_refused(path):
    with pytest.raises(ValueError, match="Too late"):
        diary.add(path, {"after_round": 6}, DEADLINE, LATE)
    with pytest.raises(ValueError, match="already a page after round 5"):
        diary.add(path, {"after_round": 5}, DEADLINE, EARLY)
    assert len(diary.read(path)) == 3


def test_page_1_has_the_forecast_and_the_bets():
    page = diary.first_page(make_small_forecast()["next_chances"])
    assert page["title"]["drivers"]["max_verstappen"] == 0.396
    assert page["simple_title"]["teams"]["mercedes"] == 0.8
    assert page["bets"]["Dee"]["verstappen_wins"] == 12


def test_a_page_never_uses_a_later_race():
    points, results = make_season()
    one = diary.round_page(points, results, RULES, 3, throws=100)
    points.loc[points["round"] > 3, ["place", "points"]] = [1.0, 99.0]
    results.loc[results["round"] > 3, "position"] = 1
    assert diary.round_page(points, results, RULES, 3, throws=100) == one
    assert sum(one["title"]["drivers"].values()) == pytest.approx(1, abs=0.01)
    assert len(one["simple_title"]["drivers"]) == 1
    assert sum(one["simple_podium"].values()) == pytest.approx(3, abs=0.01)
    with pytest.raises(ValueError, match="needs 3 races"):
        diary.round_page(points, results, RULES, 2)


def test_the_miss_by_hand():
    assert diary.miss({"a": 0.5, "b": 0.5}, {"a"}) == 0.5
    assert diary.miss({"a": 1.0}, {"b"}) == 2                       # b is not on the page


def test_the_score_waits_for_the_race():
    results = pd.DataFrame({"round": [4, 4, 4, 4], "driver_id": list("abcd"),
                            "position": [1, 2, 3, 4]})
    title = {"drivers": {"a": 0.5, "b": 0.5}}
    pages = [{"page": number, "after_round": after, "podium": {"a": 1.0, "b": 1.0, "d": 1.0},
              "simple_podium": {"d": 1.0}, "title": title, "simple_title": {"drivers": {"b": 1.0}}}
             for number, after in [(1, 3), (2, 4)]]
    scores = diary.score(pages, results)
    assert scores["podium"].tolist()[0] == 2 and scores["simple_podium"].tolist()[0] == 4
    assert scores.loc[1, "podium":"simple_title"].isna().all()       # race 5 did not happen yet
    assert diary.score(pages, results, {"drivers": "a"})["title"].tolist() == [0.5, 0.5]
    assert diary.verdict(scores)["better_by"] == 2


def test_the_rehearsal(tmp_path):
    parts = [make_season(season, seed=season) for season in (2024, 2025)]
    points, results = (pd.concat(one, ignore_index=True) for one in zip(*parts, strict=True))
    races = pd.DataFrame({"round": range(1, 7), "race_start_utc":
                          pd.date_range("2025-03-01 15:00", periods=6, freq="7D", tz="UTC")})
    pages = diary.rehearse(points, results, races, 2025, tmp_path, throws=50)
    assert [page["after_round"] for page in pages] == [3, 4, 5]
    assert diary.check_chain(pages) == []


def test_the_races_that_still_come():
    points, _ = make_season(2027, rounds=4, sprints=())
    full = diary.with_calendar(points, pd.DataFrame({"round": range(1, 24)}))  # one was cancelled
    left = simulator.what_is_left(full, 4)
    assert left["round"].max() == 23 and (left["event"] == "grand prix").sum() == 19


def test_the_command(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(diary, "FOLDER", tmp_path / "diary")
    monkeypatch.setattr(forecast_page, "FOLDER", tmp_path)
    monkeypatch.setattr(diary, "FIRST_DAY", "2999-01-01T00:00:00+00:00")
    assert cli.main(["diary"]) == 1                                 # no forecast yet
    driver_car.save_tables(make_small_forecast(), tmp_path)
    assert cli.main(["diary"]) == 0
    assert cli.main(["diary", "--check"]) == 0
    assert "nobody changed them" in capsys.readouterr().out
    book = diary.book()
    book.write_text(book.read_text("utf-8").replace("0.396", "0.9"), "utf-8")
    assert cli.main(["diary", "--check"]) == 1


def test_the_results_are_saved_even_when_it_is_too_early_for_a_page(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(diary, "FOLDER", tmp_path)
    diary.add(diary.book(), {"after_round": 0}, DEADLINE, EARLY)
    before = diary.book().read_bytes()
    points, results = make_season(2027, rounds=2)
    monkeypatch.setattr(title_fight, "load_points", lambda seasons: points)
    monkeypatch.setattr(teammates, "load_results", lambda seasons: results)
    monkeypatch.setattr(simulator, "learn_rules", lambda *tables: RULES)
    monkeypatch.setattr(silver, "read_silver", lambda *names: pd.DataFrame({"round": range(1, 25)}))
    assert cli.main(["diary"]) == 1
    assert "No new page: The simulator needs 3 races" in "".join(capsys.readouterr())
    assert diary.read_results(diary.results_path())["races"].eq(24).all()
    assert diary.book().read_bytes() == before
