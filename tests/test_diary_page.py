"""Tests for the "Prediction diary" tab: the seal, the bets, the results file and the score."""
import pandas as pd
import pytest

from f1platform import badges, diary, diary_page, look

BETS = {"Dee": {"drivers": "max_verstappen", "teams": "mercedes", "verstappen_wins": 1,
                "bahrain": "max_verstappen"},
        "Claude": {"drivers": "antonelli", "teams": "mercedes", "verstappen_wins": 2,
                   "bahrain": "antonelli"}}
TITLE = {"drivers": {"antonelli": 0.6, "max_verstappen": 0.4}, "teams": {"mercedes": 1.0}}
DRIVERS = [("max_verstappen", "red_bull"), ("antonelli", "mercedes"), ("norris", "mclaren"),
           ("russell", "mercedes")]


def make_results(rounds, calendar=2):
    """In every Grand Prix the order is the order of DRIVERS. Round 1 also has a sprint."""
    rows = [(2027, number, "grand prix", driver, team, place, 30 - 5 * place)
            for number in range(1, rounds + 1)
            for place, (driver, team) in enumerate(DRIVERS, start=1)]
    rows.append((2027, 1, "sprint", "antonelli", "mercedes", 1, 8))
    table = pd.DataFrame(rows, columns=["season", "round", "event", "driver_id", "constructor_id",
                                        "place", "points"])
    return table.assign(races=calendar)


@pytest.fixture
def pages(tmp_path):
    path = tmp_path / "2027.jsonl"
    diary.add(path, {"after_round": 0, "title": TITLE, "simple_title": TITLE, "bets": BETS},
              "2999-01-01T00:00:00+00:00")
    diary.add(path, {"after_round": 1, "title": TITLE, "simple_title": TITLE,
                     "podium": {"max_verstappen": 1.0, "antonelli": 1.0, "norris": 0.5},
                     "simple_podium": {"russell": 1.0}}, "2999-01-01T00:00:00+00:00")
    return diary.read(path)


def test_the_seal_is_green_or_broken(pages):
    assert "Page 1 is sealed" in diary_page.seal(pages[:1])
    assert "All 2 pages are sealed" in diary_page.seal(pages)
    pages[0]["bets"]["Dee"]["verstappen_wins"] = 24
    assert "The seal is broken" in diary_page.seal(pages)


def test_before_the_first_race_there_is_no_news(pages):
    shown = diary_page.bet_cards(pages[0], None, diary_page.teams_now(None))
    assert "Max Verstappen" in shown and "Antonelli 60%" in shown
    assert "right" not in shown and "wrong" not in shown and "so far" not in shown


def test_the_news_during_the_season(pages):
    results = make_results(1)
    shown = diary_page.bet_cards(pages[0], results, diary_page.teams_now(results))
    assert shown.count("</span> right") == 1 and shown.count("</span> wrong") == 1         # only Bahrain
    assert shown.count("1 so far") == 2
    # Antonelli has 20 + 8 points and leads, Verstappen has 25
    assert shown.count("does not lead now") == 1


def test_the_verdict_at_the_end(pages):
    results = make_results(2)
    first, over = diary_page.leaders(results)
    assert over and first == {"drivers": "max_verstappen", "teams": "mercedes"}
    shown = diary_page.bet_cards(pages[0], results, {})
    # Dee: driver, team, Bahrain. Claude: team, two wins. Computer: team.
    assert shown.count("</span> right") == 6 and shown.count("</span> wrong") == 4


def test_a_driver_who_changes_team_gets_the_new_colour():
    results = make_results(2)
    results.loc[(results["round"] == 2) & (results["driver_id"] == "norris"),
                "constructor_id"] = "ferrari"
    assert diary_page.teams_now(results)["norris"] == "ferrari"
    assert diary_page.teams_now(None)["norris"] == "mclaren"


def test_the_score_waits_for_the_race(pages):
    assert diary_page.score_table(pages, None).empty
    assert diary_page.score_table(pages, make_results(1)).empty
    scores = diary_page.score_table(pages, make_results(2))
    assert scores.to_dict("records") == [
        {"Round": 2, "Our miss": 0.25, "Simple rule": 4.0, "Better?": badges.mark(True)}]


def test_the_two_lists_of_a_page(pages):
    assert list(diary_page.chances(pages[0], {})) == ["Drivers' champion", "Teams' champion"]
    assert "On the podium in round 2" in diary_page.chances(pages[1], {})
    assert diary_page.page_name(pages[1]) == "Page 2, after round 1"


def test_the_results_file_comes_back_the_same(tmp_path):
    points = make_results(1).drop(columns="races")
    path = diary.results_path(folder=tmp_path)
    assert diary.read_results(path) is None
    diary.save_results(points, pd.DataFrame({"round": [1, 2]}), path)
    pd.testing.assert_frame_equal(diary.read_results(path), make_results(1))


def test_the_flag_is_chequered_and_fades_to_the_left():
    flag = look.chequered_flag(columns=4, rows=2)
    colours = [part.split('"')[0] for part in flag.split('fill="')[1:]]
    fades = [float(part.split('"')[0]) for part in flag.split('opacity="')[1:]]
    assert len(colours) == 8 and colours[0] != colours[1] and colours[0] != colours[2]
    assert fades == sorted(fades) and fades[0] < 0.1
