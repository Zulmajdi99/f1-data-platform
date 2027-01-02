"""Tests for "Results & history": the download, the small tables, and every tab."""
from datetime import date

import pandas as pd
import pytest

from f1platform import (
    badges,
    cli,
    diary,
    driver_car,
    flags,
    look,
    season_forecast,
    seasons_page,
    track_history,
)
from f1platform.silver import write_silver

DRIVERS = {"a": ("Ann", "A", "Dutch"), "b": ("Bob", "B", "British"), "c": ("Cat", "C", "Rhodesian")}
TEAM = {"a": "red_bull", "b": "mercedes", "c": "mercedes"}


def api_race(season, round_, drivers, track="sepang"):
    """One race as Jolpica writes it. Two drivers = they shared one car."""
    return {"season": str(season), "round": str(round_), "raceName": "Malaysian Grand Prix",
            "date": f"{season}-04-01",
            "Circuit": {"circuitId": track, "circuitName": "The Circuit",
                        "Location": {"locality": "Here", "country": "Malaysia"}},
            "Results": [{"laps": "56", "Driver": api_driver(one),
                         "Constructor": {"constructorId": TEAM[one], "name": TEAM[one].title()}}
                        for one in drivers]}


def api_driver(one):
    given, family, nationality = DRIVERS[one]
    return {"driverId": one, "givenName": given, "familyName": family, "nationality": nationality}


class FakeClient:
    """Three races at Sepang, and the champions. It counts the questions."""
    races = {"1": [api_race(1951, 1, "ab"), api_race(2001, 1, "a"), api_race(2026, 1, "b")],
             "2": [api_race(1951, 1, "c"), api_race(2001, 1, "b"), api_race(2026, 1, "a")],
             "3": [api_race(2001, 1, "c")]}

    def __init__(self):
        self.asked = []

    def get_json(self, path, params):
        self.asked.append(path)
        answer = {"total": "1", "limit": "100"}
        if path.startswith("results"):
            answer["RaceTable"] = {"Races": self.races[path[8]]}
        else:
            season, kind, _ = path.split("/")
            best = {"points": "9", "wins": "1"}
            team = {"constructorId": "mercedes", "name": "Mercedes", "nationality": "German"}
            best |= ({"Driver": api_driver("b"), "Constructors": [team]} if "driver" in kind
                     else {"Constructor": team})
            name = "DriverStandings" if "driver" in kind else "ConstructorStandings"
            answer["StandingsTable"] = {"StandingsLists": [{"season": season, name: [best]}]}
        return {"MRData": answer}


def make_silver(root, season=2026):
    """Race 1 (b wins, c starts from the pit lane and stops) with a sprint, and race 2 to come."""
    rows = [("b", 2, 1, "1", "Finished", 56, 5_000_000, 25), ("a", 1, 2, "2", "Finished", 56, 5_002_500, 18),
            ("c", 0, 3, "R", "Engine", 10, None, 0)]
    results = pd.DataFrame([{
        "season": season, "round": 1, "driver_id": driver, "constructor_id": TEAM[driver],
        "car_number": 7, "grid": grid, "position": place, "position_text": text, "status": status,
        "laps": laps, "race_time_ms": time, "points": float(points)}
        for driver, grid, place, text, status, laps, time, points in rows])
    results = results.astype({"race_time_ms": "Int64", "position": "Int64", "grid": "Int64"})
    sprint = results.head(2).assign(points=[1.0, 8.0], position=[2, 1], position_text=["2", "1"])
    races = pd.DataFrame({"season": season, "round": [1, 2], "circuit_id": ["sepang", "monza"],
                          "race_name": ["Malaysian Grand Prix", "Italian Grand Prix"],
                          "race_date_local": pd.to_datetime([f"{season}-04-01", f"{season}-09-06"])})
    qualifying = pd.DataFrame({
        "season": season, "round": 1, "driver_id": ["a", "b", "c"], "position": [1, 2, 3],
        "constructor_id": [TEAM[one] for one in "abc"], "q1_seconds": [90.0, 91.0, None],
        "q2_seconds": [88.0, 88.25, None], "q3_seconds": [87.0, None, None]})
    people = pd.DataFrame([{"driver_id": one, "given_name": given, "family_name": family,
                            "nationality": nationality, "date_of_birth": pd.Timestamp("2000-01-01")}
                           for one, (given, family, nationality) in
                           {**DRIVERS, "test": ("Only", "Friday", "Thai")}.items()])
    for name, table in {"results": results, "sprint": sprint, "races": races, "drivers": people,
                        "qualifying": qualifying}.items():
        write_silver(table, "jolpica", name, {"season": season}, root)


@pytest.fixture
def tables(tmp_path):
    client = FakeClient()
    track_history.download(client, tmp_path / "history", until=1959)
    make_silver(tmp_path / "silver")
    return seasons_page.make_tables(tmp_path / "history", tmp_path / "silver")


# ---------- The download ----------


def test_the_champions_are_only_asked_once(tmp_path):
    client = FakeClient()
    track_history.download(client, tmp_path, until=1959)
    assert len(client.asked) == 3 + 10 + 2             # 3 places, 10 drivers, teams since 1958
    client.asked.clear()
    track_history.download(client, tmp_path, until=1960)
    assert client.asked == [f"results/{place}.json" for place in (1, 2, 3)] + [
        "1960/driverstandings/1.json", "1960/constructorstandings/1.json"]


def test_a_season_that_is_running_has_no_champion_yet():
    assert track_history.last_season(date(2027, 12, 31)) == 2026


def test_without_champions_it_says_so(tmp_path):
    with pytest.raises(FileNotFoundError):
        track_history.read_champions(tmp_path)


# ---------- The tables ----------


def test_only_real_places_count_and_no_friday_drivers(tables):
    results = tables["season_results"].query("event == 'grand prix'").set_index("driver_id")
    assert results["place"]["b"] == 1 and pd.isna(results["place"]["c"])
    assert "test" not in set(tables["season_drivers"]["driver_id"])
    assert sorted(tables) == sorted(seasons_page.TABLES)


def test_the_standing_counts_the_sprint_points_but_not_the_sprint_wins(tables):
    table = seasons_page.standing(tables, 2026, "drivers").set_index("id")
    assert table["total"].to_dict() == {"a": 26, "b": 26, "c": 0}
    assert table["rank"].to_dict() == {"b": 1, "a": 2, "c": 3}           # same points: wins decide
    assert table["wins"].to_dict() == {"b": 1, "a": 0, "c": 0}
    shown = seasons_page.standing_html(tables, 2026, "drivers", {"a": 0.5})
    assert "+0.50%" in shown and "Without the car" in shown
    assert "Without the car" not in seasons_page.standing_html(tables, 2026, "teams")


def test_a_penalty_takes_points_from_the_team_only(tables, monkeypatch):
    monkeypatch.setattr(seasons_page, "PENALTIES", {(2026, "mercedes"): 15})
    teams = seasons_page.standing(tables, 2026, "teams").set_index("id")
    assert teams["total"].to_dict() == {"red_bull": 26, "mercedes": 11}
    assert teams["rank"].to_dict() == {"red_bull": 1, "mercedes": 2} and teams["behind"]["mercedes"] == 15
    assert seasons_page.standing(tables, 2026, "drivers")["total"].max() == 26


def test_the_old_seasons_come_from_the_history_folder(tmp_path):
    track_history.download(FakeClient(), tmp_path / "history", until=1959)
    make_silver(tmp_path / "history" / "silver", 2012)
    make_silver(tmp_path / "silver")
    tables = seasons_page.make_tables(tmp_path / "history", tmp_path / "silver")
    assert sorted(tables["season_results"]["season"].unique()) == [2012, 2026]
    assert len(tables["season_drivers"]) == 3                     # everybody once
    profile = seasons_page.by_season(tables, "drivers", "a")
    assert profile.index("2026") < profile.index("2012")


def test_the_result_of_a_race(tables):
    shown = seasons_page.race_result(tables, 2026, 1, "grand prix")
    assert "1:23:20.000" in shown and "+2.500" in shown and "Engine" in shown
    assert '<span class="up">+1</span>' in shown and '<span class="down">-1</span>' in shown
    assert "Pit lane" in shown and 'class="soft"' in shown


def test_qualifying_compares_inside_the_last_part(tables):
    shown = seasons_page.qualifying_result(tables, 2026, 1)
    assert "1:27.000" in shown and "+0.250" in shown and shown.count("No time") == 1
    assert "+1.000" not in shown                                  # b is compared in Q2, not in Q1


def test_a_qualifying_without_any_time_says_nothing_wrong(tables):
    assert seasons_page.has_times(tables, 2026, 1)
    tables["season_qualifying"][seasons_page.PARTS] = float("nan")
    assert not seasons_page.has_times(tables, 2026, 1)
    assert "No time" not in seasons_page.qualifying_result(tables, 2026, 1)


def test_a_lap_time_never_has_60_seconds():
    assert seasons_page.lap_clock(59.9999) == "1:00.000"
    assert seasons_page.lap_clock(82.67) == "1:22.670" and seasons_page.lap_clock(None) == ""


def test_cars_that_are_laps_behind():
    winner = pd.Series({"laps": 56, "race_time_ms": 1})
    car = pd.Series({"place": 9, "laps": 55, "race_time_ms": 1, "status": "Lapped"})
    assert seasons_page.behind(car, winner) == "+1 lap"
    assert seasons_page.behind(car.replace(55, 54), winner) == "+2 laps"


def test_a_race_to_come_has_no_winner_yet(tables):
    shown = seasons_page.race_list(tables, 2026)
    assert shown.count("<tr") == 3 and "Italian" in shown and shown.count("1:23:20.000") == 1


def test_the_career_counts_since_1950(tables):
    drivers = seasons_page.career(tables, "drivers")
    assert drivers.loc["b"].to_dict() == {"wins": 2, "podiums": 3, "titles": 10}
    assert seasons_page.numbers(tables, "drivers", "new") == {"wins": 0, "podiums": 0, "titles": 0}
    assert seasons_page.numbers(tables, "teams", "mercedes")["titles"] == 2


def test_a_third_driver_stands_at_the_end(tables):
    extra = tables["season_results"].query("driver_id == 'b' and season == 2026").head(1)
    tables["season_results"] = pd.concat([tables["season_results"], extra.assign(
        driver_id="old", event="sprint", points=0.0, place=19, position=19)], ignore_index=True)
    tables["season_drivers"] = pd.concat([tables["season_drivers"], tables["season_drivers"].query(
        "driver_id == 'b'").assign(driver_id="old", name="Old O")], ignore_index=True)
    cards = seasons_page.driver_cards(tables, 2026)
    assert cards.index("Cat C") < cards.index("Also drove this season") < cards.index("Old O")


def test_the_team_card_counts_the_races_of_the_others(tables):
    extra = tables["season_results"].query("driver_id == 'a' and event == 'grand prix' and season == 2026")
    more = [extra.assign(constructor_id="mercedes", driver_id="c", round=2), extra.assign(
        constructor_id="mercedes", round=3), extra.assign(constructor_id="mercedes", driver_id="b", round=2)]
    tables["season_results"] = pd.concat([tables["season_results"], *more], ignore_index=True)
    assert "Also: A (1 race)" in seasons_page.team_cards(tables, 2026)


def test_every_click_goes_somewhere(tables):
    html = "".join([seasons_page.race_result(tables, 2026, 1, "grand prix"),
                    seasons_page.qualifying_result(tables, 2026, 1),
                    seasons_page.standing_html(tables, 2026, "teams"),
                    seasons_page.winners_html(tables, "sepang"),
                    seasons_page.schedule_html(tables, [])])
    for where in ("drivers:a", "teams:mercedes", "race:2026:1", "track:sepang"):
        assert (f'data-go="{where}"' in html) == (where != "track:sepang")    # not in the calendar of 2027
    assert "race:1951" not in html                                           # we only have its podium


def test_the_cards_and_the_profiles(tables):
    cards = seasons_page.driver_cards(tables, 2026)
    assert f"--team:{badges.colour('mercedes')}" in cards
    assert cards.count('class="small') == 3 and cards.count('class="group') == 2
    assert cards.index("Bob B") < cards.index("Cat C") and ".0<" not in cards    # place 1, not 1.0
    assert cards.count('class="number"') == 3 and "Number " not in cards
    tables["season_results"]["car_number"] = None                 # not known? Then no number at all
    assert 'class="number"' not in seasons_page.driver_cards(tables, 2026)
    teams = seasons_page.team_cards(tables, 2026)
    assert teams.index("Bob B") < teams.index("Cat C") and 'data-go="teams:mercedes"' in teams
    assert "2026" in seasons_page.by_season(tables, "drivers", "a")
    profile = seasons_page.by_season(tables, "teams", "red_bull")
    assert flags.people_flag("Dutch") in profile
    assert "Ann A" in profile and '<td class="right">2</td>' in profile       # second, not 2.0


# ---------- The old seasons ----------


@pytest.fixture
def old_tables(tables):
    """1957: a and b share the winning car. Only the best results count, and c is taken off the list."""
    now = tables["season_results"].query("event == 'grand prix'")
    old = now.assign(season=1957, place=[1.0, 1.0, None], points=[4.0, 4.0, 3.0], grid=[1, 1, 0])
    tables["season_results"] = pd.concat([old, tables["season_results"]], ignore_index=True)
    tables["season_races"] = pd.concat([tables["season_races"].head(1).assign(season=1957),
                                        tables["season_races"]], ignore_index=True)
    tables["season_standings"] = pd.DataFrame({
        "season": 1957, "who": "drivers", "id": ["b", "a", "c"], "place": [1, 2, None],
        "place_text": ["1", "2", "D"], "points": [4.0, 2.0, 3.0], "wins": [1, 1, 0]})
    return tables


def test_an_old_season_shows_the_official_list(old_tables):
    table = seasons_page.standing(old_tables, 1957, "drivers").set_index("id")
    assert table.index.tolist() == ["b", "a", "c"]
    assert table["total"].tolist() == [4, 2, 3] and table["earned"].tolist() == [4, 4, 3]
    shown = seasons_page.standing_html(old_tables, 1957, "drivers")
    assert "All points" in shown and "Disqualified" in shown
    assert "All points" not in seasons_page.standing_html(old_tables, 2026, "drivers")


def test_before_1958_the_teams_have_no_points(old_tables):
    table = seasons_page.standing(old_tables, 1957, "teams")
    assert table["total"].isna().all() and table["rank"].isna().all()
    assert "nan" not in seasons_page.standing_html(old_tables, 1957, "teams")
    assert "nan" not in seasons_page.team_cards(old_tables, 1957)
    assert "since 1958" in seasons_page.points_rule(1957, "teams")


def test_a_shared_car_is_one_win_for_its_team():
    shared = pd.DataFrame({"event": "grand prix", "round": 1, "place": [1, 1, 3], "position_text": "1",
                           "driver_id": ["a", "b", "b"], "constructor_id": "ferrari"})
    team = seasons_page.count_places(shared, "constructor_id").loc["ferrari"]
    assert (team["wins"], team["podiums"]) == (1, 2)
    people = seasons_page.count_places(shared, "driver_id")
    assert people["wins"].tolist() == [1, 1] and people["podiums"].tolist() == [1, 2]


def test_an_old_race_has_two_winners_and_no_qualifying(old_tables):
    shown = seasons_page.race_list(old_tables, 1957)
    assert "Started first" in shown and "First in qualifying" not in shown
    assert " / " in shown                                         # two winners in one car
    assert "First in qualifying" in seasons_page.race_list(old_tables, 2026)
    words = seasons_page.old_words(old_tables, 1957, 1)
    assert "shared one car" in words and "no qualifying" in words
    assert seasons_page.old_words(old_tables, 2026, 1) == ""
    assert "Pit lane" not in seasons_page.race_result(old_tables, 1957, 1, "grand prix")


@pytest.mark.parametrize(("season", "q2", "heads", "gap"), [
    (1999, [None, None], ["Time"], "+1.000"),                     # one time
    (2005, [90.0, 91.5], ["Q1", "Q2"], "+2.500")])                # two laps, added up
def test_qualifying_before_it_had_three_parts(tables, season, q2, heads, gap):
    tables["season_qualifying"] = pd.DataFrame({
        "season": season, "round": 1, "driver_id": ["a", "b"], "constructor_id": "mercedes",
        "position": [1, 2], "q1_seconds": [90.0, 91.0], "q2_seconds": q2, "q3_seconds": None}
        ).astype({"q2_seconds": "float64", "q3_seconds": "float64"})
    shown = seasons_page.qualifying_result(tables, season, 1)
    assert gap in shown and all(f">{head}</th>" in shown for head in heads) and "Q3" not in shown


def test_the_teams_of_today_stand_on_top(old_tables):
    results = old_tables["season_results"]
    results.loc[results["season"] == 1957, "constructor_id"] = "alta"
    label = {"alta": "Alta", "red_bull": "Red Bull", "mercedes": "Mercedes"}
    assert seasons_page.now_first(old_tables, "teams", label) == [
        "mercedes", "red_bull", seasons_page.BARRIER, "alta"]
    del label["alta"]                                             # nobody below it? Then no barrier
    assert seasons_page.now_first(old_tables, "teams", label) == ["mercedes", "red_bull"]


def test_old_teams_have_good_names_and_badges():
    assert driver_car.team_name("cooper-climax") == "Cooper-Climax"
    assert driver_car.team_name("mclaren-brm") == "McLaren-BRM"
    assert badges.colour("cooper-climax") == badges.colour("cooper") != badges.NO_TEAM
    assert badges.colour(None) == badges.NO_TEAM and badges.colour("unknown-team") == badges.NO_TEAM


# ---------- The history of a track ----------


def test_the_story_of_sepang(tables):
    story = seasons_page.track_story(tables["podiums"], "sepang")
    assert (story["races"], story["first"], story["last"]) == (3, 1951, 2026)
    assert story["drivers"] == (["Bob B", "Ann A"], 2)            # both share the car of 1951
    first = tables["podiums"].query("season == 1951")
    assert set(seasons_page.track_story(first, "sepang")["newest"].split(" / ")) == {"Ann A", "Bob B"}
    assert story["newest"] in ("Ann A", "Bob B")                  # one winner in 2026
    assert seasons_page.best_words(story["drivers"]) == "B, A · 2"
    assert seasons_page.best_words((["a", "b", "c"], 1)) == "3 share it · 1"
    assert seasons_page.best_words((["Bob B"], 1)) == "Bob B · 1"


def test_every_race_of_a_track_with_the_newest_first(tables):
    shown = seasons_page.winners_html(tables, "sepang")
    assert shown.index("2026") < shown.index("2001") < shown.index("1951")
    assert " / " in shown                                         # two winners in one car
    chart = seasons_page.draw_most(tables["podiums"], "sepang", "drivers").to_dict()
    assert len(chart["layer"]) == 3


def test_the_track_list_has_flags(tables):
    assert seasons_page.track_list(tables["podiums"]) == {
        "sepang": f"{flags.place_flag('Malaysia')} Sepang, Malaysia"}


def test_the_champions(tables):
    shown = seasons_page.champions_html(tables)
    assert shown.count("<tr") == 11 and shown.index("1959") < shown.index("1950")
    assert seasons_page.most_titles(tables["champions"], "drivers")["titles"].tolist() == [10]


# ---------- The schedule ----------


def test_the_calendar_fits_the_forecast():
    table = seasons_page.calendar()
    assert len(table) == season_forecast.RACES
    assert table[table["sprint"]]["round"].tolist() == season_forecast.SPRINTS
    assert table["last_day"].is_monotonic_increasing
    saturday = [race.race for race in table.itertuples() if race.last_day.weekday() != 6]
    assert saturday == ["Las Vegas"]
    assert all(flags.flag(name) for name in table["race"])


def test_the_next_race():
    assert seasons_page.next_race(date(2027, 1, 2))["race"] == "Bahrain"
    assert seasons_page.next_race(date(2027, 3, 14))["race"] == "Bahrain"       # still racing
    assert seasons_page.next_race(date(2027, 3, 15))["race"] == "Saudi Arabian"
    assert seasons_page.next_race(date(2027, 12, 13)) is None


def test_a_weekend_can_go_over_two_months():
    races = list(seasons_page.calendar().itertuples())
    assert seasons_page.weekend(races[0]) == "12-14 Mar"
    assert seasons_page.weekend(races[5]) == "30 Apr - 2 May"


def test_the_schedule_shows_the_diary_and_later_the_winner(tables):
    pages = [{"page": 1, "after_round": 0, "bets": diary.BETS},
             {"page": 2, "after_round": 3, "podium": {"norris": 0.9, "russell": 0.8, "gasly": 0.1,
                                                      "leclerc": 0.5}}]
    before = seasons_page.schedule_html(tables, pages, today=date(2027, 1, 2))
    assert before.count("bet<") == len(diary.BETS) and before.count('class="best"') == 1
    fourth = seasons_page.diary_says(pages, 4)
    assert "Norris" in fourth and "Leclerc" in fourth and "Gasly" not in fourth
    assert seasons_page.diary_says(pages, 5) == ""
    results = pd.DataFrame({"round": [1], "event": "grand prix", "place": [1], "driver_id": ["a"],
                            "constructor_id": ["red_bull"]})
    after = seasons_page.schedule_html(tables, pages, results, date(2027, 3, 20))
    assert "Ann A" in after and "Ann A" not in before


# ---------- The look and the command ----------


def test_a_name_cannot_break_the_table():
    assert "<b>" not in look.one("", "<b>", "<b>")
    assert "<b>" not in look.small_card("<b>", "", {}, "#fff", "")
    with pytest.raises(ValueError):
        look.table(["One"], [["1", "2"]])


def test_an_old_country_gets_no_flag():
    assert flags.people_flag("Rhodesian") == "" and flags.people_flag("Finnish") != ""


def test_the_command(monkeypatch, tmp_path, tables):
    asked = []
    monkeypatch.setattr(track_history, "download", lambda: asked.append(1))
    monkeypatch.setattr(seasons_page, "make_tables", lambda: tables)
    monkeypatch.setattr(driver_car, "FOLDER", tmp_path)
    assert cli.main(["seasons"]) == 0 and asked == [1]
    assert {name: len(one) for name, one in seasons_page.read_tables(tmp_path).items()} == {
        name: len(tables[name]) for name in seasons_page.TABLES}


def test_only_a_race_with_a_result_can_be_clicked(tables):
    html = seasons_page.race_list(tables, 2026)
    done = tables["season_results"].query("season == 2026")["round"].unique()
    assert html.count("data-go=") == len(done)
    assert all(f'data-go="race:2026:{round_}"' in html for round_ in done)
