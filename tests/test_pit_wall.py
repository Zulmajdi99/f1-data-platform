"""Tests for the browser page: first the thinking, then the page itself without a browser."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest
from test_driver_car import make_small_tables
from test_forecast_page import make_small_forecast
from test_luck import make_luck
from test_pit_stops import make_laps
from test_seasons_page import FakeClient, make_silver
from test_simulator_page import make_small_simulator
from test_strategy import make_circuit
from test_title_page import make_small_championship

from f1platform import (
    diary,
    driver_car,
    features,
    forecast_page,
    pit_wall,
    seasons_page,
    simulator_page,
    strategy,
    title_page,
    track_history,
    tracks,
)
from f1platform import laps as laps_module

PAGE = Path(__file__).parents[1] / "app" / "pit_wall_page.py"


def test_every_race_gets_its_newest_name():
    laps = pd.DataFrame({"season": [2024, 2025], "round": [1, 1], "circuit_id": ["x", "x"],
                         "race_name": ["Old Grand Prix", "New Grand Prix"]})
    assert pit_wall.circuit_names(laps) == {"x": "New Grand Prix (X)"}


def test_the_new_tracks_are_in_the_list_and_the_list_stays_sorted():
    names = pit_wall.add_new_races({"monza": "Italian Grand Prix (Monza)", "baku": "A (Baku)"})
    assert list(names) == ["baku", "sepang", "monza", "madring"]
    assert names["sepang"] == "Bahrain Grand Prix in Malaysia (Sepang)"


def test_tracks_have_proper_names():
    assert pit_wall.track_name("yas_marina") == "Yas Marina"
    assert pit_wall.track_name("some_new_track") == "Some New Track"


@pytest.mark.parametrize(("tyres", "stops", "words"), [
    (["HARD", "HARD"], [15], "two different"),
    (["SOFT", "HARD", "HARD"], [20, 10], "after the one before"),
    (["SOFT", "HARD"], [25], "too long"),
    (["SOFT", "HARD"], [10], None),
])
def test_a_plan_must_follow_the_rules(tyres, stops, words):
    problem = pit_wall.check_plan(make_circuit(), tyres, stops)
    assert problem is None if words is None else words in problem


def test_nobody_beats_the_computer():
    circuit = make_circuit(wear=0.1)
    table = strategy.all_strategies(circuit)
    second = table.iloc[1]
    assert pit_wall.against_the_computer(
        circuit, second["tyres"].split(" - "), second["stop_laps"]
    ) == pytest.approx(second["slower_by"])
    assert min(pit_wall.against_the_computer(circuit, ["MEDIUM", "HARD"], [lap])
               for lap in range(5, 24)) >= -1e-9


def test_the_radio_calls():
    circuit, tyres = make_circuit(wear=0.1), ["MEDIUM", "HARD"]
    planned = strategy.one_stop_curve(circuit, *tyres).idxmin()
    calm, _ = pit_wall.radio_call(circuit, make_luck(), tyres, planned - 2, False)
    call, win = pit_wall.radio_call(circuit, make_luck(), tyres, planned - 2, True)
    assert (calm, call) == ("stay out", "box")
    assert 0 < win < 5
    assert pit_wall.radio_call(circuit, make_luck(), tyres, planned, False)[0] == "box"
    assert pit_wall.radio_call(circuit, make_luck(), tyres, 24, False)[0] == "last chance"
    assert pit_wall.radio_call(circuit, make_luck(), tyres, 28, False)[0] == "too late"


def test_the_stints_fill_the_whole_race():
    plans = pd.DataFrame({"name": ["a"], "tyres": ["SOFT - HARD"], "stop_laps": [[10]]})
    table = pit_wall.stints(plans, 30)
    assert table["laps"].tolist() == [10, 20]
    assert table["text"].tolist() == ["S 10", "H 20"]


@pytest.fixture(autouse=True)
def forget():
    """The page remembers what it learned. Every test starts with an empty memory."""
    st.cache_resource.clear()
    st.cache_data.clear()


def no_results():
    raise FileNotFoundError


@pytest.fixture
def open_page(monkeypatch, tmp_path):
    """Small made-up tables, and a function that opens one page: open_page("race_strategy")."""
    laps = make_laps(safety_car=(5, 6, 30))
    # give the small races long stints on both tyres, so that there is something to choose
    monkeypatch.setattr(laps_module, "read_laps", lambda: laps)
    tyres = strategy.tyre_strength(laps).assign(start=[-0.3, 0.0, 0.2], wear=[1.3, 1.0, 0.8],
                                                longest=[0.5, 0.7, 0.8])
    monkeypatch.setattr(strategy, "tyre_strength", lambda laps: tyres)
    monkeypatch.setattr(features, "read_pre_race", no_results)
    monkeypatch.setattr(tracks, "TRACK_LAPS_PATH", tmp_path / "track_laps.parquet")
    monkeypatch.setattr(driver_car, "FOLDER", tmp_path)
    monkeypatch.setattr(title_page, "FOLDER", tmp_path)
    monkeypatch.setattr(simulator_page, "FOLDER", tmp_path)
    monkeypatch.setattr(forecast_page, "FOLDER", tmp_path)
    monkeypatch.setattr(seasons_page, "FOLDER", tmp_path)
    monkeypatch.setattr(simulator_page, "THROWS", 100)
    monkeypatch.setattr(diary, "FOLDER", tmp_path / "diary")
    monkeypatch.setattr(pit_wall, "NEW_RACES", {})
    return lambda name: go_to(AppTest.from_file(str(PAGE), default_timeout=60).run(), name)


def go_to(page, name):
    """Click on another page in the menu."""
    return page.switch_page(f"views/{name}.py").run()


def start_the_race(page):
    return next(button for button in page.button if "Start the race" in button.label).click().run()


def test_the_old_races_play_2026_too(open_page, monkeypatch):
    """The newest season is on top, and the other tabs still learn without it."""
    laps = laps_module.read_laps()
    newest = laps[laps["season"] == laps["season"].max()].assign(season=2026)
    other = newest.assign(round=99, circuit_id="sepang")
    monkeypatch.setattr(laps_module, "read_laps",
                        lambda: pd.concat([laps, newest, other]))
    st.cache_resource.clear()
    learned = []
    learn = strategy.learn
    monkeypatch.setattr(strategy, "learn", lambda laps: learned.append(laps) or learn(laps))
    page = open_page("beat_the_teams")
    assert not page.exception
    options = page.selectbox(key="old_race").options
    assert len(options) == 4 and [name[:4] for name in options] == ["2026", "2026", "2024", "2023"]
    assert options[0].startswith("2026 Test (")         # two races with the same name
    assert max(laps["season"].max() for laps in learned) == 2024


def test_a_race_that_you_cannot_play_says_why(open_page, monkeypatch):
    laps = laps_module.read_laps()
    rain = laps[laps["season"] == laps["season"].max()].assign(season=2025, label="rain race")
    monkeypatch.setattr(laps_module, "read_laps", lambda: pd.concat([laps, rain]))
    st.cache_resource.clear()
    page = open_page("beat_the_teams")
    box = page.selectbox(key="old_race")
    assert box.value == "2024 Test"                     # we start with a race that you can play
    assert "not playable" in box.options[0]
    box.set_value("2025 Test").run()
    assert not page.exception
    assert any("You cannot play this race" in info.value and "rained" in info.value
               for info in page.info)


def test_a_new_track_says_that_it_uses_the_average(open_page, monkeypatch):
    monkeypatch.setattr(pit_wall, "NEW_RACES", {"sepang": ("A New Grand Prix", 56)})
    st.cache_resource.clear()
    page = open_page("race_strategy")
    page.selectbox(key="circuit").set_value("sepang").run()
    assert not page.exception
    assert page.slider(key="laps_sepang").value == 56
    assert any("Sepang is a new track" in info.value for info in page.info)


def test_play_against_the_teams(open_page):
    page = open_page("beat_the_teams")
    assert page.selectbox(key="old_race").options == ["2024 Test", "2023 Test"]      # newest on top
    page.radio(key="old_stops").set_value(1).run()
    page.number_input(key="old_stop_40_1_0").set_value(25).run()
    start_the_race(page)
    assert not page.error                       # the safety car on lap 5 is too early for one stop
    assert not page.exception
    assert any("Your strategy is number" in str(box.value)
               for box in [*page.success, *page.info, *page.warning])


def test_the_safety_car_asks_a_question(open_page):
    page = open_page("beat_the_teams")
    page.radio(key="old_stops").set_value(2).run()
    page.number_input(key="old_stop_40_2_0").set_value(12).run()
    page.number_input(key="old_stop_40_2_1").set_value(32).run()
    start_the_race(page)
    assert "a safety car" in page.error[0].value
    next(button for button in page.button if "Box now" in button.label).click().run()
    assert not page.exception
    assert not page.error


def tabs_of(page):
    return [tab.label.split(" ", 1)[1] for tab in page.tabs]


def test_every_page_has_its_own_tabs(open_page):
    """The menu shows the same pages everywhere, and only the open page runs."""
    wanted = {
        "start_page": [],
        "results_history": [],                                   # there are no results yet
        "race_strategy": ["Best plan", "Tyres", "Track", "Undercut", "Safety car", "Strategy risk",
                          "Beat the computer"],
        "beat_the_teams": [],
        "season_analysis": ["Driver or car?", "Title fight", "Simulator", "2027 forecast",
                            "Prediction diary"]}
    page = open_page("start_page")
    for name, tabs in wanted.items():
        go_to(page, name)
        assert not page.exception
        assert tabs_of(page) == tabs
        assert len(page.title) == (1 if name == "start_page" else 0)        # the big title
        assert any("not associated in any way with the Formula 1" in box.value for box in page.caption)


def test_the_start_page_counts_the_races(open_page, tmp_path):
    page = open_page("start_page")
    assert any("All races since 1950" in box.value for box in page.caption)
    podiums = pd.DataFrame({"season": [1950, 1950, 1951], "round": [1, 1, 1]})
    podiums.to_parquet(tmp_path / "podiums.parquet")
    page.run()
    assert any("All 2 races since 1950" in box.value for box in page.caption)


def test_the_boxes_remember_your_choice_on_another_page(open_page):
    page = open_page("race_strategy")
    page.slider(key="cost_test").set_value(12.0).run()
    page.selectbox(key="old_tyre").set_value("SOFT").run()
    go_to(page, "season_analysis")
    go_to(page, "start_page")
    go_to(page, "race_strategy")
    assert page.slider(key="cost_test").value == 12.0
    assert page.selectbox(key="old_tyre").value == "SOFT"
    page.button(key="reset").click().run()
    assert page.slider(key="cost_test").value != 12.0


def test_the_race_strategy_page_works(open_page):
    page = open_page("race_strategy")
    assert page.metric[0].value == "1"
    page.radio(key="mine_stops").set_value(2).run()
    assert not page.exception
    page.slider(key="cost_test").set_value(12.0).run()
    page.radio(key="mine_stops").set_value(1).run()
    page.toggle(key="show_computer").set_value(True).run()
    page.toggle(key="safety_car").set_value(True).run()
    page.radio(key="watch").set_value("overcut").run()
    assert not page.exception


def test_the_boxes_stand_above_the_tabs(open_page, monkeypatch):
    page = open_page("race_strategy")
    assert not page.sidebar.children
    assert [box.label for box in page.main.selectbox][:2] == ["Grand Prix", "Start on"]
    plans = strategy.all_strategies             # and now a race without any sensible plan
    monkeypatch.setattr(strategy, "all_strategies", lambda circuit: plans(circuit).head(0))
    page.run()
    assert not page.exception
    assert any("Change one of the boxes" in box.value for box in page.warning)
    go_to(page, "season_analysis")                                              # the other pages still work
    assert any("python -m f1platform title" in box.value for box in page.info)


def test_the_button_brings_the_real_values_back(open_page):
    page = open_page("race_strategy")
    real = page.slider(key="cost_test").value
    assert page.button(key="reset").disabled
    page.slider(key="cost_test").set_value(12.0).run()
    page.slider(key="wear_test").set_value(150).run()
    page.button(key="reset").click().run()
    assert page.slider(key="cost_test").value == real
    assert page.slider(key="wear_test").value == 100


def test_the_track_tab(open_page):
    page = open_page("race_strategy")
    assert any("python -m f1platform tracks" in box.value for box in page.info)
    parts = []
    for number, name in enumerate(["test", "b", "c", "d"]):     # four small made-up tracks
        clock = np.arange(0, 60, 0.25)
        parts.append(pd.DataFrame({
            "circuit_id": name, "x": np.cos(clock), "y": np.sin(clock),
            "speed_kph": 100.0 + 60 * number, "throttle_pct": np.where(clock < 20 * number, 100, 0),
            "braking": False, "corner_g": 2.0}))
    pd.concat(parts).to_parquet(tracks.TRACK_LAPS_PATH)
    page.run()
    assert not page.exception
    assert any(metric.label == "Family" for metric in page.metric)
    assert not any(metric.label == "Turns" for metric in page.metric)       # made-up tracks
    assert not any("python -m f1platform tracks" in box.value for box in page.info)


def test_the_driver_or_car_tab(open_page):
    page = open_page("season_analysis")
    assert any("python -m f1platform drivers" in box.value for box in page.info)
    driver_car.save_tables(make_small_tables(), driver_car.FOLDER)
    page.run()
    assert not page.exception
    assert not any("python -m f1platform drivers" in box.value for box in page.info)
    assert page.selectbox(key="driver_A_2022").options == ["A", "B", "C", "D"]
    assert page.selectbox(key="car_A_2022").options == ["Blue", "Red"]
    # b in the slow car against a in the fast car, and then both in the same seat
    page.selectbox(key="driver_A_2022").set_value("a").run()
    page.selectbox(key="car_A_2022").set_value("red").run()
    page.selectbox(key="driver_B_2022").set_value("b").run()
    page.selectbox(key="car_B_2022").set_value("blue").run()
    assert any("**A** in the Red is faster" in text.value for text in page.markdown)
    page.selectbox(key="driver_B_2022").set_value("a").run()
    page.selectbox(key="car_B_2022").set_value("red").run()
    assert any("same driver in the same car" in box.value for box in page.info)
    page.radio(key="kind").set_value("Race").run()
    page.selectbox(key="rating_season").set_value(2021).run()
    assert not page.exception


def test_the_title_fight_tab(open_page):
    page = open_page("season_analysis")
    assert any("python -m f1platform title" in box.value for box in page.info)
    driver_car.save_tables(make_small_championship(), title_page.FOLDER)
    page.run()
    assert not page.exception

    def says(words):
        return any(words in text.value for text in page.markdown)
    lines = page.multiselect(key="title_lines_drivers_2023")
    assert (lines.options, lines.value) == (["A", "B", "C"], ["B", "A", "C"])   # A to Z, and top 3
    assert page.selectbox(key="title_one_2023_3_grand prix").options == ["A", "B", "C"]
    # b is the champion by 8 points. If a and b trade places in the last race, a is
    page.selectbox(key="title_race_2023_Grand Prix").set_value(3).run()
    assert says("**A** is the champion, by 6 points")
    page.selectbox(key="title_change").set_value("Take one driver out").run()
    assert says("**A** is the champion, by 21 points")     # b gets nothing, c is second
    page.radio(key="title_event").set_value("Sprint").run()
    assert not page.exception
    page.selectbox(key="title_change").set_value("Cancel the weekend").run()
    assert not page.exception
    page.selectbox(key="title_change").set_value("No sprints").run()
    assert says("**B** is still the champion")
    page.radio(key="title_who").set_value("Teams").run()
    page.selectbox(key="title_season").set_value(2022).run()
    assert any("the surprises start in 2023" in box.value for box in page.info)
    page.button(key="title_reset").click().run()
    assert page.selectbox(key="title_change").value == "Swap two drivers"
    assert not page.exception


def test_the_simulator_tab(open_page):
    page = open_page("season_analysis")
    assert any("python -m f1platform simulator" in box.value for box in page.info)
    driver_car.save_tables(make_small_simulator(), simulator_page.FOLDER)
    page.run()
    assert not page.exception
    assert page.selectbox(key="sim_season").options == ["2025"]
    teams = page.selectbox(key="sim_team_2025").options
    assert teams == sorted(teams) and len(teams) == 10
    page.select_slider(key="sim_after_2025").set_value(5).run()
    left = [box.value for box in page.metric if box.label in ("Grands Prix left", "Sprints left")]
    assert left == ["1", "0"]
    page.select_slider(key="sim_upgrade_2025").set_value("Much faster").run()
    page.toggle(key="sim_real").set_value(True).run()
    assert any({"Without the change", "Real end"} <= set(table.value.columns)
               for table in page.dataframe)
    page.button(key="sim_button").click().run()
    assert any("Season number 1" in text.value for text in page.markdown)
    page.radio(key="sim_who").set_value("Teams").run()
    assert not page.exception


def test_the_forecast_tab(open_page):
    page = open_page("season_analysis")
    assert any("python -m f1platform forecast" in box.value for box in page.info)
    driver_car.save_tables(make_small_forecast(), forecast_page.FOLDER)
    page.run()
    assert not page.exception
    assert any("Only for fun" in box.value for box in page.warning)
    assert page.selectbox(key="next_driver").options == ["Antonelli", "Max Verstappen", "Norris"]
    page.selectbox(key="next_driver").set_value("max_verstappen").run()
    both = [box.value for box in page.metric if box.label == "Both in the same season"]
    assert both == ["7%"]
    page.toggle(key="next_half").set_value(True).run()
    assert any("Only the second half of 2026" in table.value.columns for table in page.dataframe)
    page.radio(key="next_who").set_value("Teams").run()
    assert not page.exception


def test_more_what_if(open_page):
    page = open_page("race_strategy")
    page.slider(key="laps_test").set_value(60).run()
    assert page.metric[3].value == "60 laps"
    page.selectbox(key="start_test").set_value("HARD").run()
    assert not page.exception
    assert "**HARD - " in str([text.value for text in page.markdown])
    page.selectbox(key="start_test").set_value("SOFT").run()        # nobody uses SOFT here
    assert not page.exception
    page.slider(key="laps_test").set_value(20).run()
    assert not page.exception


def test_without_the_lap_table_the_page_explains_what_to_do(monkeypatch):
    def missing():
        raise FileNotFoundError
    monkeypatch.setattr(laps_module, "read_laps", missing)
    page = go_to(AppTest.from_file(str(PAGE), default_timeout=60).run(), "race_strategy")
    assert "python -m f1platform features" in page.error[0].value


def test_the_pictures_can_be_made():
    plans = pd.DataFrame({"name": ["a"], "tyres": ["SOFT - HARD"], "stop_laps": [[10]]})
    assert pit_wall.draw_stints(pit_wall.stints(plans, 30), 30).to_dict()["layer"]
    assert pit_wall.draw_wins(pd.Series({"a": 60.0, "b": 40.0})).to_dict()["layer"]
    assert np.isfinite(pit_wall.plan_seconds(make_circuit(), ["SOFT", "HARD"], [10]))


def test_the_diary_tab(open_page, tmp_path):
    page = open_page("season_analysis")
    assert any("The diary is still empty" in box.value for box in page.info)
    title = {"drivers": {"antonelli": 0.6, "max_verstappen": 0.4}, "teams": {"mercedes": 1.0}}
    podium = {"podium": {"antonelli": 0.9}, "simple_podium": {"antonelli": 1.0}}
    for after, extra in [(0, {"bets": diary.BETS}), (3, podium)]:
        diary.add(diary.book(), {"after_round": after, "title": title, "simple_title": title,
                                 **extra}, "2999-01-01T00:00:00+00:00")
    page.run()
    assert not page.exception
    assert any("No score yet" in box.value for box in page.info)
    page.selectbox(key="diary_page").set_value(1).run()
    race = pd.DataFrame({"season": 2027, "round": 4, "event": "grand prix", "place": [1, 2, 3],
                         "driver_id": ["antonelli", "norris", "russell"], "points": [25, 18, 15],
                         "constructor_id": ["mercedes", "mclaren", "mercedes"]})
    diary.save_results(race, pd.DataFrame({"round": [1, 24]}), diary.results_path())
    page.run()
    assert not page.exception
    assert any(box.label == "Better than the simple rule" for box in page.metric)


def test_the_results_and_history_tabs(open_page, tmp_path):
    page = open_page("results_history")
    assert any("python -m f1platform seasons" in box.value for box in page.info)
    track_history.download(FakeClient(), tmp_path / "history", until=1959)
    make_silver(tmp_path / "silver")
    tables = seasons_page.make_tables(tmp_path / "history", tmp_path / "silver")
    for name in ("season_results", "season_drivers"):              # "old" does not race any more
        old = tables[name].query("driver_id == 'a'").head(1).assign(driver_id="old")
        old = old.assign(season=2012) if "season" in old else old.assign(name="Old O")
        tables[name] = pd.concat([tables[name], old], ignore_index=True)
    driver_car.save_tables(tables, tmp_path)
    page.run()
    assert not page.exception
    assert page.selectbox(key="history_track").options[0].endswith("Sepang, Malaysia")
    page.selectbox(key="results_race_2026").set_value(1).run()
    page.button(key="results_back").click().run()
    assert page.selectbox(key="results_race_2026").value == 0
    page.selectbox(key="results_race_2026").set_value(1).run()
    page.radio(key="results_event_2026_1").set_value("Sprint").run()
    assert any("the sprint" in box.value for box in page.subheader)
    page.radio(key="results_event_2026_1").set_value("Qualifying").run()
    page.radio(key="standings_who").set_value("Teams").run()
    page.selectbox(key="profile_drivers").set_value("a").run()
    assert not page.exception
    page.selectbox(key="profile_drivers").set_value(seasons_page.BARRIER).run()
    assert not page.exception
    assert page.selectbox(key="profile_drivers").value == "a"      # the barrier is not a choice
    assert any("qualifying" in box.value for box in page.subheader)
