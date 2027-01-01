"""Tests for the small tables, the table and the picture of the "Simulator" tab."""
import numpy as np
import pandas as pd
import pytest
from test_simulator import RULES, make_season

from f1platform import cli, driver_car, simulator, simulator_page


def make_small_simulator():
    """One season with 6 rounds and a sprint in round 5."""
    points, results = make_season()
    points["race_name"] = "Race " + points["round"].astype(str)
    stories = [simulator.chances_per_round(points, results, RULES, who, throws=20)
               .rename(columns={name: "id"})[["round", "id", "title"]].assign(season=2025, who=who)
               for who, name in simulator_page.WHO.items()]
    return {"sim_results": results, "championship": points, "sim_story": pd.concat(stories),
            "sim_rules": pd.DataFrame([{"season": 2025, **simulator_page.rules_to_row(RULES)}])}


@pytest.fixture(scope="module")
def tables():
    return make_small_simulator()


def test_the_rules_survive_the_table(tables):
    rules = simulator_page.row_to_rules(tables["sim_rules"].iloc[0])
    assert rules.dice == RULES.dice and rules.sprint_out == RULES.sprint_out
    assert rules.fastest == pytest.approx(RULES.fastest)


@pytest.mark.parametrize("chance, words", [(0, "< 1%"), (0.004, "< 1%"), (0.264, "26%"),
                                           (0.997, "> 99%"), (1, "> 99%")])
def test_the_page_is_never_completely_sure(chance, words):
    assert simulator_page.percent(chance) == words


def test_what_is_left_on_the_calendar(tables):
    known = simulator_page.what_is_known(tables["championship"], 4)
    assert known == {"races": 2, "sprints": 1, "most": 58}


def test_an_upgrade_helps_only_that_team(tables):
    before, after = (simulator_page.play(tables, 2025, 3, upgrade, 300)["drivers"].table()
                     .set_index("driver_id")["average_end"] for upgrade in (None, {"t5": 2.0}))
    better = after - before
    assert sorted(better.nlargest(2).index) == ["d10", "d11"]
    assert (better.drop(["d10", "d11"]) <= 1).all()


def test_the_table_is_ready_to_show(tables):
    games = simulator_page.play(tables, 2025, 3, throws=100)["drivers"]
    real = tables["championship"].groupby("driver_id")["points"].sum()
    table = simulator_page.chance_table(games, games, real)
    assert len(table) == 6
    assert (table["Champion"] == table["Without the change"]).all()
    assert table["Real end"].notna().all()
    assert "Real end" not in simulator_page.chance_table(games)


def test_one_game_has_the_champion_on_top():
    games = simulator.Games("teams", np.array(["red", "blue", "green"]), np.zeros(3),
                            np.array([[10.0, 30.0, 20.0]]), np.array([[3, 1, 2]]))
    assert simulator_page.one_game(games)["Name"].tolist() == ["Blue", "Green", "Red"]


def test_the_picture_shows_the_three_best(tables):
    story, top = simulator_page.story_lines(tables, 2025, "drivers")
    assert len(top) == 3 and set(story["race"]) == {"Race 3", "Race 4", "Race 5"}
    picture = simulator_page.draw_story(story, top, 4).to_dict()
    assert picture["layer"][1]["encoding"]["color"]["scale"]["domain"] == top


def test_make_the_tables(monkeypatch):
    seasons = [make_season(season, seed=season) for season in (2023, 2024)]
    for number, name in enumerate(["load_points", "load_results"]):
        monkeypatch.setattr(simulator_page, name,
                            lambda *_, number=number: pd.concat([one[number] for one in seasons]))
    made = simulator_page.make_tables([2023, 2024], throws=10)
    assert made["sim_rules"]["season"].tolist() == [2024]
    assert set(made["sim_story"]["who"]) == {"drivers", "teams"}


def test_the_command(monkeypatch, tmp_path, tables):
    monkeypatch.setattr(simulator_page, "make_tables", lambda: tables)
    monkeypatch.setattr(driver_car, "FOLDER", tmp_path)
    assert cli.main(["simulator"]) == 0
    assert set(simulator_page.read_tables(tmp_path)) == set(tables)
