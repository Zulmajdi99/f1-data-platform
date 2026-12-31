"""Tests for the tables, the picture and the what-if boxes of the "Title fight" tab."""
import pandas as pd
import pytest
from test_what_if import make_race

from f1platform import cli, driver_car, title_page


def make_small_championship():
    """Two seasons. In 2023 there is a sprint in round 2, and b wins the title in the last race."""
    points = pd.concat([make_race("abc", season=2022), make_race("abc", 1),
                        make_race("bac", 2, event="sprint"), make_race("bac", 2),
                        make_race("bac", 3)], ignore_index=True)
    points["race_name"] = "Race " + points["round"].astype(str)
    drives = pd.DataFrame({"season": 2023, "round": 1, "race_name": "Race 1",
                           "driver_id": list("abc"), "grid": [1.0, 2.0, 3.0],
                           "expected_place": [4.0, 2.0, 1.25], "finish_position": [1, 2, 3],
                           "surprise": [3.0, 0.0, -1.75]})
    return {"championship": points, "surprises": drives}


@pytest.fixture
def points():
    table = make_small_championship()["championship"]
    return table[table["season"] == 2023]


def test_the_season_gets_nice_names(points):
    table, story = title_page.open_season(points, "teams")
    assert title_page.final_order(table) == ["Red", "Blue"]
    assert set(table["race"]) == {"Race 1", "Race 2", "Race 3"}
    assert story["champion"] == "red"


def test_the_picture_has_one_colour_per_name(points):
    table, _ = title_page.open_season(points, "drivers")
    colour = title_page.draw_fight(table, ["B", "A"]).to_dict()["encoding"]["color"]["scale"]
    assert colour["domain"] == ["B", "A"]
    assert len(colour["range"]) == 2


def test_the_boxes_know_the_races_and_the_order(points):
    assert title_page.race_labels(points) == {1: "1. Race 1", 2: "2. Race 2", 3: "3. Race 3"}
    assert title_page.race_labels(points, sprint=True) == {2: "2. Race 2"}
    assert title_page.in_order(points, 3, "grand prix") == ["b", "a", "c"]


@pytest.mark.parametrize("how, total", [
    ("Swap two drivers", 69), ("Take one driver out", 51), ("Cancel the weekend", 51),
    ("No sprints", 68)])
def test_every_change_counts_again(points, how, total):
    changed = title_page.change(points, how, 3, "grand prix", "b", "a")
    assert changed.loc[changed["driver_id"] == "b", "points"].sum() == total
    table = title_page.compare_table(points, changed, "drivers").set_index("Name")
    assert table.loc["B", "Points"] == total
    assert table.loc["B", "Real points"] == 76


def test_the_biggest_surprises():
    drives = make_small_championship()["surprises"]
    assert title_page.surprise_table(drives, 2023)["Driver"].tolist() == ["A", "B", "C"]
    assert title_page.surprise_table(drives, 2023, worst=True, how_many=1)["Driver"][0] == "C"


def test_the_command(monkeypatch, tmp_path):
    monkeypatch.setattr(title_page, "make_tables", make_small_championship)
    monkeypatch.setattr(driver_car, "FOLDER", tmp_path)
    assert cli.main(["title"]) == 0
    championship, surprises = title_page.read_tables(tmp_path)
    assert (len(championship), len(surprises)) == (15, 3)
