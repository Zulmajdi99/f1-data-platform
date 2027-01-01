"""Tests for our own badges."""
from urllib.parse import unquote

import pandas as pd

from f1platform import badges, driver_car
from f1platform.season_forecast import GRID


def test_three_letters_of_the_last_name():
    assert badges.letters("max_verstappen") == "VER"
    assert badges.letters("antonelli") == "ANT"
    assert badges.letters("mick_schumacher") == "MSC"
    assert badges.letters("de_vries") == "DEV"


def test_all_teams_and_drivers_of_2027_look_different():
    assert len({badges.TEAMS[team] for team in GRID}) == len(GRID)
    drivers = [badges.driver_badge(driver, team) for team in GRID for driver in GRID[team]]
    assert len(set(drivers)) == 22


def test_the_picture_has_the_letters_and_the_colour():
    picture = unquote(badges.driver_badge("norris", "mclaren"))
    assert picture.startswith("data:image/svg+xml,<svg") and ">NOR<" in picture
    assert badges.TEAMS["mclaren"][1] in picture


def test_an_unknown_team_gets_a_grey_badge():
    assert badges.NO_TEAM in unquote(badges.team_badge("new_team"))
    assert badges.NO_TEAM in unquote(badges.driver_badge("somebody"))


def test_a_tick_is_green_and_a_cross_is_red():
    assert "#35d07f" in unquote(badges.mark(True)) and "#ff5a67" in unquote(badges.mark(False))


def test_dark_letters_on_light_colours():
    assert badges.ink("#ffffff") == "#0a0b0e" and badges.ink("#000000") == "#ffffff"


def test_the_name_cannot_break_the_html():
    assert '"><b>' not in badges.image("x", '"><b>')


def test_the_newest_team_gives_the_colour():
    points = pd.DataFrame({"round": [2, 1], "driver_id": ["lawson"] * 2,
                           "constructor_id": ["rb", "red_bull"]})
    teams = badges.teams_of(points)
    assert teams == {"lawson": "rb"}
    shown = badges.put_first(pd.DataFrame({"Name": ["Lawson"]}), ["lawson"], "drivers", teams)
    assert shown.columns.tolist() == ["Badge", "Name"]
    assert shown["Badge"][0] == badges.driver_badge("lawson", "rb")


def test_a_chart_only_gets_badges_if_the_table_has_them():
    table = pd.DataFrame({"name": ["Lawson"], "rating": 0.1, "low": 0.0, "high": 0.2})
    assert len(driver_car.draw_ratings(table, [], "Faster").to_dict()["layer"]) == 3
    table["badge"] = badges.driver_badge("lawson", "rb")
    layers = driver_car.draw_ratings(table, [], "Faster").to_dict()["layer"]
    assert len(layers) == 4 and layers[-1]["mark"]["type"] == "image"
