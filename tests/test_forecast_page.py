"""Tests for the small tables and the picture of the "2027 forecast" tab."""
import pandas as pd
import pytest
from test_honest_test import make_seasons

from f1platform import badges, cli, driver_car, forecast_page, history


def make_small_forecast():
    """Three drivers and two teams, with numbers that are easy to check."""
    chances = pd.DataFrame({
        "id": ["antonelli", "max_verstappen", "norris", "mercedes", "red_bull"],
        "title": [0.6, 0.396, 0.004, 0.7, 0.3], "again": [0.5, 0.25, 0.25, 0.8, 0.2],
        "average_end": [300.4, 290.0, 100.0, 600.0, 500.0], "low": 50.0, "high": 700.0,
        "second_half": [0.4, 0.6, 0.0, 0.5, 0.5], "who": ["drivers"] * 3 + ["teams"] * 2})
    both = pd.DataFrame({"drivers": ["antonelli", "max_verstappen", "max_verstappen", "norris"],
                         "teams": ["mercedes", "mercedes", "red_bull", "mercedes"],
                         "share": [0.6, 0.07, 0.326, 0.004]})
    test = pd.DataFrame({"season": [2025, 2026, 2026], "favourite": ["norris", "norris", "mercedes"],
                         "chance": [0.5, 0.36, 0.7], "champion": ["norris", "antonelli", "mercedes"],
                         "chance_champion": [0.5, 0.02, 0.7], "our_place": [1.0, 7.0, 1.0],
                         "who": ["drivers", "drivers", "teams"]})
    return {"next_chances": chances, "next_both": both, "next_test": test}


TABLES = make_small_forecast()


def test_the_second_half_starts_at_round_1():
    results = pd.DataFrame({"season": [2025, 2025, 2026, 2026], "round": [1, 12, 11, 12]})
    late = forecast_page.second_half(results)
    assert late.to_numpy().tolist() == [[2025, 1], [2025, 12], [2026, 1]]


def test_the_table_is_ready_to_show():
    table = forecast_page.choose(TABLES, "drivers")
    shown = forecast_page.chance_table(table)
    assert shown["Name"].tolist() == ["Antonelli", "Max Verstappen", "Norris"]
    assert shown["Champion"].tolist() == ["60%", "40%", "< 1%"]
    assert shown["Badge"].str.startswith("data:image/svg+xml,").all()
    assert "Only the second half of 2026" in forecast_page.chance_table(table, what_if=True)


def test_your_pick_needs_both_in_the_same_season():
    pick = forecast_page.your_pick(TABLES, "max_verstappen", "mercedes")
    assert pick == {"driver": 0.396, "team": 0.7, "both": 0.07}
    assert forecast_page.your_pick(TABLES, "norris", "red_bull")["both"] == 0


def test_the_old_seasons_are_counted_right():
    shown, right, many = forecast_page.old_seasons(TABLES, "drivers")
    assert (right, many) == (1, 2)
    assert shown["Season"].tolist() == [2026, 2025] and shown["Right?"].tolist() == [
        badges.mark(False), badges.mark(True)]


def test_the_boxes_are_sorted_from_a_to_z():
    drivers, teams = forecast_page.pick_boxes(TABLES)
    assert list(drivers.values()) == ["Antonelli", "Max Verstappen", "Norris"]
    assert list(teams.values()) == ["Mercedes", "Red Bull"]


def test_the_picture_puts_the_most_points_on_top():
    table = forecast_page.choose(TABLES, "drivers")
    picture = forecast_page.draw_future(table.iloc[::-1]).to_dict()
    assert picture["layer"][0]["encoding"]["y"]["sort"] == ["Antonelli", "Max Verstappen", "Norris"]


def test_make_the_tables(monkeypatch):
    points, results = (table.replace({"t0": "mercedes", "d0": "antonelli"})
                       for table in make_seasons(range(2023, 2027), rounds=14))
    monkeypatch.setattr(history, "load_all", lambda: (points, results, None))
    made = forecast_page.make_tables([2026], throws=50)
    assert set(made) == set(forecast_page.TABLES)
    sums = made["next_chances"].groupby("who")[["title", "again", "second_half"]].sum()
    assert sums.to_numpy() == pytest.approx(1)
    assert made["next_both"]["share"].sum() == pytest.approx(1)
    assert made["next_test"]["season"].tolist() == [2026, 2026]


def test_the_command(monkeypatch, tmp_path):
    monkeypatch.setattr(forecast_page, "make_tables", lambda: TABLES)
    monkeypatch.setattr(driver_car, "FOLDER", tmp_path)
    monkeypatch.setattr(history, "HISTORY", tmp_path / "nothing here")
    assert cli.main(["forecast"]) == 1                              # first: history
    monkeypatch.setattr(history, "HISTORY", tmp_path)
    assert cli.main(["forecast"]) == 0
    assert set(forecast_page.read_tables(tmp_path)) == set(TABLES)
