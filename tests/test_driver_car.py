"""Tests for the tables and the seat swap of the "Driver or car?" tab, with made-up drivers."""
import pandas as pd
import pytest
from test_ratings import CARS, SEATS, TALENT, make_duels

from f1platform import cli, driver_car, ratings


def make_small_tables():
    """Four drivers, two teams and two seasons. We know every talent and every car."""
    gaps = ratings.season_gaps(make_duels(), "gap")
    pace = pd.DataFrame([{"season": season, "round": round_, "constructor_id": team,
                          "driver_id": driver, "pace_pct": CARS[team] + TALENT[driver]}
                         for season, teams in SEATS.items() for team, pair in teams.items()
                         for driver in pair for round_ in range(1, 6)])
    return {name: pd.concat([table.assign(kind=kind) for kind in driver_car.KINDS])
            for name, table in [("teammate_gaps", gaps), ("team_pace", pace)]}


@pytest.fixture
def data(tmp_path):
    driver_car.save_tables(make_small_tables(), tmp_path)
    return driver_car.read_ratings(tmp_path)["Qualifying"]


def test_a_seat_is_a_driver_plus_a_car(data):
    result = driver_car.swap(data, 2022, ("a", "blue"), ("a", "red"))
    assert result["gap"] == pytest.approx(-2, abs=0.1)              # only the car is different
    assert result["chance"] == 0
    same_car = driver_car.swap(data, 2022, ("a", "red"), ("d", "red"))
    assert same_car["gap"] == pytest.approx(TALENT["a"] - TALENT["d"], abs=0.2)
    assert same_car["low"] < same_car["gap"] < same_car["high"]


def test_both_sides_of_a_swap_agree(data):
    one = driver_car.swap(data, 2022, ("a", "blue"), ("b", "blue"))
    two = driver_car.swap(data, 2022, ("b", "blue"), ("a", "blue"))
    assert one["gap"] == pytest.approx(-two["gap"])
    assert one["chance"] + two["chance"] == pytest.approx(1)
    assert driver_car.swap(data, 2022, ("a", "red"), ("a", "red"))["chance"] == 0.5


def test_everybody_sits_in_the_real_car_first(data):
    seats = driver_car.seats(data, 2022).set_index("driver_id")["constructor_id"]
    assert seats.to_dict() == {"a": "red", "d": "red", "b": "blue", "c": "blue"}


def test_the_car_makes_the_bigger_difference(data):
    assert driver_car.car_against_driver(data, 2021) > 1.5


def test_the_pictures_can_be_made(data):
    table = driver_car.seats(data, 2022).assign(name=list("adbc"))
    assert len(driver_car.draw_ratings(table, ["a"], "Faster").to_dict()["layer"]) == 3
    assert driver_car.draw_spread(data).to_dict()["mark"]["type"] == "bar"


def test_names_look_nice():
    assert driver_car.team_name("mclaren") == "McLaren"
    assert driver_car.team_name("red_bull") == "Red Bull"
    assert driver_car.driver_name("max_verstappen") == "Max Verstappen"


def test_the_command(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(driver_car, "make_tables", make_small_tables)
    monkeypatch.setattr(driver_car, "FOLDER", tmp_path)
    assert cli.main(["drivers"]) == 0
    assert (tmp_path / "teammate_gaps.parquet").exists()

    def missing():
        raise FileNotFoundError(2, "no such file", "laps.parquet")
    monkeypatch.setattr(driver_car, "make_tables", missing)
    assert cli.main(["drivers"]) == 1
    assert "python -m f1platform features" in capsys.readouterr().out


def test_drivers_without_a_chain_are_named():
    gaps = pd.DataFrame({"season": [2021, 2021, 2022], "driver_id": ["a", "x_y", "a"],
                         "teammate_id": ["b", "z", "x_y"]})
    seats = pd.DataFrame({"driver_id": ["a", "b"]})
    assert driver_car.not_rated(gaps, seats, 2021) == ["X Y", "Z"]
    assert driver_car.not_rated(gaps, seats, 2022) == ["X Y"]
    assert driver_car.not_rated(gaps, pd.DataFrame({"driver_id": ["a", "x_y"]}), 2022) == []
