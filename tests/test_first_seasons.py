"""Tests for the seasons 1950 to 2009: one question for five tables, and the rules for old data."""
import pandas as pd
import pytest

from f1platform import cli, first_seasons, history
from f1platform.checks import DataQualityError
from f1platform.silver import read_silver


def person(name):
    return {"driverId": name, "givenName": name.title(), "familyName": "Driver",
            "dateOfBirth": "1920-01-01", "nationality": "British"}


def car(number, place, driver, points="0", text=None):
    return {"number": number, "position": str(place), "positionText": text or str(place),
            "points": points, "laps": "50", "grid": "1", "status": "Finished", "Driver": person(driver),
            "Constructor": {"constructorId": "vanwall", "name": "Vanwall", "nationality": "British"}}


class FakeClient:
    """One race: a and b share the winning car, and a also stopped with another car."""

    def __init__(self, winners=(("20", "a"), ("20", "b"))):
        self.asked = []
        cars = [car(number, 1, name, "4") for number, name in winners]
        cars += [car(str(30 + one), one, f"d{one}") for one in range(2, 10)]
        self.cars = [*cars, car("18", 10, "a", text="R"), car("None", 11, "d11", text="R")]

    def get_json(self, path, params):
        self.asked.append(path)
        season, kind = path.removesuffix(".json").split("/")
        answer = {"total": "1", "limit": "100"}
        if "standings" in kind:
            people = {one["Driver"]["driverId"]: one for one in self.cars}
            rows = [{"position": "1", "positionText": "1", "points": "4", "wins": "1",
                     "Driver": person("a"), "Constructor": self.cars[0]["Constructor"]}]
            if kind.startswith("driver"):                   # without points: no place in the list
                rows += [{"positionText": "-", "points": "0", "wins": "0", "Driver": person(one)}
                         for one in people if one != "a"]
            name = "DriverStandings" if kind.startswith("driver") else "ConstructorStandings"
            return {"MRData": answer | {"StandingsTable": {"StandingsLists": [
                {"season": season, name: rows}]}}}
        race = {"season": season, "round": "1", "raceName": "British Grand Prix",
                "date": f"{season}-07-20", "Circuit": {"circuitId": "aintree", "Location": {"long": "-3"}}}
        cars = ([{"position": "1", "Driver": person("a"), "number": "20", "Q1": "1:20.5",
                  "Constructor": self.cars[0]["Constructor"]}] if kind == "qualifying" else self.cars)
        race["QualifyingResults" if kind == "qualifying" else "Results"] = cars
        return {"MRData": answer | {"RaceTable": {"Races": [race]}}}


def test_we_only_ask_for_what_exists(tmp_path):
    for season, questions in ((1957, 2), (1958, 3), (1994, 4)):
        client = FakeClient()
        first_seasons.land_season(client, season, tmp_path)
        assert len(client.asked) == questions
        first_seasons.land_season(client, season, tmp_path)           # again: nothing new to ask
        assert len(client.asked) == questions


def test_the_results_also_give_the_races_and_the_drivers(tmp_path):
    assert first_seasons.download([1957], FakeClient(), tmp_path) == [1957]
    assert first_seasons.download([1957], "no internet", tmp_path) == []

    def read(name):
        return read_silver("jolpica", name, {"season": 1957}, tmp_path / "silver")
    assert read("races")["circuit_id"].tolist() == ["aintree"]
    assert read("drivers")["driver_id"].is_unique and len(read("drivers")) == 11
    assert read("results")["car_number"].isna().sum() == 1            # the word "None"
    table = read("standings").set_index("id")
    assert table["place"]["a"] == 1 and pd.isna(table["place"]["b"])


def test_two_cars_cannot_both_win(tmp_path):
    with pytest.raises(DataQualityError):
        first_seasons.download([1957], FakeClient((("20", "a"), ("22", "b"))), tmp_path)
    assert not (tmp_path / "silver").exists()                         # nothing is saved


def test_a_race_without_a_winner_is_found():
    results = pd.DataFrame({"round": [1, 2], "position": [1, 2], "car_number": [1, 2]})
    assert first_seasons.check_somebody_won(results) == ["round 2: nobody won"]


def test_the_command_gets_both_parts(monkeypatch, capsys):
    monkeypatch.setattr(first_seasons, "download", lambda: [1950, 1951])
    monkeypatch.setattr(history, "download", lambda: [2010])
    assert cli.main(["history"]) == 0 and "3 new seasons" in capsys.readouterr().out


def test_the_models_still_learn_from_2010():
    assert list(first_seasons.FIRST_SEASONS)[-1] + 1 == history.OLD_SEASONS[0] == 2010
