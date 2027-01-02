"""The seasons 1950 to 2009 from Jolpica: results, the official standings, and qualifying since 1994.

    python -m f1platform history

One question per season is enough for five tables, because every result also says who the driver is,
what the team is and where the track is. So we never ask for those lists: about 420 requests.
"""
import pandas as pd

from f1platform.bronze import write_bronze
from f1platform.checks import (
    check_between,
    check_exists_in,
    check_group_size,
    check_not_null,
    check_rounds_complete,
    check_unique,
    raise_if_failed,
)
from f1platform.clients import make_jolpica_client
from f1platform.extractors.jolpica import fetch_all_pages, fetch_races
from f1platform.history import HISTORY
from f1platform.silver import (
    drivers_to_frame,
    load_latest,
    partition_folder,
    qualifying_to_frame,
    races_to_frame,
    results_to_frame,
    silver_path,
    write_silver,
)

FIRST_SEASONS = range(1950, 2010)
FIRST_QUALIFYING = 1994                 # Jolpica has no qualifying before this season
FIRST_TEAM_TITLE = 1958
LISTS = {"drivers": "driverstandings", "teams": "constructorstandings"}
STANDING_COLUMNS = ["season", "who", "id", "place", "place_text", "points", "wins"]


# ---------- Bronze: the raw answers ----------


def land_season(client, season: int, bronze) -> None:
    """Save the raw answers of one season. What is there already, we do not ask again."""
    def there(endpoint: str, shelf: dict) -> bool:
        return any(partition_folder("jolpica", endpoint, shelf, bronze).glob("*.json"))

    shelf = {"season": season}
    for name in ["results", *(["qualifying"] if season >= FIRST_QUALIFYING else [])]:
        if not there(name, shelf):
            write_bronze(fetch_races(client, f"{season}/{name}.json"), "jolpica", name, shelf,
                         root=bronze)
    for who, path in LISTS.items():
        shelf = {"who": who, "season": season}
        if there("standings", shelf) or (who == "teams" and season < FIRST_TEAM_TITLE):
            continue
        pages = fetch_all_pages(client, f"{season}/{path}.json")
        lists = [one for page in pages for one in page["StandingsTable"]["StandingsLists"]]
        write_bronze(lists, "jolpica", "standings", shelf, root=bronze)


# ---------- Silver: five clean tables ----------


def no_words_for_nothing(races: list[dict]) -> list[dict]:
    """A few cars of the 1950s have the number "None" in Jolpica, as a word. Make it really empty."""
    for race in races:
        for car in race["Results"]:
            if car.get("number") == "None":
                car["number"] = None
    return races


def unique(records, key: str) -> list[dict]:
    """Every driver (or track) once: the last one that we saw."""
    return list({one[key]: one for one in records}.values())


def standings_to_frame(lists: list[dict], who: str) -> pd.DataFrame:
    """The official championship. place is empty for a driver without a place in the list: no points,
    or taken out of the championship. Then place_text says why."""
    rows = []
    for one in lists:
        for row in one["DriverStandings" if who == "drivers" else "ConstructorStandings"]:
            name = row["Driver"]["driverId"] if who == "drivers" else row["Constructor"]["constructorId"]
            rows.append({"season": int(one["season"]), "who": who, "id": name,
                         "place": row.get("position"), "place_text": row["positionText"],
                         "points": float(row["points"]), "wins": int(row["wins"])})
    table = pd.DataFrame(rows, columns=STANDING_COLUMNS)
    return table.assign(place=pd.to_numeric(table["place"]).astype("Int64"))


def clean_season(season: int, bronze) -> dict[str, pd.DataFrame]:
    """Bronze -> clean tables. The drivers and the races come out of the results."""
    def raw(endpoint, **shelf):
        return load_latest("jolpica", endpoint, {**shelf, "season": season}, bronze)[2]

    races = no_words_for_nothing(raw("results"))
    cars = [car for race in races for car in race["Results"]]
    tables = {"races": races_to_frame(races), "results": results_to_frame(races),
              "drivers": drivers_to_frame(unique([car["Driver"] for car in cars], "driverId"))}
    if season >= FIRST_QUALIFYING:
        tables["qualifying"] = qualifying_to_frame(raw("qualifying"))
    tables["standings"] = pd.concat(
        [standings_to_frame(raw("standings", who=who), who) for who in LISTS
         if who == "drivers" or season >= FIRST_TEAM_TITLE], ignore_index=True)
    return tables


# ---------- The red cards ----------


def check_somebody_won(results: pd.DataFrame) -> list[str]:
    """Every race has a winner. Two winners are fine if they shared one car."""
    won = results[results["position"] == 1]
    missing = set(results["round"]) - set(won["round"])
    cars = won.groupby("round")["car_number"].nunique()
    return [f"round {one}: nobody won" for one in sorted(missing)] + [
        f"round {one}: two cars won" for one in cars[cars > 1].index]


def check_season(tables: dict[str, pd.DataFrame]) -> dict[str, list[str]]:
    """The rules for an old season. The rule "one row per driver per race" is not here, because a
    driver could stop, take the car of a teammate, and finish with that one too."""
    results, races, standings = tables["results"], tables["races"], tables["standings"]
    drivers = standings[standings["who"] == "drivers"]
    rules = {
        "races: rounds 1..N without gaps": check_rounds_complete(races),
        "results: key columns filled": check_not_null(
            results, ["round", "driver_id", "constructor_id", "position", "position_text", "points"]),
        "results: one row per driver per car": check_unique(
            results, ["round", "driver_id", "car_number", "position"]),
        "results: points 0..10": check_between(results, "points", 0, 10),
        "results: 10..60 drivers per race": check_group_size(results, ["round"], 10, 60),
        "results: every race has one winning car": check_somebody_won(results),
        "standings: everybody once": check_unique(standings, ["who", "id"]),
        "standings: one champion": check_group_size(
            standings[standings["place"] == 1], ["who"], 1, 1),
        "standings -> results": check_exists_in(drivers, "id", results, "driver_id"),
        "results -> standings": check_exists_in(results, "driver_id", drivers, "id"),
    }
    if "qualifying" in tables:
        rules["qualifying: one row per driver per race"] = check_unique(
            tables["qualifying"], ["round", "driver_id"])
    return rules


# ---------- Everything together ----------


def build_season(season: int, root=HISTORY) -> None:
    """Bronze -> checks -> silver. Nothing is saved if one rule fails."""
    tables = clean_season(season, root / "bronze")
    raise_if_failed(check_season(tables), "jolpica", season)
    for name, table in tables.items():             # standings is the last one, see download
        write_silver(table, "jolpica", name, {"season": season}, root / "silver")


def download(seasons=FIRST_SEASONS, client=None, root=HISTORY) -> list[int]:
    """Get the seasons that we do not have yet. You can stop it and start it again at any time."""
    new = []
    for season in seasons:
        if silver_path("jolpica", "standings", {"season": season}, root / "silver").exists():
            print(f"{season}: already there")
            continue
        client = client or make_jolpica_client()
        land_season(client, season, root / "bronze")
        build_season(season, root)
        print(f"{season}: downloaded and checked")
        new.append(season)
    return new
