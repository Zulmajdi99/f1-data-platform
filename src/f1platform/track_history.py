"""Every podium since 1950, and every world champion. Source: Jolpica, only names and results.

    python -m f1platform seasons

downloads them into data/history, next to the old seasons. The raw answers stay in bronze, as always.
The podiums are 36 requests and we get them again each time, because every race adds one. A champion
never changes, so we ask for each season only once: about 145 requests the first time (a few minutes).
"""
from datetime import date

import pandas as pd

from f1platform.bronze import write_bronze
from f1platform.clients import make_jolpica_client
from f1platform.extractors.jolpica import fetch_all_pages, fetch_races
from f1platform.history import HISTORY
from f1platform.silver import load_latest, partition_folder

PLACES = [1, 2, 3]
FIRST_SEASON = {"drivers": 1950, "teams": 1958}         # the first title of a driver, and of a team
LISTS = {"drivers": ("driverstandings", "DriverStandings"),
         "teams": ("constructorstandings", "ConstructorStandings")}


def last_season(today: date | None = None) -> int:
    """The last season that is surely over: the year before this one."""
    return (today or date.today()).year - 1


def download(client=None, root=HISTORY, until: int | None = None) -> None:
    """Get the podiums, and the champions that we do not have yet."""
    client, bronze = client or make_jolpica_client(), root / "bronze"
    for place in PLACES:
        races = fetch_races(client, f"results/{place}.json")
        write_bronze(races, "jolpica", "podiums", {"place": place}, root=bronze)
        print(f"Place {place}: {len(races)} races")
    for who, (path, _) in LISTS.items():
        new = 0
        for season in range(FIRST_SEASON[who], (until or last_season()) + 1):
            shelf = {"who": who, "season": season}
            if any(partition_folder("jolpica", "champions", shelf, bronze).glob("*.json")):
                continue
            pages = fetch_all_pages(client, f"{season}/{path}/1.json")
            lists = [one for page in pages for one in page["StandingsTable"]["StandingsLists"]]
            write_bronze(lists, "jolpica", "champions", shelf, root=bronze)
            new += 1
        print(f"Champions ({who}): {new} new seasons")


def full_name(driver: dict) -> str:
    return f'{driver["givenName"]} {driver["familyName"]}'


def podiums_to_frame(races: list[dict], place: int) -> pd.DataFrame:
    """One row per driver on this step of the podium. In the 1950s two drivers could share one car,
    so one step can have two drivers."""
    rows = [{"season": int(race["season"]), "round": int(race["round"]),
             "race_name": race["raceName"], "date": race["date"],
             "circuit_id": race["Circuit"]["circuitId"],
             "circuit_name": race["Circuit"]["circuitName"],
             "locality": race["Circuit"]["Location"]["locality"],
             "country": race["Circuit"]["Location"]["country"], "place": place,
             "driver_id": one["Driver"]["driverId"], "driver": full_name(one["Driver"]),
             "nationality": one["Driver"].get("nationality", ""),
             "constructor_id": one["Constructor"]["constructorId"],
             "team": one["Constructor"]["name"], "laps": int(one["laps"])}
            for race in races for one in race["Results"]]
    return pd.DataFrame(rows).drop_duplicates(["season", "round", "driver_id"])


def champions_to_frame(lists: list[dict], who: str) -> pd.DataFrame:
    """One row: the champion of one season. A driver also gets the last team of that season."""
    rows = []
    for one in lists:
        for best in one[LISTS[who][1]]:
            driver, teams = best.get("Driver"), best.get("Constructors") or [best.get("Constructor")]
            team = teams[-1]
            rows.append({"season": int(one["season"]), "who": who,
                         "id": driver["driverId"] if driver else team["constructorId"],
                         "name": full_name(driver) if driver else team["name"],
                         "nationality": (driver or team).get("nationality", ""),
                         "constructor_id": team["constructorId"], "team": team["name"],
                         "points": float(best["points"]), "wins": int(best["wins"])})
    return pd.DataFrame(rows)


def read_podiums(root=HISTORY) -> pd.DataFrame:
    """All podiums, the oldest race first."""
    parts = [podiums_to_frame(load_latest("jolpica", "podiums", {"place": place}, root / "bronze")[2],
                              place) for place in PLACES]
    return pd.concat(parts).sort_values(["season", "round", "place"]).reset_index(drop=True)


def read_champions(root=HISTORY) -> pd.DataFrame:
    """The champions of every season that we downloaded."""
    parts = []
    for who in LISTS:
        shelves = (root / "bronze" / "jolpica" / "champions" / f"who={who}").glob("season=*")
        for season in sorted(int(shelf.name.split("=")[1]) for shelf in shelves):
            lists = load_latest("jolpica", "champions", {"who": who, "season": season},
                                root / "bronze")[2]
            parts.append(champions_to_frame(lists, who))
    if not parts:
        raise FileNotFoundError(2, "No champions yet", str(root / "bronze" / "jolpica" / "champions"))
    return pd.concat(parts, ignore_index=True)
