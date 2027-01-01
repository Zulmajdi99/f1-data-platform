"""Old seasons (2010-2020) from Jolpica: only results, no laps and no tyres.

They live in their own folder, data/history, and not in data/silver. The warehouse and the race
engineer read data/silver and expect timing data for every race, which these seasons do not have.
"""
import pandas as pd

from f1platform import title_fight
from f1platform.bronze import BRONZE_ROOT
from f1platform.clients import make_jolpica_client
from f1platform.landing import land_jolpica_season
from f1platform.silver import build_jolpica_season, read_silver, silver_path
from f1platform.teammates import reached_finish

OLD_SEASONS = range(2010, 2021)
HISTORY = BRONZE_ROOT.parent / "history"


def download(seasons=OLD_SEASONS, client=None, root=HISTORY) -> list[int]:
    """Get the seasons that we do not have yet. Every season first passes the quality checks."""
    new = []
    for season in seasons:
        if silver_path("jolpica", "circuits", {"season": season}, root / "silver").exists():
            print(f"{season}: already there")
            continue
        client = client or make_jolpica_client()
        land_jolpica_season(client, season, root / "bronze")
        build_jolpica_season(season, root / "bronze", root / "silver")
        print(f"{season}: downloaded and checked")
        new.append(season)
    return new


def load_all(root=HISTORY, silver_root=None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Points, results and qualifying of the old seasons and the new ones together."""
    old, new = OLD_SEASONS, title_fight.SEASONS

    def table(name):
        parts = [read_silver("jolpica", name, {"season": season}, folder)
                 for seasons, folder in [(old, root / "silver"), (new, silver_root)]
                 for season in seasons]
        return pd.concat(parts, ignore_index=True)
    points = pd.concat([title_fight.load_points(old, root / "silver"),
                        title_fight.load_points(new, silver_root)], ignore_index=True)
    results = table("results")
    results["finished"] = reached_finish(results)
    return points, results, table("qualifying")
