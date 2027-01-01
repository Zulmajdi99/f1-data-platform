"""Make the small copy of the tables for the online page. Run this on your laptop:

    python online/make_tables.py
"""
from pathlib import Path

import pandas as pd

from f1platform.driver_car import FOLDER
from f1platform.features import read_pre_race
from f1platform.laps import read_laps
from f1platform.tracks import TRACK_LAPS_PATH

FIRST_LOCKED_SEASON = 2026          # the strategy tabs do not use it, so these laps stay at home
WITH_2026 = ["teammate_gaps", "team_pace", "championship", "surprises",
             "sim_results", "sim_rules", "sim_story",
             "next_chances", "next_both", "next_test"]
TABLES = Path(__file__).resolve().parent / "tables" / "features"


def make_tables(folder: Path = TABLES) -> dict[str, int]:
    """Save only the seasons and columns that the page needs. Returns the size of every file."""
    laps = read_laps()
    results = read_pre_race()[["season", "round", "driver_id", "finish_position"]]
    tables = {"laps": laps[laps["season"] < FIRST_LOCKED_SEASON],
              "pre_race": results[results["season"] < FIRST_LOCKED_SEASON],
              "track_laps": pd.read_parquet(TRACK_LAPS_PATH),
              **{name: pd.read_parquet(FOLDER / f"{name}.parquet") for name in WITH_2026}}
    folder.mkdir(parents=True, exist_ok=True)
    sizes = {}
    for name, table in tables.items():
        path = folder / f"{name}.parquet"
        table.to_parquet(path, index=False)
        sizes[path.name] = path.stat().st_size
    return sizes


if __name__ == "__main__":
    for file_name, size in make_tables().items():
        print(f"{file_name:20} {size / 1024:6.0f} KB")
    print(f"Saved in {TABLES}")
