"""Surprise drives: who finished much better or worse than the model expected?

surprise = expected place - real place, so +7 means 7 places better than expected.

Only drivers who reached the finish count. A broken engine says nothing about the driver.
The expectation for a season comes from a model that learned from earlier seasons only.
"""
import pandas as pd

from f1platform.features import FEATURES
from f1platform.final_exam import luck_check
from f1platform.models import finish_model
from f1platform.scoring import FINAL_SEASON, PRACTICE_SEASONS, RACE
from f1platform.silver import read_silver

SEASONS = (*PRACTICE_SEASONS, FINAL_SEASON)
EXPECT = finish_model(FEATURES)      # "weights" from step 7c


def add_finished(table: pd.DataFrame, silver_root=None) -> pd.DataFrame:
    """Add the column finished: True only if two columns agree. position_text must be a number (it is
    a letter for a retired car), and status must say Finished, Lapped or +1 Lap. One column is not
    enough: a car that stops after 90% of the race still gets a place, but it did not finish."""
    results = pd.concat([read_silver("jolpica", "results", {"season": season}, silver_root)
                         for season in sorted(table["season"].unique())], ignore_index=True)
    results["finished"] = (results["position_text"].str.isdigit()
                           & results["status"].str.fullmatch(r"Finished|Lapped|\+\d+ Laps?"))
    return table.merge(results[[*RACE, "driver_id", "finished"]], on=[*RACE, "driver_id"],
                       how="left", validate="one_to_one")


def find_surprises(table: pd.DataFrame, seasons=SEASONS) -> pd.DataFrame:
    """One row per driver who finished, with expected_place and surprise.

    When 6 cars break down, everybody behind them wins places for free. So the expectations of a
    race are moved up or down together, until the average surprise of that race is 0."""
    finishers = table[table["finished"].astype(bool)]
    parts = []
    for season in seasons:
        past = finishers[finishers["season"] < season]
        now = finishers[finishers["season"] == season].copy()
        now["expected_place"] = EXPECT(past, now)
        parts.append(now)
    drives = pd.concat(parts, ignore_index=True)
    free_places = (drives["expected_place"] - drives["finish_position"]).groupby(
        [drives["season"], drives["round"]]).transform("mean")
    drives["expected_place"] = drives["expected_place"] - free_places
    drives["surprise"] = drives["expected_place"] - drives["finish_position"]
    return drives


def biggest(drives: pd.DataFrame, how_many: int = 10, worst: bool = False) -> pd.DataFrame:
    """The best surprises, or the worst ones."""
    columns = ["season", "race_name", "driver_id", "grid", "expected_place", "finish_position",
               "surprise"]
    return drives.sort_values("surprise", ascending=worst)[columns].head(how_many).reset_index(
        drop=True)


def by_driver(drives: pd.DataFrame, fewest_races: int = 30) -> pd.DataFrame:
    """The average surprise per driver, with the range of the luck check. Best driver first."""
    rows = []
    for driver, surprise in drives.groupby("driver_id")["surprise"]:
        if len(surprise) >= fewest_races:
            check = luck_check(surprise)
            rows.append({"driver_id": driver, "races": len(surprise), **check,
                         "luck": check["low"] <= 0 <= check["high"]})
    return pd.DataFrame(rows).sort_values("average", ascending=False, ignore_index=True)
