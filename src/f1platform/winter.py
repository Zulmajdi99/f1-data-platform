"""The winter: how much of the strength of a car and a driver survives until the next season?

Cutoff: before round 1. We know the results of the earlier seasons, and who drives for which team
in round 1. Nothing else: no tests, no practice.

    score of a driver next season = keep_car * the car of last season
                                  + keep_driver * the driver of last season
                                  + a new driver is usually weaker, and a new team too
                                  + a surprise (nobody knows it before the season)

A score is a place in the race as a number: 0 = the middle of the field, higher = better (dice.py).
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from f1platform import dice as one_race

# The same factory with a new name. So the car of Audi in 2026 comes after the car of Sauber in 2025
SAME_TEAM = {"lotus_racing": "caterham", "virgin": "manor", "marussia": "manor",
             "renault": "alpine", "lotus_f1": "alpine", "force_india": "aston_martin",
             "racing_point": "aston_martin", "toro_rosso": "rb", "alphatauri": "rb",
             "sauber": "audi", "alfa": "audi"}
BIG_RULES = [2014, 2017, 2022, 2026]    # seasons that started with very different cars
PARTS = ["car", "driver", "new_driver", "new_team"]
FEW = 5                                 # with fewer finishes an average says almost nothing


def same_team(results: pd.DataFrame) -> pd.DataFrame:
    """Give every team the newest name of its factory."""
    return results.assign(constructor_id=results["constructor_id"].replace(SAME_TEAM))


def apart(season: pd.DataFrame, dice: one_race.Dice) -> tuple[pd.Series, pd.Series]:
    """The strength of every car and of every driver after ONE whole season, apart."""
    scores = one_race.add_scores(season)
    sizes = [dice.car, dice.driver, dice.team_luck, dice.driver_luck]
    weights = np.linalg.solve(one_race.spread(one_race.who_shares_what(scores), sizes),
                              scores["score"].to_numpy())
    return tuple((size**2 * pd.Series(weights).groupby(scores[name].to_numpy()).sum())
                 for size, name in [(dice.car, "constructor_id"), (dice.driver, "driver_id")])


def before(last: pd.DataFrame, lineup: pd.DataFrame, dice: one_race.Dice) -> pd.DataFrame:
    """What we know before round 1. last = the season before, lineup = driver_id, constructor_id."""
    car, driver = apart(last, dice)
    return lineup[["driver_id", "constructor_id"]].assign(
        car=lineup["constructor_id"].map(car).fillna(0.0),
        driver=lineup["driver_id"].map(driver).fillna(0.0),
        new_driver=(~lineup["driver_id"].isin(driver.index)).astype(float),
        new_team=(~lineup["constructor_id"].isin(car.index)).astype(float)).reset_index(drop=True)


def first_lineup(season: pd.DataFrame) -> pd.DataFrame:
    """Who drives for which team in round 1."""
    return season[season["round"] == season["round"].min()]


def winters(results: pd.DataFrame, dice: one_race.Dice) -> pd.DataFrame:
    """One row per driver per winter: what we knew before, and the real average score after.

    Use results with the names of same_team."""
    rows, seasons = [], {int(season): year for season, year in results.groupby("season")}
    for season, year in seasons.items():
        if season - 1 not in seasons:
            continue
        known = before(seasons[season - 1], first_lineup(year), dice)
        scores = one_race.add_scores(year)
        scores = scores.groupby(["driver_id", "constructor_id"])["score"].agg(["mean", "size"])
        known = known.join(scores, on=["driver_id", "constructor_id"])
        rows.append(known.assign(season=season, big_rules=season in BIG_RULES))
    table = pd.concat(rows, ignore_index=True).rename(columns={"mean": "real", "size": "finishes"})
    return table[table["finishes"] >= FEW].reset_index(drop=True)


@dataclass
class Winter:
    """What earlier winters taught us."""
    keep: pd.Series             # one number for each of the PARTS
    car_surprise: float         # how much a car usually differs from our guess
    driver_surprise: float      # the same for one driver

    def guess(self, known: pd.DataFrame) -> pd.Series:
        return known[PARTS] @ self.keep


def learn_winter(table: pd.DataFrame, dice: one_race.Dice) -> Winter:
    """Least squares, and then: how big are the surprises that the luck of races cannot explain?"""
    numbers = table[PARTS].to_numpy(float)
    keep = pd.Series(np.linalg.lstsq(numbers, table["real"].to_numpy(float), rcond=None)[0], PARTS)
    miss = table["real"] - table[PARTS] @ keep
    team = [table["season"], table["constructor_id"]]
    shared = miss.groupby(team).transform("mean")
    size = miss.groupby(team).transform("size")
    two = size == 2                                       # only teams with two drivers can tell
    luck = (dice.driver_luck**2 / table["finishes"])[two].mean()
    own = 2 * ((miss - shared)[two]**2).mean()            # what the two teammates do NOT share
    races = table["finishes"][two].mean()
    together = (shared[two]**2).mean() - own / 2 - dice.team_luck**2 / races
    return Winter(keep, float(np.sqrt(max(together, 0))), float(np.sqrt(max(own - luck, 0))))


def like_this_season(table: pd.DataFrame, season: int) -> pd.DataFrame:
    """The earlier winters of the same kind: big new rules or not. If there is none: all earlier."""
    earlier = table[table["season"] < season]
    alike = earlier[earlier["big_rules"] == (season in BIG_RULES)]
    return earlier if alike.empty else alike


def car_jumps(table: pd.DataFrame) -> pd.DataFrame:
    """One row per team per winter: the car before, the car after, and the jump."""
    cars = table[table["new_team"] == 0].assign(after=table["real"] - table["driver"])
    cars = cars.groupby(["season", "constructor_id", "big_rules"], as_index=False).agg(
        before=("car", "first"), after=("after", "mean"))
    return cars.assign(jump=cars["after"] - cars["before"]).sort_values("jump", ignore_index=True)

