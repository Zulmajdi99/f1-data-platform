"""Pit stops: what does a stop cost, and will this driver stop soon?

cost   = the seconds a driver loses against the cars that do not stop, over the lap into the pits
         and the lap out of the pits together.
soon   = the driver stops at the end of one of the next 3 laps.

At the end of a lap we know the driver's own laps up to now and the other cars up to the lap
before, as in forecast.py. The length of the race is known before the start.
Only dry races: with rain, teams stop for other reasons.
"""
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score

from f1platform.forecast import DRIVER, expected_wear
from f1platform.laps import DRY, RACE, TOO_SLOW, usual_lap

SOON = 3                    # laps
NORMAL_COST = (5, 60)       # less: tyres changed during a red flag. More: a repair or a penalty
CLUES = ["tyre_age_now", "lap_number", "laps_left", "stops_so_far", "soft", "medium", "hard",
         "expected_wear", "own_slow", "field_slow", "others_stopping"]

# ---------- Preparing ----------


def add_stops(laps: pd.DataFrame) -> pd.DataFrame:
    """The dry races, with stop = True on the last lap before new tyres."""
    laps = laps.sort_values([*DRIVER, "lap_number"], ignore_index=True)
    rainy = (laps["label"] == "rain race").groupby([laps["season"], laps["round"]]).transform("any")
    laps = laps[~rainy].reset_index(drop=True)
    next_stint = laps.groupby(DRIVER)["stint_number"].shift(-1)
    return laps.assign(stop=next_stint > laps["stint_number"])


def lap_of_others(laps: pd.DataFrame) -> pd.Series:
    """The middle lap time of the cars that are not in the pits, per race and lap."""
    driving = laps[(laps["label"] != "pit stop") & (laps["lap_number"] > 1)]
    times = driving.groupby([*RACE, "lap_number"])["lap_seconds"]
    return times.median().where(times.count() >= 3).rename("others")


# ---------- What does a stop cost? ----------


def measure_stops(laps: pd.DataFrame) -> pd.DataFrame:
    """One row per pit stop: the cost in seconds, and if a safety car was out."""
    laps = add_stops(laps)
    laps = laps.join(lap_of_others(laps), on=[*RACE, "lap_number"])
    laps["usual"] = usual_lap(laps)
    against = laps["lap_seconds"] - laps["others"]
    driver = [laps[column] for column in DRIVER]
    laps["own_level"] = against.where(laps["label"] == "clean").groupby(driver).transform("median")
    laps["lost"] = against - laps["own_level"]              # a fast car is always ahead of the field
    group = laps.groupby(DRIVER)
    laps["cost"] = laps["lost"] + group["lost"].shift(-1)
    slowest = np.maximum(laps["others"], group["others"].shift(-1))
    laps["safety_car"] = slowest > TOO_SLOW * laps["usual"]
    stops = laps[laps["stop"] & (laps["lap_number"] > 1) & laps["cost"].between(*NORMAL_COST)]
    return stops[[*DRIVER, "race_name", "circuit_id", "lap_number", "safety_car", "cost"]
                 ].reset_index(drop=True)


def cost_per_race(stops: pd.DataFrame, fewest: int = 5) -> pd.DataFrame:
    """The middle cost of the normal stops (no safety car), one row per race."""
    normal = stops[~stops["safety_car"]]
    races = normal.groupby([*RACE, "circuit_id"])["cost"].agg(cost="median", stops="size")
    return races[races["stops"] >= fewest].reset_index()


def same_cost_everywhere(past: pd.DataFrame, exam: pd.DataFrame) -> pd.Series:
    return pd.Series(past["cost"].mean(), index=exam.index)


def cost_of_this_circuit(past: pd.DataFrame, exam: pd.DataFrame) -> pd.Series:
    """The average of earlier races here. A new circuit gets the overall average."""
    known = past.groupby("circuit_id")["cost"].mean()
    return exam["circuit_id"].map(known).fillna(past["cost"].mean())


def score_cost(exam: pd.DataFrame, cost: pd.Series) -> dict:
    return {"races": len(exam), "seconds_off": (exam["cost"] - cost).abs().mean()}


# ---------- Will this driver stop soon? ----------


def make_stop_table(laps: pd.DataFrame, soon: int = SOON) -> pd.DataFrame:
    """One row = one driver at the end of one lap. The answer: stops_soon."""
    laps = add_stops(laps)
    laps = laps.merge(expected_wear(laps), on=RACE, how="left")
    group = laps.groupby(DRIVER)
    laps["stops_soon"] = pd.concat(
        [group["stop"].shift(-ahead, fill_value=False) for ahead in range(1, soon + 1)],
        axis=1).any(axis=1)
    laps["laps_left"] = laps.groupby(RACE)["lap_number"].transform("max") - laps["lap_number"]
    laps["tyre_age_now"] = laps["tyre_age_laps"] + 1
    laps["stops_so_far"] = group["stop"].cumsum()
    for tyre in DRY:
        laps[tyre.lower()] = (laps["compound"] == tyre) * 1.0
    before = group["lap_seconds"].transform(lambda own: own.expanding(3).median().shift(1))
    laps["own_slow"] = laps["lap_seconds"] / before

    others = lap_of_others(laps).reset_index()
    race = others.groupby(RACE)["others"]
    others["field_slow"] = others["others"] / race.transform(
        lambda times: times.expanding(3).median().shift(1))
    share = laps.groupby([*RACE, "lap_number"])["stop"].mean().rename("share").reset_index()
    share["others_stopping"] = share.groupby(RACE)["share"].transform(
        lambda shares: shares.rolling(3, min_periods=1).sum())
    for known, clue in [(others, "field_slow"), (share, "others_stopping")]:
        known = known.assign(lap_number=known["lap_number"] + 1)    # known one lap later
        laps = laps.merge(known[[*RACE, "lap_number", clue]], on=[*RACE, "lap_number"], how="left")

    usable = ((laps["lap_number"] > 1) & (laps["laps_left"] >= soon) & ~laps["stop"]
              & laps["tyre_age_laps"].notna())
    return laps.loc[usable, [*DRIVER, "race_name", "circuit_id", "compound", *CLUES, "stops_soon"]
                    ].reset_index(drop=True)


def usual_chance(past: pd.DataFrame, exam: pd.DataFrame) -> pd.Series:
    """The score to beat: how often did drivers stop with this tyre at this age?"""
    def group(df: pd.DataFrame) -> pd.MultiIndex:
        age = (df["tyre_age_now"] // 5).clip(upper=9)
        return pd.MultiIndex.from_arrays([df["compound"], age])
    known = past["stops_soon"].groupby(group(past)).mean()
    return pd.Series(known.reindex(group(exam)).to_numpy(), index=exam.index).fillna(
        past["stops_soon"].mean())


def stop_trees(past: pd.DataFrame, exam: pd.DataFrame) -> pd.Series:
    """XGBoost: the chance that this driver stops soon."""
    model = xgb.XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05,
                              min_child_weight=50, n_jobs=1, random_state=1)
    model.fit(past[CLUES], past["stops_soon"])
    return pd.Series(model.predict_proba(exam[CLUES])[:, 1], index=exam.index)


def score_stops(exam: pd.DataFrame, chance: pd.Series) -> dict:
    """miss: how wrong the chances are (lower is better).
    right_pair: take one driver who stops soon and one who does not. How often does the first one
    get the higher chance? 50 = guessing, 100 = perfect."""
    return {"moments": len(exam), "miss": ((chance - exam["stops_soon"]) ** 2).mean(),
            "right_pair": 100 * roc_auc_score(exam["stops_soon"], chance)}


def is_it_honest(exam: pd.DataFrame, chance: pd.Series) -> pd.DataFrame:
    """When the model says 30%, does it happen 30 times out of 100?"""
    group = pd.cut(chance, [0, 0.05, 0.1, 0.2, 0.3, 0.5, 1])
    table = pd.DataFrame({"said": chance, "happened": exam["stops_soon"]}).groupby(
        group, observed=True).agg(said=("said", "mean"), happened=("happened", "mean"),
                                  moments=("said", "size"))
    return table.assign(said=100 * table["said"], happened=100 * table["happened"])
