"""Forecast the next laps of a driver, standing at the end of the current lap.

One row = one driver at the end of one lap ("now"). The answer is the lap time a few laps later.

What the model may know:
    the driver's own laps        up to and including the current lap
    the laps of the other cars   up to the lap BEFORE. When the leader finishes lap 30, most cars
                                 are still driving lap 30, so their times do not exist yet.
    the wear of the circuit      from earlier seasons only
The forecast says how fast the lap will be if nothing special happens. A safety car or a pit stop
cannot be seen in lap times, so those laps are not in the table.
"""
from collections.abc import Callable

import pandas as pd
import xgboost as xgb
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from f1platform.tyre_wear import RACE, blend, measure_wear

DRIVER = [*RACE, "driver_id"]
STINT = [*DRIVER, "stint_number"]
CLUES = ["last_change", "own_trend", "field_change", "field_trend", "gap_to_field",
         "tyre_age_laps", "lap_number", "laps_in_stint", "soft", "hard", "expected_wear"]
FEWEST_LAPS = 3         # a forecast needs 3 clean laps on these tyres

# ---------- The table ----------


def expected_wear(laps: pd.DataFrame) -> pd.DataFrame:
    """The wear we expect in every race, from the seasons before it (step 8b).
    The first season has no past, so there it stays empty."""
    measured = measure_wear(laps)
    races = laps.drop_duplicates(RACE)[[*RACE, "circuit_id"]]
    parts = []
    for season, now in races.groupby("season"):
        past = measured[measured["season"] < season]
        parts.append(now.assign(expected_wear=blend(past, now) if len(past) else float("nan")))
    return pd.concat(parts)[[*RACE, "expected_wear"]]


def average_of_last(values: pd.Series, group: list[pd.Series], how_many: int) -> pd.Series:
    """The average of this row and the rows before it, inside its own group."""
    rolling = values.groupby(group).rolling(how_many, min_periods=1).mean()
    return rolling.droplevel(list(range(len(group)))).reindex(values.index)


def field_until_lap_before(clean: pd.DataFrame) -> pd.DataFrame:
    """How fast the middle car was, as it is known one lap later."""
    field = clean.groupby([*RACE, "lap_number"])["lap_seconds"].median().rename("field")
    field = field.reset_index()
    race = [field["season"], field["round"]]
    field["field_3"] = average_of_last(field["field"], race, 3)
    field["field_5"] = average_of_last(field["field"], race, 5)
    field["lap_number"] += 1            # the times of lap 29 can be used at the end of lap 30
    return field


def make_forecast_table(laps: pd.DataFrame, ahead: int = 1) -> pd.DataFrame:
    """Every moment with 3 clean laps behind it, and the lap `ahead` laps later as the answer."""
    clean = laps[laps["label"] == "clean"].sort_values(
        [*DRIVER, "lap_number"], ignore_index=True)
    stint = [clean[column] for column in STINT]
    table = clean.assign(
        last_lap=clean["lap_seconds"],
        average_3=average_of_last(clean["lap_seconds"], stint, 3),
        average_5=average_of_last(clean["lap_seconds"], stint, 5),
        laps_in_stint=clean.groupby(STINT).cumcount() + 1,
        soft=(clean["compound"] == "SOFT") * 1.0,
        hard=(clean["compound"] == "HARD") * 1.0)
    table = table.merge(field_until_lap_before(clean), on=[*RACE, "lap_number"], how="left")
    table = table.merge(expected_wear(laps), on=RACE, how="left")
    table["last_change"] = table["last_lap"] - table["average_3"]
    table["own_trend"] = table["average_3"] - table["average_5"]
    table["field_change"] = table["field"] - table["field_3"]
    table["field_trend"] = table["field_3"] - table["field_5"]
    table["gap_to_field"] = table["average_3"] - table["field_3"]

    later = clean[[*STINT, "lap_number", "lap_seconds"]].rename(
        columns={"lap_seconds": "future_lap"})
    later["lap_number"] -= ahead
    table = table[table["laps_in_stint"] >= FEWEST_LAPS]
    table = table.merge(later, on=[*STINT, "lap_number"], validate="one_to_one")
    return table[[*DRIVER, "race_name", "circuit_id", "last_lap", "average_3", *CLUES,
                  "future_lap"]]


# ---------- Methods: method(past, exam) -> the forecast in seconds ----------

Method = Callable[[pd.DataFrame, pd.DataFrame], pd.Series]


def same_as_last_lap(past: pd.DataFrame, exam: pd.DataFrame) -> pd.Series:
    """The score to beat."""
    return exam["last_lap"]


def average_of_3_laps(past: pd.DataFrame, exam: pd.DataFrame) -> pd.Series:
    return exam["average_3"]


def learn_the_change(model, past: pd.DataFrame, exam: pd.DataFrame) -> pd.Series:
    """The model learns how much the lap differs from the last 3 laps, not the lap time itself.
    A lap takes 55 seconds in one place and 105 in another, but a change is the same everywhere."""
    model.fit(past[CLUES], past["future_lap"] - past["average_3"])
    return exam["average_3"] + pd.Series(model.predict(exam[CLUES]), index=exam.index)


def weights(past: pd.DataFrame, exam: pd.DataFrame) -> pd.Series:
    """Ridge regression: every clue gets one weight."""
    return learn_the_change(
        make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge()), past, exam)


def trees(past: pd.DataFrame, exam: pd.DataFrame) -> pd.Series:
    """XGBoost. It learns from the size of the miss, so a few strange laps do not disturb it."""
    return learn_the_change(
        xgb.XGBRegressor(objective="reg:absoluteerror", n_estimators=200, max_depth=4,
                         learning_rate=0.05, min_child_weight=50, n_jobs=1, random_state=1),
        past, exam)


def score_seconds(exam: pd.DataFrame, forecast: pd.Series) -> dict:
    """How many seconds the forecast is wrong, on average. Lower is better."""
    return {"laps": len(exam), "seconds_off": (exam["future_lap"] - forecast).abs().mean()}
