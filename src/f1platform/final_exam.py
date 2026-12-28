"""The final exam of part 1: the season 2026, which no model has learned from.

The two models below were chosen on 29 December 2026, using the practice exams (2023-2025) only.
Do not change them after seeing the result. That would turn the final exam into practice.
"""
import numpy as np
import pandas as pd

from f1platform.features import FEATURES
from f1platform.models import CAREFUL, finish_model, podium_trees
from f1platform.scoring import (
    FINAL_SEASON,
    chance_by,
    finish_as_you_start,
    pick_podium,
    score_finish,
    score_podium,
)

PODIUM_CLUES = ("grid", "quali_position", "team_form")      # "Dee's recipe 1"
PODIUM_MODEL = podium_trees(PODIUM_CLUES, CAREFUL)
FINISH_MODEL = finish_model(FEATURES)                       # "weights" from step 7c


def open_final_exam(table: pd.DataFrame) -> pd.DataFrame:
    """Every driver in every race of 2026, with the predictions next to what really happened.
    The models learn from all seasons before 2026."""
    past = table[table["season"] < FINAL_SEASON]
    exam = table[table["season"] == FINAL_SEASON].copy()
    exam["grid_chance"] = chance_by("grid")(past, exam)
    exam["model_chance"] = PODIUM_MODEL(past, exam)
    exam["grid_picks"] = pick_podium(exam, exam["grid_chance"])
    exam["model_picks"] = pick_podium(exam, exam["model_chance"])
    exam["grid_place"] = finish_as_you_start(past, exam)
    exam["model_place"] = FINISH_MODEL(past, exam)
    return exam


def final_scores(exam: pd.DataFrame) -> pd.DataFrame:
    """The simple guess against the models. One row each."""
    return pd.DataFrame({
        name: {**score_podium(exam, exam[f"{who}_chance"]), **score_finish(exam, exam[f"{who}_place"])}
        for name, who in [("simple guess", "grid"), ("models", "model")]}).T


def race_by_race(exam: pd.DataFrame) -> pd.DataFrame:
    """How many of the 3 podium picks were right, per race, and how many places we were wrong."""
    marks = pd.DataFrame({
        "grid_right": exam["grid_picks"] & exam["podium"],
        "model_right": exam["model_picks"] & exam["podium"],
        "grid_places_off": (exam["grid_place"] - exam["finish_position"]).abs(),
        "model_places_off": (exam["model_place"] - exam["finish_position"]).abs()})
    groups = marks.groupby([exam["season"], exam["round"], exam["race_name"]])
    return groups.agg({"grid_right": "sum", "model_right": "sum",
                       "grid_places_off": "mean", "model_places_off": "mean"}).reset_index()


def luck_check(difference: pd.Series, tries: int = 10_000, seed: int = 1) -> dict[str, float]:
    """Is a difference real or just luck? Draw a new season from the same races, again and again
    (some races twice, some not at all), and look at how much the average moves.
    low and high hold 95% of those averages. If 0 is between them, it can be luck."""
    dice = np.random.default_rng(seed)
    values = difference.to_numpy(dtype="float64")
    averages = values[dice.integers(0, len(values), (tries, len(values)))].mean(axis=1)
    low, high = np.percentile(averages, [2.5, 97.5])
    return {"average": float(values.mean()), "low": float(low), "high": float(high)}
