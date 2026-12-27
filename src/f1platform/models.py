"""Models that learn from the feature table. This file needs the "ml" packages (scikit-learn).

Every model is a small assembly line (a "pipeline"):
    1. fill empty clues with the middle value of the past (the median)
    2. put all clues on the same scale, so that "5 places" and "30 degrees" can be compared
    3. learn one weight per clue
All three steps learn from the past only, never from the exam.
"""
from collections.abc import Sequence

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from f1platform.features import FEATURES
from f1platform.scoring import Method


def assembly_line(last_step) -> Pipeline:
    """The three steps in one object. last_step = the part that learns the weights."""
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), last_step)


def clues_of(df: pd.DataFrame, clues: Sequence[str]) -> pd.DataFrame:
    """The clues as numbers: True becomes 1, False becomes 0, empty stays empty."""
    return df[list(clues)].astype("float64")


def train_podium(past: pd.DataFrame, clues: Sequence[str] = FEATURES) -> Pipeline:
    """Logistic regression: adds up the weighted clues and turns the total into a chance."""
    return assembly_line(LogisticRegression(max_iter=1000)).fit(
        clues_of(past, clues), past["podium"])


def train_finish(past: pd.DataFrame, clues: Sequence[str] = FEATURES) -> Pipeline:
    """Linear regression: adds up the weighted clues to get a finishing place.
    Ridge is the careful version, which stays calm when two clues say almost the same."""
    return assembly_line(Ridge()).fit(clues_of(past, clues), past["finish_position"])


# ---------- The same models, ready to take an exam ----------


def podium_model(clues: Sequence[str] = FEATURES) -> Method:
    """Learn from the past, then give every driver in the exam a chance of a podium."""
    def method(past: pd.DataFrame, exam: pd.DataFrame) -> pd.Series:
        model = train_podium(past, clues)
        return pd.Series(model.predict_proba(clues_of(exam, clues))[:, 1], index=exam.index)
    return method


def finish_model(clues: Sequence[str] = FEATURES) -> Method:
    """Learn from the past, then guess the finishing place of every driver in the exam."""
    def method(past: pd.DataFrame, exam: pd.DataFrame) -> pd.Series:
        model = train_finish(past, clues)
        return pd.Series(model.predict(clues_of(exam, clues)), index=exam.index)
    return method


# ---------- Looking inside ----------


def weights(model: Pipeline, clues: Sequence[str] = FEATURES) -> pd.Series:
    """How much each clue counts, the most important one first. The sign gives the direction."""
    learned = pd.Series(model[-1].coef_.ravel(), index=list(clues))
    return learned.sort_values(key=abs, ascending=False)
