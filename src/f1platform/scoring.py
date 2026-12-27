"""How good is a prediction? The score to beat, and the fair way to measure it.

Two rules keep the exam fair:
    1. Learn only from seasons BEFORE the season we predict.
    2. The final exam (2026) stays locked until the very end of part 1.
"""
from collections.abc import Callable, Iterator

import pandas as pd

RACE = ["season", "round"]
PRACTICE_SEASONS = (2023, 2024, 2025)    # practice exams: look at them as often as you like
FINAL_SEASON = 2026                      # the final exam: used once

# A method gets the past and the exam, and returns one number per row of the exam
Method = Callable[[pd.DataFrame, pd.DataFrame], pd.Series]

# ---------- A fair exam ----------


def practice_exams(table: pd.DataFrame) -> Iterator[tuple[int, pd.DataFrame, pd.DataFrame]]:
    """Give (season, past, exam) for every practice season. past = all earlier seasons."""
    for season in PRACTICE_SEASONS:
        yield season, table[table["season"] < season], table[table["season"] == season]


# ---------- Marks for the podium ----------


def pick_podium(exam: pd.DataFrame, chance: pd.Series) -> pd.Series:
    """True for the three drivers per race with the highest chance. Equal chances: by name,
    because a tie must not secretly use another clue."""
    ranked = exam.assign(chance=chance).sort_values(
        [*RACE, "chance", "driver_id"], ascending=[True, True, False, True])
    return (ranked.groupby(RACE).cumcount() < 3).reindex(exam.index)


def score_podium(exam: pd.DataFrame, chance: pd.Series) -> dict:
    """right:   how many of the picked drivers really got a podium
    percent: the same in percent (100 is perfect)
    miss:    how far the chances were from what happened (0 is perfect). It is the average of
             (chance - result) squared, where a podium is 1 and no podium is 0: the Brier score."""
    picked = pick_podium(exam, chance)
    right = int((picked & exam["podium"]).sum())
    return {"right": right, "picks": int(picked.sum()), "percent": 100 * right / picked.sum(),
            "miss": float(((chance - exam["podium"].astype("float64")) ** 2).mean())}


# ---------- Marks for the finishing place ----------


def score_finish(exam: pd.DataFrame, place: pd.Series) -> dict:
    """On average, how many places was the prediction wrong? (0 is perfect)"""
    return {"places_off": float((place - exam["finish_position"]).abs().mean())}


# ---------- The simple guesses ----------


def chance_by(clue: str) -> Method:
    """Make a guess from one clue: how often did each value end on the podium in the past?
    chance_by("grid") learns that starting place 1 gets a podium about 8 times out of 10."""
    def method(past: pd.DataFrame, exam: pd.DataFrame) -> pd.Series:
        history = past.groupby(clue)["podium"].mean()
        chance = exam[clue].map(history).fillna(0.0)                # a value we have never seen
        return chance.mask(exam[clue].isna(), past["podium"].mean())    # no clue: the average
    return method


def finish_as_you_start(past: pd.DataFrame, exam: pd.DataFrame) -> pd.Series:
    """Nobody gains or loses a place."""
    return exam["grid"]


def finish_in_the_middle(past: pd.DataFrame, exam: pd.DataFrame) -> pd.Series:
    """Everybody finishes in the middle: the average finish of the past."""
    return pd.Series(past["finish_position"].mean(), index=exam.index)


# ---------- The scoreboard ----------


def scoreboard(table: pd.DataFrame, methods: dict[str, Method], score: Callable) -> pd.DataFrame:
    """Every method takes every practice exam. One row per method per season."""
    rows = []
    for season, past, exam in practice_exams(table):
        for name, method in methods.items():
            rows.append({"method": name, "season": season, **score(exam, method(past, exam))})
    return pd.DataFrame(rows)
