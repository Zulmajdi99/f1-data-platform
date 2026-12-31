"""The final exam of part 2: the race engineer and the season 2026.

The questions, the models and the rule for passing were written down on 30 December 2026, before
the exam was opened. Do not change them after seeing the result. That would turn the final exam
into practice.

Every question gives the same kind of table, one row per prediction:

    real    what happened
    guess   the simple guess (the score to beat)
    model   what our model said

The models learn from the seasons before the exam. During a race they also know the laps driven
so far.
"""
import numpy as np
import pandas as pd

from f1platform.duels import practise_duels
from f1platform.forecast import make_forecast_table, same_as_last_lap, trees
from f1platform.laps import RACE
from f1platform.luck import learn_luck
from f1platform.pit_stops import (
    cost_of_this_circuit,
    cost_per_race,
    make_stop_table,
    measure_stops,
    same_cost_everywhere,
    stop_trees,
    usual_chance,
)
from f1platform.replay import replay_everything
from f1platform.scoring import FINAL_SEASON
from f1platform.strategy import HIDDEN_WEAR, learn, practise
from f1platform.tyre_wear import blend, measure_wear, same_everywhere

ANSWERS = ["real", "guess", "model"]
CHANCES = ["stop within 3 laps", "undercut", "overcut"]     # the answer is yes or no

# ---------- The questions ----------


def ask(table: pd.DataFrame, season: int, answer: str, guess, model) -> pd.DataFrame:
    """Learn from the seasons before the exam, and answer every row of the exam."""
    past, exam = table[table["season"] < season], table[table["season"] == season]
    return exam.assign(real=exam[answer].astype(float), guess=guess(past, exam),
                       model=model(past, exam))


def ask_stops(laps: pd.DataFrame, season: int) -> pd.DataFrame:
    advice = practise(laps, seasons=(season,))
    return advice.assign(real=advice["real_stops"], guess=advice["same as earlier here"],
                         model=advice[HIDDEN_WEAR])


def open_exam(laps: pd.DataFrame, season: int = FINAL_SEASON) -> dict[str, pd.DataFrame]:
    """All questions for one season. An older season is a rehearsal."""
    laps = laps[laps["season"] <= season]           # nobody can look into a later season
    names = laps.drop_duplicates(RACE)[[*RACE, "race_name"]]
    duels = practise_duels(laps, seasons=(season,))
    duels = duels.assign(real=duels["worked"].astype(float), guess=duels["usual"],
                         model=duels["chance"])
    questions = {
        "tyre wear": ask(measure_wear(laps), season, "wear", same_everywhere, blend),
        "next lap": ask(make_forecast_table(laps), season, "future_lap", same_as_last_lap, trees),
        "cost of a stop": ask(cost_per_race(measure_stops(laps)), season, "cost",
                              same_cost_everywhere, cost_of_this_circuit),
        "number of stops": ask_stops(laps, season),
        "stop within 3 laps": ask(make_stop_table(laps), season, "stops_soon", usual_chance,
                                  stop_trees),
        "undercut": duels[duels["move"] == "undercut"],
        "overcut": duels[duels["move"] == "overcut"],
    }
    return {name: table.drop(columns="race_name", errors="ignore").merge(names, on=RACE)
            for name, table in questions.items()}


# ---------- The marks ----------


def misses(question: str, table: pd.DataFrame) -> pd.DataFrame:
    """How wrong was every answer? For a chance we square the miss (the Brier score), so being
    very sure and wrong costs a lot."""
    if table[ANSWERS].isna().any(axis=None):
        raise ValueError(f"{question}: an answer is missing, so the marks would be wrong")
    power = 2 if question in CHANCES else 1
    off = table[["guess", "model"]].sub(table["real"], axis=0).abs() ** power
    return pd.concat([table[[*RACE, "race_name"]], off], axis=1)


def redraw(races: pd.DataFrame, tries: int = 10_000, seed: int = 1) -> tuple[float, float]:
    """Draw a new season from the same races, again and again: some races twice, some not at all.
    races has one row per race: total, and count (how many answers the total comes from).
    Returns the range that holds 95% of the averages."""
    dice = np.random.default_rng(seed)
    drawn = dice.integers(0, len(races), (tries, len(races)))
    total, count = races["total"].to_numpy(float), races["count"].to_numpy(float)
    averages = total[drawn].sum(axis=1) / count[drawn].sum(axis=1)
    low, high = np.percentile(averages, [2.5, 97.5])
    return float(low), float(high)


def verdict(low: float, high: float) -> str:
    """The rule for passing. Above 0 = the model is better.
    PASS = the whole range is above 0. DRAW = 0 is inside the range, so it can be luck."""
    return "PASS" if low > 0 else "FAIL" if high < 0 else "DRAW"


def marks(exam: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per question: both misses (lower is better), and the verdict."""
    rows = {}
    for question, table in exam.items():
        off = misses(question, table)
        better = (off["guess"] - off["model"]).groupby([off["season"], off["round"]])
        low, high = redraw(better.agg(total="sum", count="size"))
        rows[question] = {"races": len(better), "answers": len(off),
                          "miss_guess": off["guess"].mean(), "miss_model": off["model"].mean(),
                          "better_by": (off["guess"] - off["model"]).mean(),
                          "low": low, "high": high, "verdict": verdict(low, high)}
    return pd.DataFrame(rows).T


# ---------- The extra: the computer against the real teams ----------


def replay_exam(laps: pd.DataFrame, season: int = FINAL_SEASON) -> tuple[pd.DataFrame, dict]:
    """How many real strategies does the computer beat? One row per race, and the total in percent
    with its range. 50 = as good as the middle team."""
    laps = laps[laps["season"] <= season]
    past = laps[laps["season"] < season]
    _, races = replay_everything(laps, {season: (learn(past), learn_luck(past))})
    races["percent"] = 100 * races["beaten"] / races["drivers"]
    low, high = redraw(pd.DataFrame({"total": 100 * races["beaten"], "count": races["drivers"]}))
    return races, {"percent": 100 * races["beaten"].sum() / races["drivers"].sum(),
                   "low": low, "high": high, "verdict": verdict(low - 50, high - 50)}
