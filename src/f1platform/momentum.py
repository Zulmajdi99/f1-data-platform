"""Does momentum exist? Two small models guess the finishing place in the next Grand Prix.

    Model A   the season so far: the average place of the driver and of the team
    Model B   the same + recent form: were the last 3 races better than usual?

If B is not better than A in seasons it has never seen, recent form told us nothing extra.

Cutoff: after the previous race weekend. So nothing about the next one, not even qualifying.
In every form column, ABOVE 0 = BETTER than usual.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from f1platform.teammates import load_results

RACE = ["season", "round"]
FIRST_ROUND = 6                  # before that, there is too little "season so far"
RECENT = 3
TEST_SEASONS = range(2022, 2027)
MODEL_A = ["driver_average", "team_average"]
MODEL_B = [*MODEL_A, "driver_form"]
WITH_TEAM_FORM = [*MODEL_A, "team_form"]
WITH_BOTH = [*WITH_TEAM_FORM, "driver_form"]


def before_each_race(places: pd.DataFrame, who: str) -> pd.DataFrame:
    """The average place before every round, and the form: average minus the last 3 weekends.

    places needs season, round, place and the column who. Rounds without a finish are skipped. No
    finish in the last 3 weekends? Then we know nothing about the form, so it is 0."""
    parts = []
    for season, here in places.groupby("season"):
        rounds = range(1, int(here["round"].max()) + 1)
        table = here.pivot_table(index="round", columns=who, values="place").reindex(rounds)
        average = table.expanding().mean().shift()                 # shift = without this round
        last = table.rolling(RECENT, min_periods=1).mean().shift()
        both = pd.concat({"average": average.stack(), "last": last.stack()}, axis=1).reset_index()
        both["form"] = (both["average"] - both["last"]).fillna(0)
        parts.append(both.assign(season=season))
    return pd.concat(parts, ignore_index=True)[["season", "round", who, "average", "form"]]


def make_momentum_table(results: pd.DataFrame, finishers_only: bool = True) -> pd.DataFrame:
    """One row per driver per Grand Prix from round 6: the real place, and what we knew before.

    Only cars that reached the finish count, because a broken engine is not form. With
    finishers_only=False every car counts, and a retired car keeps its place at the back."""
    cars = results[results["finished"]] if finishers_only else results
    places = cars[[*RACE, "driver_id", "constructor_id", "position"]].rename(
        columns={"position": "place"}).astype({"place": "float64"})
    table = places
    for name, who in [("driver", "driver_id"), ("team", "constructor_id")]:
        before = before_each_race(places, who).rename(
            columns={"average": f"{name}_average", "form": f"{name}_form"})
        table = table.merge(before, on=[*RACE, who], how="left", validate="many_to_one")
    table = table[table["round"] >= FIRST_ROUND].dropna(subset=MODEL_A)
    return table.sort_values([*RACE, "place"]).reset_index(drop=True)


def guess(table: pd.DataFrame, clues: list[str], seasons=TEST_SEASONS) -> pd.Series:
    """Guess every test season with a model that learned from earlier seasons only."""
    guesses = pd.Series(np.nan, index=table.index)
    for season in seasons:
        past, now = table[table["season"] < season], table[table["season"] == season]
        model = LinearRegression().fit(past[clues], past["place"])
        guesses[now.index] = model.predict(now[clues])
    return guesses


def compare_models(table: pd.DataFrame, simple: list[str], more: list[str],
                   seasons=TEST_SEASONS) -> pd.DataFrame:
    """One row per season: how many places both models are off, and how much better the one with
    more clues is. Above 0 = the extra clue helps."""
    misses = pd.DataFrame({"season": table["season"],
                           "miss_simple": (guess(table, simple, seasons) - table["place"]).abs(),
                           "miss_more": (guess(table, more, seasons) - table["place"]).abs()})
    result = misses.dropna().groupby("season").agg(
        guesses=("miss_simple", "size"), miss_simple=("miss_simple", "mean"),
        miss_more=("miss_more", "mean")).reset_index()
    result["better_by"] = result["miss_simple"] - result["miss_more"]
    return result


def verdict(result: pd.DataFrame, draws: int = 10_000, seed: int = 0) -> dict:
    """The rule from before the test: it helps only if it is better in at least 4 of the 5 seasons
    AND the range stays above 0. The range redraws whole seasons: races in one season are alike."""
    better = result["better_by"].to_numpy()
    dice = np.random.default_rng(seed)
    averages = dice.choice(better, size=(draws, len(better))).mean(axis=1)
    low, high = np.quantile(averages, [0.025, 0.975])
    seasons = int((better > 0).sum())
    return {"better_by": better.mean(), "low": low, "high": high, "seasons_better": seasons,
            "seasons": len(better), "helps": bool(seasons >= 0.8 * len(better) and low > 0)}


def weight_of(table: pd.DataFrame, clues: list[str], clue: str) -> float:
    """The weight of one clue, learned from all seasons. For a form clue: if the last 3 races were
    1 place better than usual, how many places better is the next race?"""
    model = LinearRegression().fit(table[clues], table["place"])
    return -float(model.coef_[clues.index(clue)])


def load_momentum_table(finishers_only: bool = True, silver_root=None) -> pd.DataFrame:
    """make_momentum_table for all seasons in silver."""
    return make_momentum_table(load_results(silver_root=silver_root), finishers_only)
