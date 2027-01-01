"""The dice for one race: strength + luck + the chance not to finish.

A finishing place becomes a score: 0 = the middle of the field, and higher = better. The step from
place 1 to 2 is bigger (0.52) than the step from 10 to 11 (0.13), because the middle is crowded.

    score in a race = strength of the car + strength of the driver     the same in every race
                    + luck of the team that day + luck of the driver    new in every race

Cutoff: after a race weekend. The sizes of the dice come from earlier seasons only.
"""
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np
import pandas as pd
from scipy.linalg import solve_triangular
from scipy.optimize import minimize

RACE = ["season", "round"]
THROWS = 10_000

# ---------- From places to scores ----------


def add_scores(results: pd.DataFrame) -> pd.DataFrame:
    """Only the cars that reached the finish, with their score. 0 = the middle of the finishers."""
    cars = results[results["finished"]].copy()
    place = cars.groupby(RACE)["position"].rank()
    many = cars.groupby(RACE)["position"].transform("size")
    share_behind = 1 - (place - 0.5) / many
    cars["score"] = share_behind.astype("float64").map(NormalDist().inv_cdf)
    return cars[[*RACE, "driver_id", "constructor_id", "position", "score"]].reset_index(drop=True)


# ---------- How big are the dice? ----------


@dataclass
class Dice:
    """Every size is a usual distance (standard deviation), in score points."""
    car: float              # how far apart the cars are
    driver: float           # how far apart the drivers are
    team_luck: float        # a good or a bad day for the whole team
    driver_luck: float      # a good or a bad day for one driver
    car_change: float       # how much a car gets better or worse in half a season
    not_finish: float       # the chance not to reach the finish


def same(names: pd.Series, others: pd.Series | None = None) -> np.ndarray:
    """1 where two rows have the same name, and 0 elsewhere."""
    others = names if others is None else others
    return (names.to_numpy()[:, None] == others.to_numpy()[None, :]).astype(float)


def who_shares_what(cars: pd.DataFrame) -> list[np.ndarray]:
    """Which rows share a team, a driver, or a team on the same day? And every row with itself."""
    team = same(cars["constructor_id"])
    return [team, same(cars["driver_id"]), team * same(cars["round"]), np.eye(len(cars))]


def spread(shared: list[np.ndarray], sizes: list[float]) -> np.ndarray:
    """How strongly the scores of two rows go together (the covariance)."""
    return sum(size**2 * part for size, part in zip(sizes, shared, strict=True))


def learn_sizes(scores: pd.DataFrame) -> list[float]:
    """The four sizes that explain the scores of the earlier seasons best (maximum likelihood).

    One team in one season at a time, because small tables are much faster. So here a driver who
    changes teams during a season counts as a new driver."""
    teams = [(who_shares_what(part), part["score"].to_numpy())
             for _, part in scores.groupby(["season", "constructor_id"])]

    def surprise(logs):
        total = 0.0
        for shared, score in teams:
            triangle = np.linalg.cholesky(spread(shared, np.exp(logs)))
            left = solve_triangular(triangle, score, lower=True)
            total += np.log(np.diag(triangle)).sum() + (left @ left) / 2
        return total
    best = minimize(surprise, np.log([0.6, 0.3, 0.3, 0.5]), method="L-BFGS-B",
                    bounds=[(np.log(0.01), np.log(3))] * 4)
    return [float(size) for size in np.exp(best.x)]


def compare_halves(scores: pd.DataFrame, team_luck: float, driver_luck: float) -> pd.DataFrame:
    """Every team in the first and the second half of a season: the jump in score, and how much
    of it (squared) we expect from luck alone."""
    tables = []
    for _, season in scores.groupby("season"):
        half = season["round"] > season["round"].max() / 2
        per_race = season.groupby(["constructor_id", half, "round"])["score"].agg(["mean", "size"])
        luck = team_luck**2 + driver_luck**2 / per_race["size"]
        halves = per_race["mean"].groupby(level=[0, 1]).mean().unstack()
        races = luck.groupby(level=[0, 1]).size().unstack()
        noise = (luck.groupby(level=[0, 1]).sum().unstack() / races**2).sum(axis=1)
        tables.append(pd.DataFrame({"jump": halves[True] - halves[False], "noise": noise}))
    return pd.concat(tables)


def learn_change(scores: pd.DataFrame, team_luck: float, driver_luck: float) -> float:
    """The usual change of a car in half a season. Some of every jump is only luck, so we take
    that away. What is left is a car that really changed."""
    halves = compare_halves(scores, team_luck, driver_luck)
    return float(np.sqrt(max((halves["jump"]**2 - halves["noise"]).mean(), 0)))


def learn_jumps(results: pd.DataFrame, dice: Dice) -> np.ndarray:
    """A bag with the real jumps of all cars in earlier seasons, also the rare big ones.

    Real jumps also contain luck, so we make them smaller until their usual size is car_change.
    Every jump is in the bag twice, up and down, so no car gets better on average."""
    halves = compare_halves(add_scores(results), dice.team_luck, dice.driver_luck)
    jumps = halves["jump"].dropna().to_numpy()
    jumps = np.concatenate([jumps, -jumps])
    return jumps * dice.car_change / np.sqrt((jumps**2).mean())


def learn_dice(results: pd.DataFrame) -> Dice:
    """Learn everything from the seasons in results. Give only EARLIER seasons."""
    scores = add_scores(results)
    car, driver, team_luck, driver_luck = learn_sizes(scores)
    return Dice(car, driver, team_luck, driver_luck,
                learn_change(scores, team_luck, driver_luck),
                float(1 - results["finished"].astype(bool).mean()))


# ---------- How strong is everybody now? ----------


@dataclass
class Strength:
    """What we know about every driver (in their car) after a round."""
    table: pd.DataFrame         # driver_id, constructor_id, strength, low, high (best first)
    average: np.ndarray         # the same order as the table
    doubt: np.ndarray           # how unsure we are, and which drivers go together (covariance)


def rate(season: pd.DataFrame, dice: Dice) -> Strength:
    """The strength of car + driver after the last round in season (rows of ONE season).

    With few races we do not trust the results yet, so the strength stays close to 0."""
    scores = add_scores(season)
    now = season[season["round"] == season["round"].max()]          # who is in which car now
    now = now[["driver_id", "constructor_id"]].reset_index(drop=True)

    def together(one, two):
        return (dice.car**2 * same(one["constructor_id"], two["constructor_id"])
                + dice.driver**2 * same(one["driver_id"], two["driver_id"]))
    sizes = [dice.car, dice.driver, dice.team_luck, dice.driver_luck]
    link = np.linalg.solve(spread(who_shares_what(scores), sizes), together(scores, now)).T
    average = link @ scores["score"].to_numpy()
    doubt = together(now, now) - link @ together(scores, now)
    wide = 1.96 * np.sqrt(np.diag(doubt))
    table = now.assign(strength=average, low=average - wide, high=average + wide)
    order = np.argsort(-average, kind="stable")
    return Strength(table.iloc[order].reset_index(drop=True), average[order],
                    doubt[np.ix_(order, order)])


def draw_strengths(strength: Strength, dice: Dice, throws: int, random, halves: float = 0.0,
                   jumps: np.ndarray | None = None) -> np.ndarray:
    """One possible strength per driver per game, because we never know it exactly.

    halves = how many half seasons the cars still have to change (0 = the next race).
    jumps = a bag with real jumps (learn_jumps) to draw the change from."""
    many = len(strength.average)
    base = random.multivariate_normal(strength.average, strength.doubt, throws, method="eigh")
    teams, team = np.unique(strength.table["constructor_id"], return_inverse=True)
    size = (throws, len(teams))
    change = (random.normal(0, dice.car_change, size) if jumps is None
              else random.choice(jumps, size)) * np.sqrt(halves)
    return base + change[:, team].reshape(throws, many)


# ---------- Throw them ----------


def throw_race(strengths: np.ndarray, team: np.ndarray, dice: Dice, random) -> np.ndarray:
    """One race in every game. Gives the place of every driver, and 0 = did not finish."""
    throws, many = strengths.shape
    good_day = random.normal(0, dice.team_luck, (throws, team.max() + 1))[:, team]
    score = strengths + good_day + random.normal(0, dice.driver_luck, (throws, many))
    out = random.random((throws, many)) < dice.not_finish
    score[out] = -np.inf
    place = (-score).argsort(axis=1).argsort(axis=1) + 1
    return np.where(out, 0, place)


def next_race(strength: Strength, dice: Dice, throws: int = THROWS, seed: int = 0) -> pd.DataFrame:
    """Throw the next race many times. win, podium and points = how often, from 0 to 1."""
    random = np.random.default_rng(seed)
    team = np.unique(strength.table["constructor_id"], return_inverse=True)[1]
    places = throw_race(draw_strengths(strength, dice, throws, random), team, dice, random)

    def often(last):
        return ((places >= 1) & (places <= last)).mean(axis=0)
    return strength.table[["driver_id", "constructor_id", "strength"]].assign(
        win=often(1), podium=often(3), points=often(10), out=(places == 0).mean(axis=0))


# ---------- Are the chances honest? ----------


def check_next_races(results: pd.DataFrame, seasons=range(2022, 2027), first_round: int = 3,
                     throws: int = 2_000) -> pd.DataFrame:
    """Go back to every round, guess the next Grand Prix, and write down what really happened.

    simple = how often this driver was on the podium so far this season."""
    rows = []
    for season in seasons:
        dice = learn_dice(results[results["season"] < season])
        year = results[results["season"] == season]
        for number in range(first_round, int(year["round"].max())):
            past, real = year[year["round"] <= number], year[year["round"] == number + 1]
            guess = next_race(rate(past, dice), dice, throws, seed=number)
            real = real.assign(on_podium=(real["position"] <= 3), won=real["position"] == 1)
            guess = guess.merge(real[["driver_id", "on_podium", "won"]], on="driver_id")
            so_far = (past["position"] <= 3).groupby(past["driver_id"]).mean()
            guess["simple"] = guess["driver_id"].map(so_far).astype("float64")
            rows.append(guess.assign(season=season, round=number + 1))
    return pd.concat(rows, ignore_index=True)


def said_and_happened(checks: pd.DataFrame, said: str = "podium", happened: str = "on_podium"
                      ) -> pd.DataFrame:
    """Put chances that are alike together. Honest = said and happened are about the same."""
    groups = pd.cut(checks[said], [0, 0.05, 0.2, 0.4, 0.6, 0.8, 1], include_lowest=True)
    table = checks.groupby(groups, observed=True).agg(
        how_many=(said, "size"), said=(said, "mean"), happened=(happened, "mean"))
    return table.rename_axis("group").reset_index()


def misses(checks: pd.DataFrame) -> pd.DataFrame:
    """The average squared miss of the podium chances per season. Lower = better."""
    real = checks["on_podium"].astype(float)
    table = pd.DataFrame({"season": checks["season"], "miss_dice": (checks["podium"] - real)**2,
                          "miss_simple": (checks["simple"] - real)**2})
    table = table.groupby("season").mean().reset_index()
    table["better_by"] = table["miss_simple"] - table["miss_dice"]
    return table
