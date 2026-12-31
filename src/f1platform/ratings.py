"""Driver or car, part 3: the chain. Teammates link drivers who never shared a car.

    lap time = the car + the driver

    1. The gaps between teammates give the drivers (the car cancels out).
    2. The pace of a team, minus its drivers, gives the car.

Every number is a percentage of the lap time, and ABOVE 0 = FASTER than an average driver or car.

The driver ratings come from a Gaussian model. Think of springs: every pair of teammates is a
spring that pulls two ratings to their measured gap, and weak springs pull every driver to the
average and to their own rating of last season. With many races a spring is strong. The data
chooses the strength of the weak springs (learn_springs).

This is a look back: the rating of 2023 also uses the duels of later seasons.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from f1platform.laps import field_lap
from f1platform.teammates import PARTS, RACE

FEWEST_TO_TEST = 10         # a hidden pair with fewer duels is luck itself, so it tests nothing
DRAWS = 4_000
PAIR = ["season", "driver_id", "teammate_id"]
# What learn_springs may choose from, in percent of the lap time
AVERAGE = (0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5)     # how far drivers are from the average
YEAR = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3)             # how much a driver changes in a year
SUITS = (0.0, 0.05, 0.1, 0.15, 0.2)                 # a car that suits one of the two drivers

# ---------- Step 1: the drivers ----------


def season_gaps(duels: pd.DataFrame, gap: str) -> pd.DataFrame:
    """One row per pair of teammates per season: the middle gap, and how exact it is.
    noise = the uncertainty of that middle gap. It gets smaller with more duels. One duel also
    counts, as a very weak link: substitutes are sometimes the only link between two teams."""
    one_side = duels[duels["driver_id"] < duels["teammate_id"]].dropna(subset=[gap])
    pairs = one_side.groupby(PAIR)[gap]
    jump = 1.4826 * (one_side[gap] - pairs.transform("median")).abs().median()    # per race
    table = pairs.agg(gap="median", duels="size").reset_index()
    table["noise"] = 1.25 * jump / np.sqrt(table["duels"])
    return table


def find_islands(gaps: pd.DataFrame) -> pd.Series:
    """The number of the network of every driver. Two drivers with different numbers have no chain
    of teammates between them, so we cannot compare them. 0 = the biggest network."""
    group = {driver: driver for driver in pd.unique(gaps[["driver_id", "teammate_id"]].stack())}
    for _ in range(len(group)):
        for driver, mate in zip(gaps["driver_id"], gaps["teammate_id"], strict=True):
            group[driver] = group[mate] = min(group[driver], group[mate])
    names = pd.Series(group)
    order = {name: number for number, name in enumerate(names.value_counts().index)}
    return names.map(order)


def make_springs(who: pd.DataFrame, average: float, year: float) -> np.ndarray:
    """What we believe before we see a duel: drivers are around the average, and the same driver
    in two seasons is alike, but less so when there are more years between them."""
    driver, season = who["driver_id"].to_numpy(), who["season"].to_numpy()
    first = who.groupby("driver_id")["season"].transform("min").to_numpy()
    years = np.minimum(season[:, None], season[None, :]) - first[:, None]
    return (driver[:, None] == driver[None, :]) * (average**2 + year**2 * years)


def who_against_whom(gaps: pd.DataFrame, who: pd.DataFrame) -> np.ndarray:
    """One row per pair: +1 for the driver, -1 for the teammate, 0 for everybody else."""
    place = {key: i for i, key in enumerate(zip(who["driver_id"], who["season"], strict=True))}
    rows = np.zeros((len(gaps), len(who)))
    for i, pair in enumerate(gaps.itertuples()):
        rows[i, place[pair.driver_id, pair.season]] = 1
        rows[i, place[pair.teammate_id, pair.season]] = -1
    return rows


def everybody(gaps: pd.DataFrame) -> pd.DataFrame:
    """Every driver in every season with a duel, sorted."""
    both = [gaps[["driver_id", "season"]],
            gaps[["teammate_id", "season"]].rename(columns={"teammate_id": "driver_id"})]
    return pd.concat(both).drop_duplicates().sort_values(["driver_id", "season"],
                                                         ignore_index=True)


def learn_springs(gaps: pd.DataFrame) -> dict[str, float]:
    """Try every combination, and keep the one that makes the measured gaps most likely."""
    who = everybody(gaps)
    rows, measured = who_against_whom(gaps, who), gaps["gap"].to_numpy()
    best, choice = -np.inf, {}
    for average in AVERAGE:
        for year in YEAR:
            believed = rows @ make_springs(who, average, year) @ rows.T
            for suits in SUITS:
                total = believed + np.diag(gaps["noise"] ** 2 + suits**2)
                score = -0.5 * (np.linalg.slogdet(total)[1]
                                + measured @ np.linalg.solve(total, measured))
                if score > best:
                    best, choice = score, {"average": average, "year": year, "suits": suits}
    return choice


def solve(gaps: pd.DataFrame, who: pd.DataFrame, springs: dict[str, float]
          ) -> tuple[np.ndarray, np.ndarray]:
    """Let the springs find their balance. Returns the ratings and their uncertainty (a matrix,
    because the ratings of teammates move together)."""
    rows = who_against_whom(gaps, who)
    believed = make_springs(who, springs["average"], springs["year"])
    total = rows @ believed @ rows.T + np.diag(gaps["noise"] ** 2 + springs["suits"] ** 2)
    pull = np.linalg.solve(total, rows @ believed).T
    return pull @ gaps["gap"].to_numpy(), believed - pull @ rows @ believed


@dataclass
class Ratings:
    """table: one row per driver per season. draws: 4,000 possible worlds, one column per row of
    the table. All the uncertainty is in the draws."""
    table: pd.DataFrame
    draws: np.ndarray
    springs: dict[str, float]

    def column(self, driver_id: str, season: int) -> np.ndarray:
        """The 4,000 possible ratings of one driver in one season."""
        here = (self.table["driver_id"] == driver_id) & (self.table["season"] == season)
        if not here.any():
            raise KeyError(f"no rating for {driver_id} in {season}")
        return self.draws[:, here.to_numpy()][:, 0]


def add_range(table: pd.DataFrame, draws: np.ndarray, name: str = "rating") -> pd.DataFrame:
    """The average over all worlds, and the range that holds 95% of them."""
    low, high = np.percentile(draws, [2.5, 97.5], axis=0)
    return table.assign(**{name: draws.mean(axis=0), "low": low, "high": high})


def rate_drivers(gaps: pd.DataFrame, seed: int = 1) -> Ratings:
    """A rating for every driver in the biggest network. 0 = the average of all these drivers."""
    island = find_islands(gaps)
    gaps = gaps[gaps["driver_id"].map(island) == 0].reset_index(drop=True)
    springs, who = learn_springs(gaps), everybody(gaps)
    middle, uncertainty = solve(gaps, who, springs)
    draws = np.random.default_rng(seed).multivariate_normal(middle, uncertainty, DRAWS,
                                                            method="eigh")
    draws = draws - draws.mean(axis=1, keepdims=True)
    return Ratings(add_range(who, draws), draws, springs)


def chance_best(ratings: Ratings, season: int) -> pd.DataFrame:
    """The drivers of one season, with the share of the worlds in which they are the best."""
    here = (ratings.table["season"] == season).to_numpy()
    draws = ratings.draws[:, here]
    wins = np.bincount(draws.argmax(axis=1), minlength=draws.shape[1]) / len(draws)
    return ratings.table[here].assign(chance_best=wins).sort_values(
        "rating", ascending=False, ignore_index=True)


def most_improved(ratings: Ratings) -> pd.DataFrame:
    """The change of every driver between two seasons in a row. Biggest step forward first."""
    rows, draws = [], []
    seasons = set(zip(ratings.table["driver_id"], ratings.table["season"], strict=True))
    for driver, season in sorted(seasons):
        if (driver, season - 1) in seasons:
            rows.append({"driver_id": driver, "from": season - 1, "to": season})
            draws.append(ratings.column(driver, season) - ratings.column(driver, season - 1))
    table = add_range(pd.DataFrame(rows), np.array(draws).T, "change")
    table["can_be_luck"] = (table["low"] <= 0) & (table["high"] >= 0)
    return table.sort_values("change", ascending=False, ignore_index=True)


# ---------- The test ----------


def hide_and_guess(gaps: pd.DataFrame) -> pd.DataFrame:
    """Hide all duels of two teammates, and guess their gap from the rest of the chain. Only pairs
    that are still linked in another way can be guessed. The springs are learned again each time,
    so the hidden duels help with nothing."""
    rows = []
    for (driver, mate), hidden in gaps.groupby(["driver_id", "teammate_id"]):
        if hidden["duels"].sum() < FEWEST_TO_TEST:
            continue
        rest = gaps.drop(hidden.index).reset_index(drop=True)
        island = find_islands(rest)
        if island.get(driver, -1) != island.get(mate, -2):
            continue
        who = everybody(gaps)
        guess = who_against_whom(hidden, who) @ solve(rest, who, learn_springs(rest))[0]
        rows.append({"driver_id": driver, "teammate_id": mate, "duels": hidden["duels"].sum(),
                     "real_gap": np.average(hidden["gap"], weights=hidden["duels"]),
                     "guess": np.average(guess, weights=hidden["duels"])})
    table = pd.DataFrame(rows, columns=["driver_id", "teammate_id", "duels", "real_gap", "guess"])
    table["right_driver"] = np.sign(table["real_gap"]) == np.sign(table["guess"])
    return table


# ---------- Step 2: the cars ----------


def quali_pace(qualifying: pd.DataFrame) -> pd.DataFrame:
    """How much faster than the middle of the field, in %. The track gets faster from Q1 to Q3, and
    only the best cars see Q3. So first take that out: compare the drivers who did both parts."""
    parts = []
    for _, race in qualifying.groupby(RACE):
        times = race[PARTS].astype("float64")
        track = pd.Series(1.0, index=PARTS)
        for before, after in zip(PARTS, PARTS[1:], strict=False):
            step = (times[after] / times[before]).median()
            track[after] = track[before] * (step if step > 0 else 1.0)
        best = (times / track).min(axis=1)
        parts.append(race.assign(pace_pct=(best.median() / best - 1) * 100))
    columns = [*RACE, "constructor_id", "driver_id", "pace_pct"]
    return pd.concat(parts)[columns].dropna(subset=["pace_pct"])


def race_pace(laps: pd.DataFrame) -> pd.DataFrame:
    """How much faster than the middle of the field on the same lap, in %. Dry races only."""
    clean = laps[laps["label"] == "clean"].copy()
    clean["pace_pct"] = (field_lap(clean) / clean["lap_seconds"] - 1) * 100
    return clean.groupby([*RACE, "constructor_id", "driver_id"])["pace_pct"].median().reset_index()


def middle_noise(values: pd.Series) -> float:
    """How far the middle of a few races can be off by luck."""
    jump = 1.4826 * (values - values.median()).abs().median()
    return 1.25 * jump / np.sqrt(len(values))


def rate_cars(pace: pd.DataFrame, ratings: Ratings, race_luck: bool = False) -> Ratings:
    """The pace of a team, minus its drivers = the car. One row per team per season. The range
    holds the uncertainty about the drivers, and with race_luck also the luck of the races."""
    usual = pace.groupby(["season", "constructor_id", "driver_id"])["pace_pct"].agg(
        ["median", "size", middle_noise]).reset_index()
    place = {key: i for i, key in enumerate(
        zip(ratings.table["driver_id"], ratings.table["season"], strict=True))}
    usual["place"] = [place.get(key, -1) for key in
                      zip(usual["driver_id"], usual["season"], strict=True)]
    usual = usual[usual["place"] >= 0]

    dice = np.random.default_rng(2)
    rows, draws = [], []
    for (season, team), drivers in usual.groupby(["season", "constructor_id"]):
        rows.append({"season": season, "constructor_id": team})
        without_driver = drivers["median"].to_numpy() - ratings.draws[:, drivers["place"]]
        if race_luck:
            without_driver = without_driver + dice.normal(
                0, drivers["middle_noise"].to_numpy(), without_driver.shape)
        draws.append(np.average(without_driver, axis=1, weights=drivers["size"]))
    table, worlds = pd.DataFrame(rows), np.array(draws).T
    for season in table["season"].unique():             # 0 = the average car of that season
        here = (table["season"] == season).to_numpy()
        worlds[:, here] -= worlds[:, here].mean(axis=1, keepdims=True)
    return Ratings(add_range(table, worlds), worlds, ratings.springs)


def compare_spread(drivers: Ratings, cars: Ratings) -> pd.DataFrame:
    """How far are drivers apart, and how far are cars apart? The usual distance from the average
    (the standard deviation) per season, with a range."""
    rows = []
    for season in sorted(cars.table["season"].unique()):
        for what, ratings in [("driver", drivers), ("car", cars)]:
            here = (ratings.table["season"] == season).to_numpy()
            spread = ratings.draws[:, here].std(axis=1, ddof=1)
            low, high = np.percentile(spread, [2.5, 97.5])
            rows.append({"season": season, "what": what, "spread_pct": spread.mean(),
                         "low": low, "high": high})
    return pd.DataFrame(rows)
