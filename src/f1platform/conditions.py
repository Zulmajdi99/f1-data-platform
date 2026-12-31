"""Driver or car, part 2: is the gap between teammates different in the rain, in the heat, or on
another kind of track?

It uses the duels of teammates.py. Again, ABOVE 0 = FASTER than the teammate.

    wet    laps where both teammates were on rain tyres
    dry    laps in races without any rain tyre
    hot    dry race, track above 40 degrees just before the start
    cold   dry race, track up to 30 degrees

Two questions, and they are not the same:
    1. how_big       Are teammates further apart? (we ignore who is the faster one)
    2. who_changes   Does one driver do better than usual, and is that more than luck?
"""
import numpy as np
import pandas as pd

from f1platform.laps import RAIN, TOO_SLOW
from f1platform.teammates import FEWEST_LAPS, RACE, TEAM, percent_faster

DUEL = [*TEAM, "driver_id", "teammate_id"]
HOT, COLD = 40, 30          # degrees Celsius on the track
FEWEST_RACES = 5            # fewer races say nothing about what is usual
BIGGEST = 3                 # percent. A bigger change is a crash or a broken car, so it stops here
NEARBY = 5                  # a safety car lap is compared with the 5 laps before and after it

# ---------- The race pace, with the same rules for wet and dry ----------


def usable_laps(laps: pd.DataFrame) -> pd.DataFrame:
    """Normal racing laps, wet or dry. The labels of laps.py cannot help here, because they call
    every lap of a wet race "rain race". Left out: lap 1, the first and last lap of every stint
    (the pit stops) and the laps behind a safety car."""
    laps = laps.sort_values([*RACE, "driver_id", "lap_number"], ignore_index=True)
    stint = laps.groupby([*RACE, "driver_id", "stint_number"])["lap_number"]
    pit = (laps["lap_number"] == stint.transform("min")) | (
        laps["lap_number"] == stint.transform("max"))
    good = laps[~pit & (laps["lap_number"] > 1) & laps["lap_seconds"].notna()
                & laps["compound"].notna() & laps["stint_number"].notna()].copy()

    # On a drying track the lap times fall all the time, so "slow" means: slower than the laps
    # nearby, not slower than the whole race
    field = good.groupby([*RACE, "lap_number"])["lap_seconds"].median().rename("field")
    window = 2 * NEARBY + 1
    fastest = field.groupby(level=RACE, group_keys=False).apply(
        lambda race: race.rolling(window, center=True, min_periods=1).min()).rename("fastest")
    good = good.join(field, on=[*RACE, "lap_number"]).join(fastest, on=[*RACE, "lap_number"])
    normal = (good["field"] <= TOO_SLOW * good["fastest"]) & (
        good["lap_seconds"] <= TOO_SLOW * good["field"])
    return good[normal].drop(columns=["field", "fastest"])


def laps_together(laps: pd.DataFrame) -> pd.DataFrame:
    """One row per driver per lap that both teammates can be compared on, with the gap.

    A dry race counts as dry. From a wet race we only use the laps where both were on rain tyres:
    the laps where one is still on slicks say more about the pit wall than about the driver."""
    good = usable_laps(laps)
    good["rain_tyre"] = good["compound"].isin(RAIN)
    rain_race = laps["compound"].isin(RAIN).groupby([laps["season"], laps["round"]]).any()
    good = good.join(rain_race.rename("rain_race"), on=RACE)
    good = good[good["rain_tyre"] | ~good["rain_race"]]
    good["weather"] = np.where(good["rain_tyre"], "wet", "dry")

    lap = [*TEAM, "lap_number"]
    mine = good[[*lap, "driver_id", "weather", "lap_seconds"]]
    pairs = mine.merge(mine.drop(columns="weather"), on=lap, suffixes=("", "_mate"))
    pairs = pairs[pairs["driver_id"] != pairs["driver_id_mate"]]
    pairs = pairs.rename(columns={"driver_id_mate": "teammate_id"})
    pairs["gap"] = percent_faster(pairs["lap_seconds"], pairs["lap_seconds_mate"])
    return pairs.sort_values([*DUEL, "lap_number"], ignore_index=True)


def pace_duels(together: pd.DataFrame) -> pd.DataFrame:
    """The middle gap of every duel on the race track, with weather = "wet" or "dry"."""
    duels = together.groupby([*DUEL, "weather"])["gap"].agg(gap_pct="median", laps="size")
    return duels[duels["laps"] >= FEWEST_LAPS].reset_index()


def shorten_dry(together: pd.DataFrame, seed: int = 1) -> pd.DataFrame:
    """A fair comparison: wet duels have fewer laps, and a middle of few laps jumps around more.
    So keep only a piece of every dry duel, as long as a random wet duel."""
    duels = pace_duels(together)
    wet_laps = duels.loc[duels["weather"] == "wet", "laps"].to_numpy()
    dry = together[together["weather"] == "dry"]
    groups = dry.groupby(DUEL)["gap"]
    place, size = groups.cumcount(), groups.transform("size")

    dice = np.random.default_rng(seed)
    number = dry.groupby(TEAM).ngroup()                 # both sides of a duel get the same piece
    keep = pd.Series(dice.choice(wet_laps, number.max() + 1))[number].to_numpy()
    start = dice.random(number.max() + 1)[number] * np.maximum(size - keep + 1, 1)
    piece = (place >= np.floor(start)) & (place < np.floor(start) + keep)
    return pd.concat([together[together["weather"] == "wet"], dry[piece]], ignore_index=True)


def add_heat(duels: pd.DataFrame, pre_race: pd.DataFrame) -> pd.DataFrame:
    """Add heat = "hot" or "cold" for the dry races. Races in between stay empty."""
    races = pre_race[[*RACE, "track_temp_c"]].drop_duplicates(RACE)
    duels = duels.merge(races, on=RACE, how="left", validate="many_to_one")
    dry = duels["weather"] == "dry"
    duels["heat"] = pd.Series(pd.NA, index=duels.index, dtype="str")
    duels.loc[dry & (duels["track_temp_c"] > HOT), "heat"] = "hot"
    duels.loc[dry & (duels["track_temp_c"] <= COLD), "heat"] = "cold"
    return duels


def add_family(duels: pd.DataFrame, laps: pd.DataFrame, families: pd.Series) -> pd.DataFrame:
    """Add the track family (Fast tracks, Hard braking, Slow corners). France and Portugal have no
    family, so they stay empty."""
    races = laps[[*RACE, "circuit_id"]].drop_duplicates()
    duels = duels.merge(races, on=RACE, how="left", validate="many_to_one")
    duels["family"] = duels["circuit_id"].map(families)
    return duels


# ---------- Question 1: are teammates further apart? ----------


def how_big(duels: pd.DataFrame, condition: str, gap: str = "gap_pct", tries: int = 2_000,
            seed: int = 1) -> pd.DataFrame:
    """The usual SIZE of a gap per group, for example wet and dry. -0.5 and +0.5 are both 0.5.

    low and high: redraw whole races, because all the duels of one race share the same rain."""
    one_side = duels[duels["driver_id"] < duels["teammate_id"]].dropna(subset=[condition, gap])
    dice = np.random.default_rng(seed)
    rows = []
    for name, group in one_side.groupby(condition):
        races = [race.abs().to_numpy() for _, race in group.groupby(RACE)[gap]]
        middles = [np.median(np.concatenate([races[i] for i in
                                             dice.integers(0, len(races), len(races))]))
                   for _ in range(tries)]
        low, high = np.percentile(middles, [2.5, 97.5])
        rows.append({condition: name, "races": len(races), "duels": len(group),
                     "size_pct": group[gap].abs().median(), "low": low, "high": high})
    return pd.DataFrame(rows)


# ---------- Question 2: does one driver change? ----------


def against_usual(duels: pd.DataFrame, gap: str = "gap_pct") -> pd.Series:
    """The gap minus the usual gap of these two teammates in this season. So 0 = as always, and
    a driver with a weak teammate gets no advantage. Empty with fewer than 5 races together."""
    pair = duels.groupby(["season", "driver_id", "teammate_id"])[gap]
    usual = pair.transform("median").where(pair.transform("count") >= FEWEST_RACES)
    return duels[gap] - usual


def compare_groups(changes: np.ndarray, chosen: np.ndarray, fewest: int):
    """changes: one row per driver, one column per race, empty where a driver has no duel.
    chosen: one row per try, True for the races in the group. Everything at once is much faster
    than a loop. Returns the difference and both race counts, per try and driver."""
    known = ~np.isnan(changes)
    values = np.where(known, changes, 0)
    inside, total = chosen @ known.T.astype(float), known.sum(axis=1)
    outside = total - inside
    with np.errstate(divide="ignore", invalid="ignore"):
        sum_in = chosen @ values.T
        difference = sum_in / inside - (values.sum(axis=1) - sum_in) / outside
    difference[(inside < fewest) | (outside < fewest)] = np.nan
    return difference, inside, outside


def how_special(difference: np.ndarray, inside: np.ndarray, outside: np.ndarray) -> np.ndarray:
    """One number per try: how far are the drivers from "as always"? Drivers with more races
    count more. 0 = nobody changes."""
    weight = inside * outside / (inside + outside)
    return np.nanmean(weight * difference ** 2, axis=1)


def who_changes(duels: pd.DataFrame, condition: str, name: str, gap: str = "gap_pct",
                fewest: int = FEWEST_RACES, tries: int = 5_000, seed: int = 1
                ) -> tuple[pd.DataFrame, float]:
    """Who does better than usual when condition == name? Returns the drivers and the luck.

    change = the average in these races minus the average in the other races.
    The luck test: give the name "wet" to random races of the same season, and look how far the
    drivers are apart then. luck = how often the random races look at least as special as the real
    ones. 0.50 is nothing special. Close to 0 means: hard to explain by luck."""
    table = duels.dropna(subset=[condition, gap]).copy()
    table["change"] = against_usual(table, gap).clip(-BIGGEST, BIGGEST)
    table = table.dropna(subset=["change"])
    grid = table.pivot(index="driver_id", columns=RACE, values="change")
    names = table.drop_duplicates(RACE).set_index(RACE)[condition].reindex(grid.columns)
    changes, real = grid.to_numpy(), (names == name).to_numpy(dtype=float)

    difference, inside, outside = compare_groups(changes, real[None, :], fewest)
    enough = ~np.isnan(difference[0])
    if not enough.any():
        raise ValueError(f"nobody has {fewest} races in both groups")

    dice = np.random.default_rng(seed)
    random = np.tile(real, (tries, 1))
    seasons = grid.columns.get_level_values("season")
    for season in seasons.unique():
        here = seasons == season
        random[:, here] = dice.permuted(random[:, here], axis=1)
    by_luck = how_special(*compare_groups(changes, random, fewest))
    luck = (1 + (by_luck >= how_special(difference, inside, outside)[0]).sum()) / (1 + tries)

    drivers = pd.DataFrame({"driver_id": grid.index, "races": inside[0].astype(int),
                            "other_races": outside[0].astype(int), "change": difference[0]})
    return drivers[enough].sort_values("change", ascending=False, ignore_index=True), float(luck)
