"""Undercut or overcut: two cars drive close together, and one of them stops first.

    undercut   you stop FIRST and use your fast new tyres to get in front
    overcut    you stop LATER and hope that you lose less than the car that stopped first

Both cars pay for one pit stop, so the pit lane itself does not decide. Two things do:
    the tyres   new tyres against old tyres, for every lap between the two stops
    luck        a slow stop, traffic, a mistake: drawn from thousands of real pairs of cars
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from f1platform.laps import DRY, RACE, field_lap
from f1platform.pit_stops import add_stops
from f1platform.strategy import Circuit, Knowledge, learn

MOST_LAPS = 6           # laps between the two stops
CLOSE = 4               # seconds: closer than this is a duel
TYRES = ["old_tyre", "first_new", "second_new"]

# ---------- The real pairs of cars ----------


def find_pairs(laps: pd.DataFrame) -> pd.DataFrame:
    """Every two cars in a dry race that stopped 1 to 6 laps after each other, without a safety car.

    gain        seconds that the first car won, from the lap of its stop until the lap after
                the stop of the second car. Now both have paid for one stop.
    fair_gain   the same, but as if both cars were equally fast
    gap         seconds between the cars before the stops. Above 0 = the first car was behind"""
    laps = add_stops(laps)
    driver = [laps[column] for column in [*RACE, "driver_id"]]
    slower = (laps["lap_seconds"] - field_lap(laps)).where(laps["label"] == "clean")
    laps["level"] = slower.groupby(driver).transform("median")
    laps["clock"] = laps["lap_seconds"].fillna(0).groupby(driver).cumsum()
    laps["missing"] = laps["lap_seconds"].isna().groupby(driver).cumsum()
    laps["stops"] = laps["stop"].groupby(driver).cumsum()
    laps["new_tyre"] = laps["compound"].groupby(driver).shift(-1)
    calm = (laps["label"] == "safety car").groupby(
        [laps["season"], laps["round"], laps["lap_number"]]).transform("sum") == 0
    laps["safety"] = (~calm).groupby(driver).cumsum()

    now = laps.set_index([*RACE, "driver_id", "lap_number"])[
        ["clock", "missing", "stops", "safety"]]

    def at(pairs: pd.DataFrame, who: str, lap: pd.Series) -> pd.DataFrame:
        """What the clock said for this car at the end of this lap."""
        index = pd.MultiIndex.from_arrays(
            [pairs["season"], pairs["round"], pairs[f"driver_id_{who}"], lap])
        return now.reindex(index).reset_index(drop=True)

    stop = laps.loc[laps["stop"] & (laps["lap_number"] > 1), [
        *RACE, "circuit_id", "driver_id", "lap_number", "tyre_age_laps", "compound", "new_tyre",
        "level"]]
    pairs = stop.merge(stop, on=[*RACE, "circuit_id"], suffixes=("_first", "_second"))
    pairs["laps_between"] = pairs["lap_number_second"] - pairs["lap_number_first"]
    pairs = pairs[pairs["laps_between"].between(1, MOST_LAPS)].reset_index(drop=True)

    before, after = pairs["lap_number_first"] - 1, pairs["lap_number_second"] + 1
    first_0, first_1 = at(pairs, "first", before), at(pairs, "first", after)
    second_0, second_1 = at(pairs, "second", before), at(pairs, "second", after)
    pairs["gain"] = (second_1["clock"] - second_0["clock"]) - (first_1["clock"] - first_0["clock"])
    pairs["fair_gain"] = pairs["gain"] + (
        pairs["level_first"] - pairs["level_second"]) * (pairs["laps_between"] + 2)
    known = (first_0["missing"] == 0) & (second_0["missing"] == 0)
    pairs["gap"] = (first_0["clock"] - second_0["clock"]).where(known)
    # one stop each, every lap time is known, and nobody saw a safety car
    good = ((first_1["stops"] - first_0["stops"] == 1)
            & (second_1["stops"] - second_0["stops"] == 1)
            & (first_1["missing"] == first_0["missing"])
            & (second_1["missing"] == second_0["missing"])
            & (first_1["safety"] == first_0["safety"]) & (pairs["gain"].abs() < 15))
    pairs = pairs.rename(columns={
        "compound_second": "old_tyre", "new_tyre_first": "first_new",
        "new_tyre_second": "second_new"})
    pairs["old_age"] = pairs["tyre_age_laps_second"] - pairs["laps_between"] + 1
    good &= pairs[TYRES].isin(DRY).all(axis=1) & pairs["old_age"].notna()
    return pairs.loc[good & pairs["fair_gain"].notna(), [
        *RACE, "circuit_id", "driver_id_first", "driver_id_second", "lap_number_first",
        "laps_between", "old_age", *TYRES, "gap", "gain", "fair_gain"]].reset_index(drop=True)


# ---------- The model ----------


def tyre_gain(circuit: Circuit, old_tyre: str, old_age: float, first_new: str, second_new: str,
              laps_between: int) -> float:
    """The seconds that the first car wins with its tyres, if both cars are equally fast.
    old_age = the age of the old tyres when the first car has just stopped.

    Here we use the wear that we really see in the lap times, not the hidden wear of the
    strategy: a duel is decided by real lap times."""
    start, wear = circuit.tyres["start"], circuit.tyres["wear"] * circuit.wear
    lap = np.arange(laps_between)
    old = start[old_tyre] + wear[old_tyre] * (old_age + lap)
    new = start[first_new] + wear[first_new] * lap
    # one lap more, because then the second car has new tyres too
    last = start[second_new] - start[first_new] - wear[first_new] * laps_between
    return float((old - new).sum() + last)


@dataclass
class Duels:
    """What we learned from the real pairs: luck[n] = real gain minus tyre gain, n laps between."""
    luck: dict[int, np.ndarray]


def add_tyre_gain(known: Knowledge, pairs: pd.DataFrame) -> pd.DataFrame:
    circuits = {here: known.circuit(here, 60) for here in pairs["circuit_id"].unique()}
    return pairs.assign(tyre_gain=[
        tyre_gain(circuits[pair.circuit_id], pair.old_tyre, pair.old_age, pair.first_new,
                  pair.second_new, pair.laps_between) for pair in pairs.itertuples()])


def learn_duels(known: Knowledge, pairs: pd.DataFrame) -> Duels:
    pairs = add_tyre_gain(known, pairs)
    luck = pairs["fair_gain"] - pairs["tyre_gain"]
    return Duels({laps: values.to_numpy() for laps, values in luck.groupby(pairs["laps_between"])})


def chance_first(duels: Duels, gain: float, gap: float, laps_between: int) -> float:
    """The chance that the first car is in front after both stops. gap > 0 = it was behind."""
    return float((gain + duels.luck[laps_between] > gap).mean())


def compare_moves(circuit: Circuit, duels: Duels, gap: float, tyre: str, age: int, new_tyre: str,
                  laps_between: int) -> pd.DataFrame:
    """You are behind. What happens if you stop first (undercut), or later (overcut)?
    Both cars have the same tyres now, and take the same new tyres."""
    gain = tyre_gain(circuit, tyre, age, new_tyre, new_tyre, laps_between)
    usual = gain + float(np.median(duels.luck[laps_between]))
    return pd.DataFrame({
        "chance": [chance_first(duels, gain, gap, laps_between),
                   1 - chance_first(duels, gain, -gap, laps_between)],
        "seconds_won": [usual, -usual], "gap_after": [gap - usual, gap + usual],
    }, index=["undercut", "overcut"])


# ---------- Compared with the real duels ----------


def practise_duels(laps: pd.DataFrame, seasons=(2024, 2025)) -> pd.DataFrame:
    """Every real duel of these seasons, with the chance we gave from earlier seasons only.
    We know the gap from 2023 on, because the older data has no time for lap 1."""
    pairs = find_pairs(laps)
    pairs["move"] = np.where(pairs["gap"] > 0, "undercut", "overcut")
    pairs["worked"] = np.where(pairs["gap"] > 0, pairs["gain"] > pairs["gap"],
                               pairs["gain"] < pairs["gap"])
    parts = []
    for season in seasons:
        past = pairs[pairs["season"] < season]
        known = learn(laps[laps["season"] < season])
        duels = learn_duels(known, past)
        now = add_tyre_gain(known, pairs[(pairs["season"] == season)
                                         & (pairs["gap"].abs() < CLOSE)])
        first = np.array([chance_first(duels, pair.tyre_gain, pair.gap, pair.laps_between)
                          for pair in now.itertuples()])
        now["chance"] = np.where(now["move"] == "undercut", first, 1 - first)
        now["usual"] = now["move"].map(
            past[past["gap"].abs() < CLOSE].groupby("move")["worked"].mean())
        parts.append(now)
    return pd.concat(parts, ignore_index=True)


def score_duels(exam: pd.DataFrame) -> pd.DataFrame:
    """Per move: how often it worked, what we said, and the miss of the chances (lower = better)."""
    worked = exam["worked"].astype(float)
    table = exam.assign(worked=worked, miss_usual=(exam["usual"] - worked) ** 2,
                        miss=(exam["chance"] - worked) ** 2).groupby("move")
    return table.agg(duels=("worked", "size"), worked=("worked", "mean"),
                     we_said=("chance", "mean"), miss_usual=("miss_usual", "mean"),
                     miss=("miss", "mean")).loc[["undercut", "overcut"]]


def chance_curve(circuit: Circuit, duels: Duels, tyre: str, age: int, new_tyre: str,
                 laps_between: int) -> pd.DataFrame:
    """The chance of both moves for every gap from 0 to 6 seconds, ready to draw."""
    parts = []
    for gap in np.arange(0, 6.1, 0.25):
        moves = compare_moves(circuit, duels, gap, tyre, age, new_tyre, laps_between)
        parts.append(moves.assign(gap=gap).rename_axis("move").reset_index())
    return pd.concat(parts, ignore_index=True)
