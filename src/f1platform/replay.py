"""You against the real teams: drive an old race again with your own strategy.

The replay is fair. Everybody gets the same car, the same tyre wear, the same pit lane and the same
safety cars as in the real race. Only the strategy is different:

    seconds lost = tyres + pit stops, with the wear that was really measured in that race

You and the computer only know what we knew BEFORE the race: earlier seasons.
"""
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from f1platform.laps import DRY, RACE
from f1platform.luck import Luck, find_safety_cars, make_plan
from f1platform.pit_stops import DRIVER, add_stops, cost_per_race, measure_stops
from f1platform.pit_wall import check_plan
from f1platform.strategy import Circuit, Knowledge, all_strategies
from f1platform.tyre_wear import PER_LAPS, measure_wear

REPLAY_WEAR = 1.5       # between the wear in the lap times (1) and the wear that teams plan for (2)
FEWEST_DRIVERS = 10
EVERYBODY = 0.9         # this share of the cars stops on one lap: not a normal race
OLD_ENOUGH = 8          # laps: nobody wants to change newer tyres, so then we do not ask

# ---------- What really happened ----------


def real_plans(laps: pd.DataFrame) -> pd.DataFrame:
    """One row per driver who finished a dry race: the tyres and the stop laps.
    A stop only counts when we also see the pit lane in the lap times."""
    laps = add_stops(laps)
    driver = [laps[column] for column in DRIVER]
    in_pits = laps["label"] == "pit stop"
    in_pits |= in_pits.groupby(driver).shift(-1, fill_value=False)
    laps["next_tyre"] = laps["compound"].groupby(driver).shift(-1)
    laps["race_laps"] = laps.groupby(RACE)["lap_number"].transform("max")
    laps["seen"] = laps["stop"] & in_pits & (laps["lap_number"] > 1)
    laps["not_seen"] = laps["stop"] & ~in_pits & (laps["lap_number"] > 1)

    group = laps.groupby(DRIVER)
    plans = group.agg(race_name=("race_name", "first"), circuit_id=("circuit_id", "first"),
                      laps=("lap_number", "max"), race_laps=("race_laps", "first"),
                      first_tyre=("compound", "first"), not_seen=("not_seen", "sum"))
    stops = laps[laps["seen"]].groupby(DRIVER).agg(
        next_tyres=("next_tyre", list), stop_laps=("lap_number", list))
    plans = plans.join(stops).reset_index()
    for column in ["next_tyres", "stop_laps"]:
        plans[column] = [value if isinstance(value, list) else [] for value in plans[column]]
    plans["tyres"] = [[first, *others] for first, others in
                      zip(plans["first_tyre"], plans["next_tyres"], strict=True)]
    finished = plans["laps"] >= plans["race_laps"] - 3
    known = plans["tyres"].map(lambda tyres: set(tyres) <= set(DRY))
    return plans[finished & known].drop(columns=["first_tyre", "next_tyres", "laps"]
                                        ).reset_index(drop=True)


WET = "It rained. Our model only knows dry tyres, so it cannot judge a strategy in the rain."
FREE_TYRES = ("There was a red flag at the start, and the drivers could change tyres for free. Many of "
              "them never had to stop again, so you would not play the same race as they did.")
TOGETHER = ("Nearly all cars changed tyres on the same lap. That happens with a red flag, or when the "
            "whole field must drive through the pit lane. So it was not a normal strategy race.")
NOT_MEASURED = ("We cannot measure the tyre wear or the pit stops of this race well enough, so the "
                "seconds would not be fair.")


def check_races(laps: pd.DataFrame, plans: pd.DataFrame) -> pd.DataFrame:
    """Every race, with the reason why we cannot replay it. No reason = a good race.

    Behind a normal safety car up to 87% of the cars stop on the same lap (France 2022). With a red
    flag it is 94% or more. The rules ask for two different tyres: when many drivers show only one,
    they changed tyres for free during a red flag at the start (Monaco 2024)."""
    wear = measure_wear(laps).set_index(RACE)["wear"].rename("real_wear") / PER_LAPS
    cost = cost_per_race(measure_stops(laps)).set_index(RACE)["cost"].rename("real_cost")
    every = laps.groupby(RACE).agg(
        race_name=("race_name", "first"), circuit_id=("circuit_id", "first"),
        wet=("label", lambda label: (label == "rain race").any()))
    plans = plans.assign(one_tyre=plans["tyres"].map(lambda tyres: len(set(tyres)) < 2))
    races = plans.groupby(RACE).agg(
        race_laps=("race_laps", "first"), drivers=("driver_id", "size"),
        not_seen=("not_seen", "mean"), one_tyre=("one_tyre", "mean"))
    together = plans.explode("stop_laps").dropna(subset=["stop_laps"]).groupby(
        [*RACE, "stop_laps"]).size().groupby(RACE).max()
    races["together"] = together / races["drivers"]
    races = every.join(races).join(wear).join(cost)
    measured = (races[["real_wear", "real_cost", "together"]].notna().all(axis=1)
                & (races["drivers"] >= FEWEST_DRIVERS))
    races["reason"] = np.select(
        [races["wet"], races["not_seen"] >= 0.2, races["one_tyre"] >= 0.2, races["together"] >= EVERYBODY, ~measured],
        [WET, NOT_MEASURED, FREE_TYRES, TOGETHER, NOT_MEASURED], default="")
    return races.drop(columns=["wet", "not_seen", "one_tyre", "together"]).reset_index()


def old_races(laps: pd.DataFrame, plans: pd.DataFrame) -> pd.DataFrame:
    """The races that we can replay."""
    races = check_races(laps, plans)
    races = races[races["reason"] == ""].drop(columns="reason").reset_index(drop=True)
    return races.astype({"race_laps": int, "drivers": int})


# ---------- The replay ----------


@dataclass
class Replay:
    before: Circuit             # what we expected before the race
    real: Circuit               # what the race was really like
    luck: Luck                  # from earlier seasons
    safety_laps: set[int]       # a stop at the end of these laps was cheaper


def make_replay(laps: pd.DataFrame, race: pd.Series, known: Knowledge, luck: Luck) -> Replay:
    """known and luck must come from earlier seasons only."""
    if known.laps["season"].max() >= race["season"]:
        raise ValueError("The computer may only learn from seasons before this race")
    before = known.circuit(race["circuit_id"], int(race["race_laps"]))
    real = replace(before, wear=max(race["real_wear"], 0.005), stop_cost=race["real_cost"])
    this_race = laps[(laps["season"] == race["season"]) & (laps["round"] == race["round"])]
    out = find_safety_cars(this_race)
    safety = {lap for car in out.itertuples()
              for lap in range(car.first_lap, car.first_lap + car.length)}
    return Replay(before, real, luck, safety)


def seconds_lost(replay: Replay, tyres: list[str], stop_laps: list[int]) -> float:
    """The seconds that this strategy costs in the real conditions of the race."""
    circuit, strength = replay.real, replay.real.tyres
    lengths = np.diff([0, *stop_laps, circuit.race_laps])
    on_tyres = sum(
        strength.loc[tyre, "start"] * laps
        + REPLAY_WEAR * circuit.wear * strength.loc[tyre, "wear"] * laps * (laps - 1) / 2
        for tyre, laps in zip(tyres, lengths, strict=True))
    in_pits = sum(circuit.stop_cost - (replay.luck.saved if lap in replay.safety_laps else 0)
                  for lap in stop_laps)
    return float(on_tyres + in_pits)


def next_question(replay: Replay, tyres: list[str], stop_laps: list[int]
                  ) -> tuple[int, list[int]] | None:
    """The first safety car that comes out while you still have to stop.
    Returns the lap, and what your stop laps become if you stop now. None = no question."""
    for lap in sorted(replay.safety_laps):
        done = [stop for stop in stop_laps if stop < lap]
        left = [stop for stop in stop_laps if stop > lap]
        old_enough = lap - max([0, *done]) >= OLD_ENOUGH
        if left and old_enough and lap not in stop_laps:
            changed = [*done, lap, *left[1:]]
            if check_plan(replay.before, tyres, changed) is None:
                return lap, changed
    return None


def computer_drives(replay: Replay) -> tuple[list[str], list[int]]:
    """The computer makes its plan before the race, and may react when a safety car comes out."""
    tyres = all_strategies(replay.before)["tyres"].iloc[0].split(" - ")
    plan = make_plan(replay.before, tyres)
    start, stops = 0, []
    for lap in range(1, replay.before.race_laps):
        stint = len(stops)
        if stint == len(tyres) - 1:
            break
        cheaper = replay.luck.saved if lap in replay.safety_laps else 0.0
        if plan.now[stint][start, lap] - cheaper <= plan.wait[stint][start, lap]:
            stops.append(lap)
            start = lap
    return tyres, stops


def all_drivers(replay: Replay, plans: pd.DataFrame) -> pd.DataFrame:
    """The real strategies of one race, with the seconds they lost in the replay. Best first."""
    lost = [seconds_lost(replay, plan.tyres, plan.stop_laps) for plan in plans.itertuples()]
    return plans.assign(seconds=lost).sort_values("seconds", ignore_index=True)


def nice_name(driver_id: str) -> str:
    return driver_id.replace("_", " ").title()


# ---------- Does the score mean something? ----------


def replay_everything(laps: pd.DataFrame, learned: dict[int, tuple[Knowledge, Luck]]
                      ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Replay every race of the seasons in learned (season -> what we knew before it).
    Returns all drivers, and per race how many drivers the computer beats."""
    plans = real_plans(laps)
    drivers, computer = [], []
    for _, race in old_races(laps, plans).iterrows():
        if race["season"] not in learned:
            continue
        replay = make_replay(laps, race, *learned[race["season"]])
        here = all_drivers(replay, plans[(plans["season"] == race["season"])
                                         & (plans["round"] == race["round"])])
        mine = seconds_lost(replay, *computer_drives(replay))
        computer.append({"season": race["season"], "race_name": race["race_name"],
                         "drivers": len(here), "beaten": int((here["seconds"] > mine).sum())})
        drivers.append(here)
    return pd.concat(drivers, ignore_index=True), pd.DataFrame(computer)


def compare_teammates(drivers: pd.DataFrame, results: pd.DataFrame, fewest_seconds: float = 3
                      ) -> pd.DataFrame:
    """Two drivers, the same car, another strategy: did the better strategy finish in front?
    results needs season, round, driver_id, constructor_id and finish_position."""
    table = drivers.merge(results[[*DRIVER, "constructor_id", "finish_position"]], on=DRIVER)
    pairs = table.merge(table, on=[*RACE, "constructor_id"], suffixes=("_a", "_b"))
    pairs = pairs[pairs["driver_id_a"] < pairs["driver_id_b"]].copy()
    pairs["difference"] = (pairs["seconds_a"] - pairs["seconds_b"]).abs()
    pairs = pairs[pairs["difference"] >= fewest_seconds]
    pairs["better_in_front"] = ((pairs["seconds_a"] < pairs["seconds_b"])
                                == (pairs["finish_position_a"] < pairs["finish_position_b"]))
    return pairs.reset_index(drop=True)
