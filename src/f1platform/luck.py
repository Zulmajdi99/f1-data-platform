"""The strategy simulator, part 2: safety cars and luck.

We drive the same race thousands of times. Every time we draw from a hat:
    safety cars   how many, when and how long, taken from real earlier races
    tyre wear     a bit more or less than we expect, as in real races
    pit stops     a bit faster or slower, as in real races
Every strategy gets the same luck, so the comparison is fair. The pit wall does not know the
future: it plans for a calm race, and reacts when a safety car comes out.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from f1platform.laps import RACE, TOO_SLOW, usual_lap
from f1platform.pit_stops import add_stops, lap_of_others, measure_stops
from f1platform.strategy import (
    HIDDEN_WEAR,
    Circuit,
    Knowledge,
    all_strategies,
    learn,
    stint_seconds,
    what_teams_did,
)
from f1platform.tyre_wear import PER_LAPS

EXTRA_RACES = 5         # how strongly a circuit with few races is pulled to the average

# ---------- What we learn from earlier races ----------


def find_safety_cars(laps: pd.DataFrame) -> pd.DataFrame:
    """One row per safety car in a dry race: the first lap, and how many laps it stayed.
    We see it in the lap times: the cars outside the pits are 7% slower than usual.
    So virtual safety cars and red flags are in here too. Lap 1 is never counted."""
    dry = add_stops(laps)
    dry["usual"] = usual_lap(dry)
    race = dry.groupby(RACE).agg(circuit_id=("circuit_id", "first"), usual=("usual", "first"),
                                 race_laps=("lap_number", "max"))
    field = lap_of_others(dry).reset_index().join(race, on=RACE)
    slow = field[field["others"] > TOO_SLOW * field["usual"]].copy()
    gap = slow.groupby(RACE)["lap_number"].diff()
    slow["number"] = (gap != 1).groupby([slow["season"], slow["round"]]).cumsum()
    return slow.groupby([*RACE, "circuit_id", "race_laps", "number"])["lap_number"].agg(
        first_lap="min", length="size").reset_index()


def count_safety_cars(laps: pd.DataFrame) -> pd.DataFrame:
    """One row per dry race, also for the races without a safety car."""
    races = add_stops(laps).groupby(RACE)["circuit_id"].first().reset_index()
    found = find_safety_cars(laps).groupby(RACE).size().rename("safety_cars")
    return races.join(found, on=RACE).fillna({"safety_cars": 0})


def expected_safety_cars(counts: pd.DataFrame, circuit_id: str) -> float:
    """The blend again: earlier races here, pulled to the average of all circuits."""
    here = counts.loc[counts["circuit_id"] == circuit_id, "safety_cars"]
    average = counts["safety_cars"].mean()
    return (here.sum() + EXTRA_RACES * average) / (len(here) + EXTRA_RACES)


@dataclass
class Luck:
    """What can go differently in a race. Make it with learn_luck()."""
    counts: pd.DataFrame            # safety cars per race
    safety_cars: pd.DataFrame       # when and how long
    saved: float                    # seconds saved when we stop behind a safety car
    wear_spread: float              # how much the wear differs from what we expect, per lap
    stop_spread: np.ndarray         # how much single stops differ from the usual stop


def learn_luck(laps: pd.DataFrame) -> Luck:
    known = learn(laps)
    stops = measure_stops(laps)
    normal = stops[~stops["safety_car"].astype(bool)]
    behind = stops[stops["safety_car"].astype(bool)]
    usual = normal["cost"].median()
    saved = max(usual - behind["cost"].median(), 0.0) if len(behind) else 0.0

    here = known.wear.groupby("circuit_id")["wear"]
    races, average = here.transform("size"), here.transform("mean")
    # compare every race with the OTHER races on the same circuit
    off = ((known.wear["wear"] - average) * races / (races - 1))[races > 1]
    difference = normal["cost"] - normal.groupby(RACE)["cost"].transform("median")
    return Luck(count_safety_cars(laps), find_safety_cars(laps), saved,
                float(off.abs().median() / 0.6745 / PER_LAPS) if len(off) else 0.0,
                difference.to_numpy())


# ---------- The pit wall ----------


@dataclass
class Plan:
    """For one choice of tyres: how good is it to stop now, and how good is it to wait?
    Both tables are per stint, with [first lap of the stint, lap now]."""
    tyres: list[str]
    now: list[np.ndarray]
    wait: list[np.ndarray]


def make_plan(circuit: Circuit, tyres: list[str], factor: float = HIDDEN_WEAR) -> Plan:
    """Work back from the finish. The plan expects a calm race after this lap."""
    lost, size = stint_seconds(circuit, factor), circuit.race_laps + 1
    start, lap = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
    to_finish = lost[tyres[-1]][::-1]           # the last tyre must reach the finish
    now, wait = [], []
    for tyre in reversed(tyres[:-1]):
        stint = lost[tyre][np.maximum(lap - start, 0)]
        stop = np.where(lap > start, stint + to_finish[lap], np.inf)
        best_from = np.minimum.accumulate(stop[:, ::-1], axis=1)[:, ::-1]
        later = np.hstack([best_from[:, 1:], np.full((size, 1), np.inf)])
        now.insert(0, stop)
        wait.insert(0, later)
        to_finish = best_from.diagonal() + circuit.stop_cost
    return Plan(tyres, now, wait)


def safety_car_curve(circuit: Circuit, luck: Luck, first: str, second: str) -> pd.Series:
    """One stop: a safety car comes out on this lap. How many seconds do we win if we stop now
    and do not wait for the planned lap? Below 0 = stay out."""
    plan = make_plan(circuit, [first, second])
    now, wait = plan.now[0][0], plan.wait[0][0]
    possible = np.flatnonzero(np.isfinite(now) & np.isfinite(wait))
    return pd.Series((wait[possible] - now[possible]) + luck.saved, index=possible, name="win")


# ---------- Drive the race many times ----------


def draw_safety_cars(circuit_id: str, race_laps: int, luck: Luck, races: int,
                     rng: np.random.Generator) -> np.ndarray:
    """A table [race, lap] with True when a safety car is out."""
    out = np.zeros((races, race_laps + 1), dtype=bool)
    if luck.safety_cars.empty:
        return out
    how_many = rng.poisson(expected_safety_cars(luck.counts, circuit_id), races)
    race = np.repeat(np.arange(races), how_many)
    drawn = luck.safety_cars.iloc[rng.integers(len(luck.safety_cars), size=len(race))]
    first = np.ceil(drawn["first_lap"] / drawn["race_laps"] * race_laps).to_numpy(int)
    for later in range(drawn["length"].max()):
        still = (later < drawn["length"].to_numpy()) & (first + later <= race_laps)
        out[race[still], first[still] + later] = True
    return out


def drive(circuit: Circuit, plan: Plan, luck: Luck, safety_car: np.ndarray, wear: np.ndarray,
          stop_luck: np.ndarray, factor: float = HIDDEN_WEAR) -> np.ndarray:
    """The seconds lost in every race with these tyres."""
    races = len(safety_car)
    stint, start, lost = np.zeros(races, int), np.zeros(races, int), np.zeros(races)

    def finish_stint(cars: np.ndarray, tyre: str, lap: int) -> None:
        new, ratio = circuit.tyres.loc[tyre, ["start", "wear"]]
        length = lap - start[cars]
        lost[cars] += new * length + factor * wear[cars] * ratio * length * (length - 1) / 2

    for lap in range(1, circuit.race_laps):
        cheaper = luck.saved * safety_car[:, lap]
        stopping = []                           # first look at all cars, then change the tyres
        for number in range(len(plan.tyres) - 1):
            cars = np.flatnonzero(stint == number)
            now, wait = plan.now[number][start[cars], lap], plan.wait[number][start[cars], lap]
            stopping.append(cars[now - cheaper[cars] <= wait])
        for number, cars in enumerate(stopping):
            finish_stint(cars, plan.tyres[number], lap)
            lost[cars] += circuit.stop_cost - cheaper[cars] + stop_luck[cars, number]
            stint[cars], start[cars] = number + 1, lap
    finish_stint(np.arange(races), plan.tyres[-1], circuit.race_laps)
    return lost


def play(known: Knowledge, luck: Luck, circuit_id: str, race_laps: int | None = None,
         races: int = 5000, strategies: int = 6, seed: int = 7,
         circuit: Circuit | None = None) -> pd.DataFrame:
    """One row per race that we drove, one column per strategy: the seconds lost.
    Give your own circuit for a "what if", for example with a faster pit stop."""
    rng = np.random.default_rng(seed)
    circuit = circuit or known.circuit(circuit_id, race_laps)
    safety_car = draw_safety_cars(circuit_id, circuit.race_laps, luck, races, rng)
    wear = np.maximum(rng.normal(circuit.wear, luck.wear_spread, races), 0)
    stop_luck = rng.choice(luck.stop_spread, size=(races, 3))
    best = all_strategies(circuit)
    # the best strategies, and always the best one of every number of stops
    chosen = best[(best.index < strategies) | ~best["stops"].duplicated()]
    return pd.DataFrame({tyres: drive(circuit, make_plan(circuit, tyres.split(" - ")), luck,
                                      safety_car, wear, stop_luck) for tyres in chosen["tyres"]})


def summary(played: pd.DataFrame) -> pd.DataFrame:
    """Per strategy: how often it is the fastest, and how much it loses against the fastest."""
    behind = played.sub(played.min(axis=1), axis=0)
    return pd.DataFrame({"wins": (played.idxmin(axis=1).value_counts(normalize=True) * 100)
                         .reindex(played.columns, fill_value=0),
                         "usually_behind": behind.mean(), "bad_day": behind.quantile(0.9)}
                        ).sort_values("usually_behind")


def chance_of_stops(played: pd.DataFrame) -> pd.Series:
    """How often is 1, 2 or 3 stops the best?"""
    stops = played.idxmin(axis=1).str.count(" - ")
    return stops.value_counts(normalize=True).reindex([1, 2, 3], fill_value=0.0) * 100


# ---------- Compared with the real races ----------


def practise_luck(laps: pd.DataFrame, seasons=(2023, 2024, 2025), races: int = 1000
                  ) -> pd.DataFrame:
    """For every race, with knowledge from earlier seasons only: the chance of a safety car, and
    the chance that more than one stop is best. Next to it, what really happened."""
    real = what_teams_did(laps)
    parts = []
    for season in seasons:
        past = laps[laps["season"] < season]
        known, luck = learn(past), learn_luck(past)
        now = real[real["season"] == season].merge(
            count_safety_cars(laps[laps["season"] == season]), on=[*RACE, "circuit_id"])
        now["safety_car"] = now["safety_cars"] > 0
        now["more_stops"] = now["real_stops"] >= 1.5
        now["usual_safety_car"] = (luck.counts["safety_cars"] > 0).mean()
        now["usual_more_stops"] = (real.loc[real["season"] < season, "real_stops"] >= 1.5).mean()
        now["chance_safety_car"] = [
            1 - np.exp(-expected_safety_cars(luck.counts, here)) for here in now["circuit_id"]]
        played = [play(known, luck, race.circuit_id, race.race_laps, races)
                  for race in now.itertuples()]
        now["chance_more_stops"] = [1 - chance_of_stops(table)[1] / 100 for table in played]
        circuits = [known.circuit(race.circuit_id, race.race_laps) for race in now.itertuples()]
        now["calm_advice"] = [
            float(all_strategies(circuit)["stops"].iloc[0] > 1) for circuit in circuits]
        now["advice"] = [summary(table).index[0].count(" - ") for table in played]
        parts.append(now)
    return pd.concat(parts, ignore_index=True)
