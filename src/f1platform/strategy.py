"""The strategy simulator, part 1: a calm race without safety cars.

    time lost = tyres that are slow when new + tyres that wear + the cost of every stop

It tries every sensible choice of tyres and finds the best laps to stop. Fuel is left out: every
strategy burns the same fuel. Everything it knows comes from earlier races.
"""
from dataclasses import dataclass
from itertools import combinations_with_replacement

import numpy as np
import pandas as pd

from f1platform.laps import DRY, RACE
from f1platform.pit_stops import (
    DRIVER,
    add_stops,
    cost_of_this_circuit,
    cost_per_race,
    measure_stops,
)
from f1platform.tyre_wear import PER_LAPS, blend, measure_wear, take_out_levels

HIDDEN_WEAR = 2.0       # teams stop as if tyres wear twice as fast as the lap times show, because
                        # drivers save their tyres. Learned with practise_factors().
FACTORS = (1.0, 1.25, 1.5, 1.75, 2.0)
MOST_STOPS = 3
USED_BEFORE = 0.15      # a tyre is an option here if it drove 15% of the earlier laps

# ---------- What we learn from earlier races ----------


def tyre_strength(laps: pd.DataFrame) -> pd.DataFrame:
    """One row per tyre, compared with the MEDIUM.
    start: seconds slower (+) or faster (-) when it is new.
    wear:  how fast it wears (1 = like the medium).
    longest: the longest stint as a share of the race (9 of 10 stints were shorter)."""
    clean = laps[laps["label"] == "clean"]
    numbers = pd.DataFrame({"seconds": clean["lap_seconds"]})
    for tyre in DRY:
        numbers[tyre] = clean["tyre_age_laps"] * (clean["compound"] == tyre)
    numbers["soft"] = (clean["compound"] == "SOFT") * 1.0
    numbers["hard"] = (clean["compound"] == "HARD") * 1.0
    race = [clean["season"], clean["round"]]
    fair = take_out_levels(numbers, [[*race, clean["driver_id"]], [*race, clean["lap_number"]]])
    answer, *_ = np.linalg.lstsq(fair[[*DRY, "soft", "hard"]].to_numpy(),
                                 fair["seconds"].to_numpy(), rcond=None)
    wear = pd.Series(answer[:3], index=DRY)

    stints = add_stops(laps)
    race_laps = stints.groupby(RACE)["lap_number"].transform("max")
    share = ((stints["tyre_age_laps"] + 1) / race_laps)[stints["stop"]]
    longest = share.groupby(stints["compound"]).quantile(0.9)
    return pd.DataFrame({"start": [answer[3], 0.0, answer[4]], "wear": wear / wear["MEDIUM"],
                         "longest": longest.reindex(DRY)}, index=DRY)


@dataclass
class Circuit:
    """Everything the simulator needs to know about one race."""
    race_laps: int
    stop_cost: float                # seconds per stop
    wear: float                     # seconds per lap slower, for every lap of age
    tyres: pd.DataFrame             # from tyre_strength
    options: list[str]              # the tyres that teams really use here


@dataclass
class Knowledge:
    """What we know from earlier races. Make it with learn()."""
    laps: pd.DataFrame
    tyres: pd.DataFrame
    wear: pd.DataFrame
    costs: pd.DataFrame

    def circuit(self, circuit_id: str, race_laps: int | None = None) -> Circuit:
        """Put the knowledge about one circuit together. A new circuit gets the averages."""
        exam = pd.DataFrame({"circuit_id": [circuit_id]})
        here = self.laps[self.laps["circuit_id"] == circuit_id]
        if race_laps is None:
            if here.empty:
                raise ValueError(f"{circuit_id} is new, so give race_laps")
            race_laps = here[here["season"] == here["season"].max()]["lap_number"].max()
        used = here.loc[here["compound"].isin(DRY), "compound"].value_counts(normalize=True)
        options = [tyre for tyre in DRY if used.get(tyre, 0) >= USED_BEFORE]
        wear = blend(self.wear, exam).iloc[0] / PER_LAPS
        return Circuit(race_laps=int(race_laps), stop_cost=cost_of_this_circuit(self.costs, exam).iloc[0],
                       wear=max(wear, 0.005), tyres=self.tyres,
                       options=options if len(options) > 1 else list(DRY))


def learn(laps: pd.DataFrame) -> Knowledge:
    return Knowledge(laps, tyre_strength(laps), measure_wear(laps),
                     cost_per_race(measure_stops(laps)))


# ---------- The simulator ----------


def stint_seconds(circuit: Circuit, factor: float) -> dict[str, np.ndarray]:
    """For every tyre: the seconds lost in a stint of 0, 1, 2, ... laps. Too long = impossible."""
    laps = np.arange(circuit.race_laps + 1)
    table = {}
    for tyre in circuit.options:
        start, wear, longest = circuit.tyres.loc[tyre, ["start", "wear", "longest"]]
        lost = start * laps + factor * circuit.wear * wear * laps * (laps - 1) / 2
        possible = (laps >= 1) & (laps <= longest * circuit.race_laps)
        table[tyre] = np.where(possible, lost, np.inf)
    return table


def best_stops(stints: list[np.ndarray]) -> tuple[float, list[int]]:
    """Share the race over the stints in the fastest way. Returns the seconds and the stop laps.

    We add one stint at a time and remember the best way to reach every lap, so we do not need
    to try every combination."""
    size = len(stints[0])
    total, choices = stints[0], []
    for stint in stints[1:]:
        lap, stop = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
        way = np.where(stop <= lap, total[stop] + stint[np.maximum(lap - stop, 0)], np.inf)
        choices.append(way.argmin(axis=1))
        total = way.min(axis=1)
    lap, stop_laps = size - 1, []
    for choice in reversed(choices):
        lap = int(choice[lap])
        stop_laps.insert(0, lap)
    return float(total[-1]), stop_laps


def all_strategies(circuit: Circuit, factor: float = HIDDEN_WEAR) -> pd.DataFrame:
    """Every choice of tyres with its best stop laps, the fastest first.
    At least two different tyres, because the rules of a dry race ask for that.
    In a calm race the order of the tyres does not matter, so we write the softest first."""
    lost = stint_seconds(circuit, factor)
    rows = []
    for stints in range(2, MOST_STOPS + 2):
        for tyres in combinations_with_replacement(circuit.options, stints):
            seconds, stop_laps = best_stops([lost[tyre] for tyre in tyres])
            if len(set(tyres)) > 1 and np.isfinite(seconds):
                rows.append({"tyres": " - ".join(tyres), "stops": stints - 1,
                             "stop_laps": stop_laps,
                             "seconds": seconds + (stints - 1) * circuit.stop_cost})
    table = pd.DataFrame(rows).sort_values("seconds", ignore_index=True)
    table["slower_by"] = table["seconds"] - table["seconds"].min()
    return table.drop(columns="seconds")


def one_stop_curve(circuit: Circuit, first: str, second: str,
                   factor: float = HIDDEN_WEAR) -> pd.Series:
    """How much slower is every possible stop lap than the best one?"""
    lost = stint_seconds(circuit, factor)
    seconds = pd.Series(lost[first] + lost[second][::-1], name="slower_by")
    seconds = seconds[np.isfinite(seconds)]
    return seconds - seconds.min()


# ---------- Compared with the real teams ----------


def what_teams_did(laps: pd.DataFrame) -> pd.DataFrame:
    """One row per dry race: the average number of stops of the drivers who finished."""
    laps = add_stops(laps)
    in_pits = laps["label"] == "pit stop"           # two laps per stop: in and out
    before = in_pits.groupby([laps[column] for column in DRIVER]).shift(1, fill_value=False)
    laps["pit_visit"] = in_pits & ~before
    drivers = laps.groupby([*DRIVER, "circuit_id"]).agg(
        laps=("lap_number", "max"), stops=("pit_visit", "sum")).reset_index()
    drivers["race_laps"] = drivers.groupby(RACE)["laps"].transform("max")
    finished = drivers[drivers["laps"] >= drivers["race_laps"] - 3]
    return finished.groupby([*RACE, "circuit_id"]).agg(
        race_laps=("race_laps", "first"), real_stops=("stops", "mean")).reset_index()


def practise(laps: pd.DataFrame, seasons=(2022, 2023, 2024, 2025)) -> pd.DataFrame:
    """Give advice for every race of these seasons, with knowledge from earlier seasons only.
    One column per factor, and two simple ideas to compare with."""
    real = what_teams_did(laps)
    parts = []
    for season in seasons:
        known, races = learn(laps[laps["season"] < season]), real[real["season"] == season].copy()
        earlier = real[real["season"] < season]
        here = earlier.groupby("circuit_id")["real_stops"].mean()
        races["always one stop"] = 1
        races["same as earlier here"] = races["circuit_id"].map(here).fillna(
            earlier["real_stops"].mean()).round()
        circuits = [known.circuit(race.circuit_id, race.race_laps) for race in races.itertuples()]
        for factor in FACTORS:
            races[factor] = [all_strategies(circuit, factor)["stops"].iloc[0]
                             for circuit in circuits]
        parts.append(races)
    return pd.concat(parts, ignore_index=True)


def practise_factors(advice: pd.DataFrame) -> pd.DataFrame:
    """For every season: choose the factor that fits the earlier seasons best, then use it."""
    off = advice[list(FACTORS)].sub(advice["real_stops"], axis=0).abs()
    rows = []
    for season in sorted(advice["season"].unique())[1:]:
        factor = off[advice["season"] < season].mean().idxmin()
        now = advice[advice["season"] == season]
        rows.append({"season": season, "factor": factor} | {
            name: (now[column] - now["real_stops"]).abs().mean()
            for name, column in [("always one stop", "always one stop"),
                                 ("same as earlier here", "same as earlier here"),
                                 ("simulator, factor 1", 1.0), ("simulator", factor)]})
    return pd.DataFrame(rows).set_index("season")
