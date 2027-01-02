"""Do older seasons help "Driver or car?"? The chain of teammates, with a short and a long memory.

    short = duels from 2021 on        long = duels from 2010 on

The test: hide ALL duels of two teammates, also their old ones, and guess their gap from the rest
of the chain. Both memories must guess the same pairs. Only qualifying, because the race pace
needs lap times that we do not have before 2021.

The rules were fixed on 2 January 2027, before we saw any result. Do not change them afterwards.
"""
import numpy as np
import pandas as pd

from f1platform import history
from f1platform.final_exam import luck_check
from f1platform.old_seasons import MEMORY
from f1platform.ratings import (
    FEWEST_TO_TEST,
    everybody,
    find_islands,
    learn_springs,
    season_gaps,
    solve,
    who_against_whom,
)
from f1platform.teammates import quali_duels

NEED = 14                   # pairs out of 21 where the long memory must be closer
DRIVERS = ["driver_id", "teammate_id"]

# ---------- The two chains ----------


def make_chains(qualifying: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The gaps between teammates per season (see ratings.season_gaps), once per memory."""
    duels = quali_duels(qualifying)
    return {name: season_gaps(duels[duels["season"] >= first], "quali_gap_pct")
            for name, first in MEMORY.items()}


def load_chains() -> dict[str, pd.DataFrame]:
    """Read qualifying since 2010 from data/history and data/silver."""
    return make_chains(history.load_all()[2])


# ---------- The test ----------


def guess_gap(chain: pd.DataFrame, hidden: pd.DataFrame) -> float:
    """Hide every duel of these two drivers, and guess their gap from the rest of the chain.
    Empty if there is no other way from one driver to the other."""
    driver, mate = hidden[DRIVERS].iloc[0]
    rest = chain[(chain["driver_id"] != driver) | (chain["teammate_id"] != mate)]
    rest = rest.reset_index(drop=True)
    island = find_islands(rest)
    if island.get(driver, -1) != island.get(mate, -2):
        return np.nan
    who = everybody(chain)
    guess = who_against_whom(hidden, who) @ solve(rest, who, learn_springs(rest))[0]
    return float(np.average(guess, weights=hidden["duels"]))


def guess_pairs(chains: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per pair with 10 or more duels since 2021: the real gap, and both guesses.
    Above 0 = the driver is faster than the teammate."""
    rows = []
    for (driver, mate), hidden in chains["short"].groupby(DRIVERS):
        if hidden["duels"].sum() < FEWEST_TO_TEST:
            continue
        rows.append({"driver_id": driver, "teammate_id": mate, "duels": hidden["duels"].sum(),
                     "real_gap": np.average(hidden["gap"], weights=hidden["duels"]),
                     **{name: guess_gap(chain, hidden) for name, chain in chains.items()}})
    return pd.DataFrame(rows)


def fair_pairs(pairs: pd.DataFrame) -> pd.DataFrame:
    """The pairs that both memories can guess. Only these count, with how far each one is off.
    better_by ABOVE 0 = the long memory is closer."""
    table = pairs.dropna(subset=list(MEMORY)).reset_index(drop=True)
    for name in MEMORY:
        table[f"{name}_off"] = (table[name] - table["real_gap"]).abs()
    table["better_by"] = table["short_off"] - table["long_off"]
    return table


def marks(fair: pd.DataFrame) -> pd.DataFrame:
    """Per memory: how often it names the faster driver, and how far it is off on average.
    "equal" is the simple guess that teammates are always equally fast."""
    rows = [{"memory": name, "right_driver": int((np.sign(fair[name])
                                                  == np.sign(fair["real_gap"])).sum()),
             "pairs": len(fair), "off": fair[f"{name}_off"].mean()} for name in MEMORY]
    rows.append({"memory": "equal", "pairs": len(fair), "off": fair["real_gap"].abs().mean()})
    return pd.DataFrame(rows).astype({"right_driver": "Int64"})


def verdict(fair: pd.DataFrame) -> dict:
    """The rule: closer in at least 14 of 21 pairs, AND the whole range above 0."""
    closer = int((fair["better_by"] > 0).sum())
    luck = luck_check(fair["better_by"])
    return {"pairs": len(fair), "closer": closer, "better_by": luck["average"],
            "low": luck["low"], "high": luck["high"],
            "long_wins": closer >= NEED and luck["low"] > 0}
