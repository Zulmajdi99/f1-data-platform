"""Driver or car? Compare teammates: they have (almost) the same car, so mostly the driver is left.

A duel = two teammates in one race weekend. Every duel has two rows, one for each driver, so
"driver_id" is always the one we look at. In every gap, ABOVE 0 = FASTER than the teammate.

    quali_gap_pct   qualifying, in the last part (Q1, Q2 or Q3) where both set a time
    finished_ahead  1 or 0, and empty if one of the two did not reach the finish
    pace_gap_pct    the race, on laps where both had a clean lap

The gaps are percentages, because one second is a lot on a short track and less on a long one.
This is a look back at finished races. It is not a clue for a prediction.
"""
import numpy as np
import pandas as pd

from f1platform.features import load_qualifying
from f1platform.silver import read_silver

SEASONS = range(2021, 2027)
RACE = ["season", "round"]
TEAM = [*RACE, "constructor_id"]
PARTS = ["q1_seconds", "q2_seconds", "q3_seconds"]
FEWEST_LAPS = 10            # fewer clean laps together say nothing about the race pace

# ---------- One row per driver per duel ----------


def reached_finish(results: pd.DataFrame) -> pd.Series:
    """True only if everything agrees: a number as place, a status that says so, and enough laps.

    A car that stops after 90% of the race still gets a place, but it did not reach the finish.
    Jolpica sometimes calls such a car "Finished" (Russell in Australia 2024, Norris in Canada
    2025). But "Finished" with fewer laps than the winner cannot be true: that would be "Lapped"."""
    winner_laps = results.groupby(RACE)["laps"].transform("max")
    impossible = (results["status"] == "Finished") & (results["laps"] < winner_laps)
    return (results["position_text"].str.isdigit()
            & results["status"].str.fullmatch(r"Finished|Lapped|\+\d+ Laps?")
            & ~impossible)


def load_results(seasons=SEASONS, silver_root=None) -> pd.DataFrame:
    """Every driver in every race, with the column finished (see reached_finish)."""
    results = pd.concat([read_silver("jolpica", "results", {"season": season}, silver_root)
                         for season in seasons], ignore_index=True)
    results["finished"] = reached_finish(results)
    return results


def pair_up(table: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Put the numbers of the teammate next to every driver, with _mate behind the name."""
    small = table[[*TEAM, "driver_id", *columns]]
    pairs = small.merge(small, on=TEAM, suffixes=("", "_mate"))
    pairs = pairs[pairs["driver_id"] != pairs["driver_id_mate"]]       # nobody races themselves
    return pairs.rename(columns={"driver_id_mate": "teammate_id"})


def percent_faster(mine: pd.Series, mate: pd.Series) -> pd.Series:
    """80.00 against 80.24 seconds = 0.3% faster."""
    return (mate - mine) / np.minimum(mine, mate) * 100


def quali_duels(qualifying: pd.DataFrame) -> pd.DataFrame:
    """The gap in the last part where both set a time. Q1 is compared with Q1, never with Q3,
    because the track gets faster during qualifying."""
    pairs = pair_up(qualifying, PARTS)
    pairs["quali_gap_pct"] = np.nan
    pairs["quali_part"] = pd.Series(pd.NA, index=pairs.index, dtype="str")
    for part in PARTS:                                 # a later part replaces an earlier one
        gap = percent_faster(pairs[part].astype("float64"), pairs[f"{part}_mate"].astype("float64"))
        both = gap.notna()
        pairs.loc[both, "quali_gap_pct"] = gap[both]
        pairs.loc[both, "quali_part"] = part[:2].upper()
    return pairs[[*TEAM, "driver_id", "teammate_id", "quali_part", "quali_gap_pct"]]


def race_duels(results: pd.DataFrame) -> pd.DataFrame:
    """Who finished ahead? Only if both reached the finish: a broken engine is not the driver."""
    pairs = pair_up(results, ["position", "finished", "points"])
    ahead = (pairs["position"] < pairs["position_mate"]).astype("float64")
    pairs["finished_ahead"] = ahead.where(pairs["finished"] & pairs["finished_mate"])
    return pairs[[*TEAM, "driver_id", "teammate_id", "finished_ahead", "points", "points_mate"]]


def pace_duels(laps: pd.DataFrame) -> pd.DataFrame:
    """The middle gap on the laps where both had a clean lap. The same lap number means the same
    track and about the same fuel. The tyres can be different, so this is the least exact one."""
    clean = laps[laps["label"] == "clean"]
    lap = [*TEAM, "lap_number"]
    pairs = clean[[*lap, "driver_id", "lap_seconds"]].merge(
        clean[[*lap, "driver_id", "lap_seconds"]], on=lap, suffixes=("", "_mate"))
    pairs = pairs[pairs["driver_id"] != pairs["driver_id_mate"]]
    pairs = pairs.rename(columns={"driver_id_mate": "teammate_id"})
    pairs["gap"] = percent_faster(pairs["lap_seconds"], pairs["lap_seconds_mate"])
    duels = pairs.groupby([*TEAM, "driver_id", "teammate_id"])["gap"].agg(
        pace_gap_pct="median", laps_together="size").reset_index()
    return duels[duels["laps_together"] >= FEWEST_LAPS]


def find_duels(results: pd.DataFrame, qualifying: pd.DataFrame, laps: pd.DataFrame
               ) -> pd.DataFrame:
    """The whole duel table. A duel stays in if there was only a qualifying or only a race."""
    keys = [*TEAM, "driver_id", "teammate_id"]
    duels = race_duels(results).merge(quali_duels(qualifying), on=keys, how="outer",
                                      validate="one_to_one")
    duels = duels.merge(pace_duels(laps), on=keys, how="left", validate="one_to_one")
    return duels.sort_values(keys, ignore_index=True)


def load_duels(laps: pd.DataFrame, seasons=SEASONS, silver_root=None) -> pd.DataFrame:
    """Read results and qualifying from silver, and make the duel table."""
    return find_duels(load_results(seasons, silver_root), load_qualifying(seasons, silver_root),
                      laps)


# ---------- Adding the duels up ----------


def middle_with_range(gaps: pd.Series, tries: int = 4_000, seed: int = 1) -> dict[str, float]:
    """The middle gap, and how far it moves when we redraw the race weekends (some twice, some not
    at all). low and high hold 95% of the redraws. If 0 is between them, it can be luck.
    The middle and not the average, because one crash or one wet lap must not decide."""
    values = gaps.dropna().to_numpy(dtype="float64")
    if len(values) == 0:
        return {"middle": np.nan, "low": np.nan, "high": np.nan}
    dice = np.random.default_rng(seed)
    redraws = np.median(values[dice.integers(0, len(values), (tries, len(values)))], axis=1)
    low, high = np.percentile(redraws, [2.5, 97.5])
    return {"middle": float(np.median(values)), "low": float(low), "high": float(high)}


def add_up(duels: pd.DataFrame, by: list[str], fewest: int = 10) -> pd.DataFrame:
    """One row per group (a driver, or a driver in one season). Biggest qualifying gap first.

    faster and ahead count the duels won, next to the number of duels that could be compared."""
    rows = []
    for key, group in duels.groupby(by):
        quali = group["quali_gap_pct"].dropna()
        races = group["finished_ahead"].dropna()
        if len(quali) < fewest:
            continue
        gap = middle_with_range(quali)
        rows.append({
            **dict(zip(by, key, strict=True)),
            "qualifyings": len(quali), "faster": int((quali > 0).sum()),
            "quali_gap_pct": gap["middle"], "low": gap["low"], "high": gap["high"],
            "races": len(races), "ahead": int(races.sum()),
            "pace_gap_pct": group["pace_gap_pct"].median(),
            "can_be_luck": gap["low"] <= 0 <= gap["high"]})
    if not rows:
        raise ValueError(f"nobody has {fewest} qualifying duels")
    return pd.DataFrame(rows).sort_values("quali_gap_pct", ascending=False, ignore_index=True)
