"""The lap table for the AI Race Engineer: one row per lap, with a label that says if we can use it.

The model stands at the END OF THE CURRENT LAP. It may know everything up to that moment, and
nothing about the laps that follow.

Two ways to look at a lap time:
    naive_seconds   against the usual lap of the race. Fuel and tyres are mixed up.
    fair_seconds    against the other cars on the SAME lap. They have about the same fuel and
                    the same track, so mostly the tyre is left.
Both use the whole race, so they explain the past. They are never clues for a prediction, and
they are not saved in the table.
"""
from pathlib import Path

import pandas as pd
from sqlalchemy import Engine, and_, select

from f1platform.checks import check_between, check_not_null, check_unique, raise_if_failed
from f1platform.report import EmptyWarehouseError
from f1platform.settings import settings
from f1platform.tables import (
    dim_circuit,
    dim_driver,
    dim_race,
    dim_team,
    fact_lap,
    fact_pit_stop,
)

KEYS = ["season", "round", "race_name", "circuit_id", "driver_id", "constructor_id", "lap_number"]
RACE = ["season", "round"]
DRY = ["SOFT", "MEDIUM", "HARD"]
RAIN = ["INTERMEDIATE", "WET"]
TOO_SLOW = 1.07             # 7% slower than the usual lap of the race
LABELS = ["clean", "first lap", "no time", "no tyre", "pit stop", "rain race", "safety car",
          "slow lap"]

LAPS_PATH = settings.data_dir / "features" / "laps.parquet"

# ---------- Reading ----------


def load_laps(engine: Engine) -> pd.DataFrame:
    """Every lap in the warehouse, with True in pit_in when the driver stopped on that lap."""
    same_lap = and_(fact_pit_stop.c.race_key == fact_lap.c.race_key,
                    fact_pit_stop.c.driver_key == fact_lap.c.driver_key,
                    fact_pit_stop.c.lap_number == fact_lap.c.lap_number)
    joined = (fact_lap
              .join(dim_race, fact_lap.c.race_key == dim_race.c.race_key)
              .join(dim_circuit, dim_race.c.circuit_key == dim_circuit.c.circuit_key)
              .join(dim_driver, fact_lap.c.driver_key == dim_driver.c.driver_key)
              .join(dim_team, fact_lap.c.team_key == dim_team.c.team_key)
              .outerjoin(fact_pit_stop, same_lap))
    query = (
        select(dim_race.c.season, dim_race.c.round, dim_race.c.race_name,
               dim_circuit.c.circuit_id, dim_driver.c.driver_id, dim_team.c.constructor_id,
               fact_lap.c.lap_number, fact_lap.c.compound, fact_lap.c.tyre_age_laps,
               fact_lap.c.stint_number, fact_lap.c.is_pit_out_lap, fact_lap.c.lap_seconds,
               fact_pit_stop.c.lap_number.is_not(None).label("pit_in"))
        .select_from(joined)
        .order_by(dim_race.c.season, dim_race.c.round, dim_driver.c.driver_id,
                  fact_lap.c.lap_number)
    )
    with engine.connect() as connection:
        return pd.DataFrame(connection.execute(query).mappings().all())


# ---------- The labels ----------


def usual_lap(df: pd.DataFrame) -> pd.Series:
    """The middle clean lap time of the race, on every row of that race."""
    return df["lap_seconds"].where(df["label"] == "clean").groupby(
        [df["season"], df["round"]]).transform("median")


def field_lap(df: pd.DataFrame) -> pd.Series:
    """The middle clean lap time of all cars on the same lap number."""
    return df["lap_seconds"].where(df["label"] == "clean").groupby(
        [df["season"], df["round"], df["lap_number"]]).transform("median")


def label_laps(df: pd.DataFrame) -> pd.DataFrame:
    """Give every lap one label. Nothing is deleted. The first rule that fits wins."""
    df = df.sort_values([*RACE, "driver_id", "lap_number"], ignore_index=True)
    driver = [df["season"], df["round"], df["driver_id"]]
    pit_in = df["pit_in"].astype(bool)
    after_stop = pit_in.groupby(driver).shift(1, fill_value=False)
    out_lap = df["is_pit_out_lap"].astype("boolean").fillna(False).astype(bool)
    rain_race = df["compound"].isin(RAIN).groupby([df["season"], df["round"]]).transform("any")
    df["label"] = "clean"

    def put(label: str, laps: pd.Series) -> None:
        df.loc[laps & (df["label"] == "clean"), "label"] = label

    put("first lap", df["lap_number"] == 1)
    put("no time", df["lap_seconds"].isna())
    put("rain race", rain_race)
    put("no tyre", ~df["compound"].isin(DRY) | df["tyre_age_laps"].isna())
    put("pit stop", pit_in | after_stop | out_lap)
    usual = usual_lap(df)
    put("safety car", field_lap(df) > TOO_SLOW * usual)     # everybody was slow on this lap
    put("slow lap", df["lap_seconds"] > TOO_SLOW * usual)   # only this driver was slow
    return df


def make_laps(engine: Engine) -> pd.DataFrame:
    """The whole lap table: what is known at the end of the lap, the lap time and the label."""
    laps = load_laps(engine)
    if laps.empty:
        raise EmptyWarehouseError("the warehouse has no laps")
    return label_laps(laps).drop(columns=["pit_in", "is_pit_out_lap"])


# ---------- Looking at tyre wear ----------


def compare_laps(laps: pd.DataFrame) -> pd.DataFrame:
    """Only the clean laps, with naive_seconds and fair_seconds. Above 0 = slower."""
    clean = laps[laps["label"] == "clean"].copy()
    clean["naive_seconds"] = clean["lap_seconds"] - usual_lap(clean)
    against_field = clean["lap_seconds"] - field_lap(clean)
    own_level = against_field.groupby(          # a fast car is always ahead of the field
        [clean["season"], clean["round"], clean["driver_id"]]).transform("median")
    clean["fair_seconds"] = against_field - own_level
    return clean


def by_tyre_age(clean: pd.DataFrame, seconds: str, step: int = 5, oldest: int = 30,
                fewest: int = 500) -> pd.DataFrame:
    """The average of naive_seconds or fair_seconds per tyre, in groups of 5 laps of age."""
    clean = clean[clean["tyre_age_laps"] < oldest]
    age = clean["tyre_age_laps"].astype(int) // step * step
    groups = clean.groupby([age, "compound"])[seconds]
    table = groups.mean().where(groups.size() >= fewest).unstack()
    return table.reindex(columns=DRY)


# ---------- Checks and saving ----------


def check_labels(df: pd.DataFrame) -> list[str]:
    unknown = set(df["label"]) - set(LABELS)
    return [f"unknown labels: {sorted(unknown)}"] if unknown else []


def check_enough_clean(df: pd.DataFrame, least: float = 0.3) -> list[str]:
    """A dry race needs enough clean laps, or a rule throws away too much."""
    race = [df["season"], df["round"]]
    rainy = (df["label"] == "rain race").groupby(race).transform("any")
    dry = df[~rainy]
    share = (dry["label"] == "clean").groupby([dry["season"], dry["round"]]).mean()
    bad = share[share < least]
    return [f"races with few clean laps: {bad.head(3).round(2).to_dict()}"] if len(bad) else []


def check_laps(df: pd.DataFrame) -> dict[str, list[str]]:
    """Run every rule. Returns {rule description: list of problems}."""
    clean = df[df["label"] == "clean"]
    return {
        "one row per driver per lap": check_unique(df, [*RACE, "driver_id", "lap_number"]),
        "keys and label filled": check_not_null(df, [*KEYS, "label"]),
        "only known labels": check_labels(df),
        "clean laps have a time, tyre and age": check_not_null(
            clean, ["lap_seconds", "compound", "tyre_age_laps"]),
        "clean laps take 50..150 seconds": check_between(clean, "lap_seconds", 50, 150),
        "tyre age 0..80 laps": check_between(df, "tyre_age_laps", 0, 80),
        "dry races have enough clean laps": check_enough_clean(df),
    }


def save_laps(df: pd.DataFrame, path: Path | None = None) -> Path:
    """Check the table, then save it. Writes nothing if any check fails."""
    path = path or LAPS_PATH
    raise_if_failed(check_laps(df), "features")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)
    return path


def read_laps(path: Path | None = None) -> pd.DataFrame:
    """The saved lap table. No database needed."""
    return pd.read_parquet(path or LAPS_PATH)
