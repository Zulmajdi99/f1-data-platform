"""The feature table for machine learning: what did we know just BEFORE each race started?

One row = one driver in one race. There are three kinds of columns:
    KEYS       which race and which driver (to find a row, not to learn from)
    FEATURES   the clues, all of them known before the start
    ANSWERS    what really happened, which the model must learn to predict

The one rule: nothing from the race itself may end up in a clue. That is called data leakage.
Empty values stay empty here. Each model decides later what to do with them.
"""
from collections.abc import Iterable
from pathlib import Path

import pandas as pd
from sqlalchemy import Engine, select

from f1platform.checks import (
    check_between,
    check_group_size,
    check_not_null,
    check_unique,
    raise_if_failed,
)
from f1platform.dimensions import seasons_in_silver
from f1platform.report import EmptyWarehouseError
from f1platform.settings import settings
from f1platform.silver import read_silver
from f1platform.sources import timing_source
from f1platform.tables import dim_circuit, dim_driver, dim_race, dim_team, fact_race_result

KEYS = ["season", "round", "race_name", "circuit_id", "driver_id", "constructor_id"]
FEATURES = ["grid", "pit_lane_start", "quali_position", "quali_gap_pct",
            "driver_form", "team_form", "championship_place",
            "air_temp_c", "track_temp_c", "rain_before_start"]
ANSWERS = ["finish_position", "podium"]

RACE = ["season", "round"]
FORM_RACES = 5              # "form" = the average finish of the last 5 races
RAIN_MINUTES = 15           # "rain before the start" = rain in the last 15 minutes

PRE_RACE_PATH = settings.data_dir / "features" / "pre_race.parquet"

# ---------- Reading ----------


def load_results(engine: Engine) -> pd.DataFrame:
    """Every driver in every race, from PostgreSQL, oldest race first."""
    query = (
        select(dim_race.c.season, dim_race.c.round, dim_race.c.race_name,
               dim_circuit.c.circuit_id, dim_driver.c.driver_id, dim_team.c.constructor_id,
               fact_race_result.c.grid, fact_race_result.c.position, fact_race_result.c.points)
        .select_from(fact_race_result.join(dim_race).join(dim_circuit)
                     .join(dim_driver).join(dim_team))
        .order_by(dim_race.c.season, dim_race.c.round, fact_race_result.c.position)
    )
    with engine.connect() as connection:
        return pd.DataFrame(connection.execute(query).mappings().all())


def load_qualifying(seasons: Iterable[int], silver_root=None) -> pd.DataFrame:
    """Qualifying is not in PostgreSQL, so it comes from silver."""
    return pd.concat([read_silver("jolpica", "qualifying", {"season": season}, silver_root)
                      for season in seasons], ignore_index=True)


def load_weather(seasons: Iterable[int], silver_root=None) -> pd.DataFrame:
    """One row per race: the weather just before the planned start."""
    rows = []
    for season in seasons:
        races = read_silver("crosswalk", "races", {"season": season}, silver_root)
        for race in races.itertuples():
            readings = read_silver(timing_source(season), "weather",
                                   {"year": season, "session_key": race.session_key}, silver_root)
            rows.append({"season": season, "round": race.round,
                         **weather_before(readings, race.openf1_start_utc)})
    return pd.DataFrame(rows)


# ---------- The clues ----------


def weather_before(readings: pd.DataFrame, start: pd.Timestamp) -> dict:
    """The last temperatures before the start, and whether it rained shortly before it."""
    before = readings[readings["reading_time_utc"] < start].sort_values("reading_time_utc")
    if before.empty:
        return {"air_temp_c": None, "track_temp_c": None, "rain_before_start": None}
    last = before.iloc[-1]
    recent = before[before["reading_time_utc"] >= start - pd.Timedelta(minutes=RAIN_MINUTES)]
    return {"air_temp_c": last["air_temp_c"], "track_temp_c": last["track_temp_c"],
            "rain_before_start": bool((recent["rainfall"] > 0).any())}


def add_grid(df: pd.DataFrame) -> pd.DataFrame:
    """Jolpica writes grid 0 for a start from the pit lane. As a number that looks better than
    pole position, so we put these drivers behind everybody else and remember it in a flag."""
    df = df.copy()
    df["pit_lane_start"] = df["grid"] == 0
    last_place = df.groupby(RACE)["driver_id"].transform("size")
    df["grid"] = df["grid"].mask(df["pit_lane_start"], last_place)
    return df


def add_qualifying(df: pd.DataFrame, qualifying: pd.DataFrame) -> pd.DataFrame:
    """The place in qualifying, and how far behind the fastest driver (in %).
    Percent, because one second is a lot in Austria (65 s) and less in Belgium (105 s)."""
    quali = qualifying.copy()
    times = quali[["q1_seconds", "q2_seconds", "q3_seconds"]].astype("float64")
    quali["best"] = times.min(axis=1)
    fastest = quali.groupby(RACE)["best"].transform("min")
    quali["quali_gap_pct"] = (quali["best"] / fastest - 1) * 100
    quali = quali.rename(columns={"position": "quali_position"})
    columns = [*RACE, "driver_id", "quali_position", "quali_gap_pct"]
    return df.merge(quali[columns], on=[*RACE, "driver_id"], how="left", validate="one_to_one")


def average_before(values: pd.Series) -> pd.Series:
    """The average of the last 5 values BEFORE each row. shift(1) moves everything one race
    down, so a race never sees its own result."""
    return values.shift(1).rolling(FORM_RACES, min_periods=1).mean()


def add_form(df: pd.DataFrame) -> pd.DataFrame:
    """The average finish in the last 5 races, for the driver and for the team. Low is good."""
    df = df.copy()
    df["driver_form"] = df.groupby("driver_id")["position"].transform(average_before)

    # A team has two cars, so first make one number per team per race
    team = df.groupby(["constructor_id", *RACE], as_index=False)["position"].mean()
    team = team.sort_values(RACE)
    team["team_form"] = team.groupby("constructor_id")["position"].transform(average_before)
    return df.merge(team.drop(columns="position"), on=["constructor_id", *RACE], how="left",
                    validate="many_to_one")


def add_championship(df: pd.DataFrame) -> pd.DataFrame:
    """The place in the championship before this race, counting race points only (no sprints).
    Empty in round 1, because every season starts at zero."""
    df = df.copy()
    earned = df.groupby(["season", "driver_id"])["points"].cumsum() - df["points"]
    place = earned.groupby([df["season"], df["round"]]).rank(ascending=False, method="min")
    df["championship_place"] = place.where(df["round"] > 1)
    return df


# ---------- The table ----------


def build_pre_race(results: pd.DataFrame, qualifying: pd.DataFrame,
                   weather: pd.DataFrame) -> pd.DataFrame:
    """Put all clues and answers together. One row per driver per race, oldest race first."""
    df = results.sort_values([*RACE, "position"]).reset_index(drop=True)
    numbers = ["grid", "position", "points"]
    df[numbers] = df[numbers].astype("float64")

    df = add_grid(df)
    df = add_qualifying(df, qualifying)
    df = add_form(df)
    df = add_championship(df)
    df = df.merge(weather, on=RACE, how="left", validate="many_to_one")

    df["finish_position"] = df["position"].astype("int64")
    df["podium"] = df["finish_position"] <= 3
    df["quali_position"] = df["quali_position"].astype("float64")
    df["rain_before_start"] = df["rain_before_start"].astype("boolean")
    # Sorted by name, not by result: the order of the rows must not give the answer away
    return df[KEYS + FEATURES + ANSWERS].sort_values([*RACE, "driver_id"]).reset_index(drop=True)


def make_pre_race(engine: Engine, silver_root=None) -> pd.DataFrame:
    """Read everything and build the table."""
    results = load_results(engine)
    if results.empty:
        raise EmptyWarehouseError("The warehouse is empty")
    seasons = [season for season in seasons_in_silver(silver_root)
               if season in set(results["season"])]
    return build_pre_race(results, load_qualifying(seasons, silver_root),
                          load_weather(seasons, silver_root))


# ---------- Checks and saving ----------


def check_three_podiums(df: pd.DataFrame) -> list[str]:
    """Every race has exactly three drivers on the podium."""
    podiums = df.groupby(RACE)["podium"].sum()
    bad = podiums[podiums != 3]
    return [f"races without exactly 3 podiums: {bad.head(3).to_dict()}"] if len(bad) else []


def check_mostly_filled(df: pd.DataFrame, most_empty: float = 0.1) -> list[str]:
    """A few empty clues are normal (a rookie has no form yet), but not more than 10%."""
    empty = df[FEATURES].isna().mean()
    return [f"{clue}: {share:.0%} empty" for clue, share in empty.items() if share > most_empty]


def check_too_good(df: pd.DataFrame, limit: float = 0.95) -> list[str]:
    """A clue that follows the result almost perfectly has probably seen the answer."""
    clues = df[FEATURES].astype("float64")
    match = clues.corrwith(df["finish_position"].astype("float64")).abs()
    return [f"{clue}: {value:.2f} is too good to be true"
            for clue, value in match.items() if value > limit]


def check_pre_race(df: pd.DataFrame) -> dict[str, list[str]]:
    """Run every rule. Returns {rule description: list of problems}."""
    return {
        "one row per driver per race": check_unique(df, [*RACE, "driver_id"]),
        "keys, grid and answers filled": check_not_null(df, [*KEYS, "grid", *ANSWERS]),
        "10..40 drivers per race": check_group_size(df, RACE, 10, 40),
        "exactly 3 podiums per race": check_three_podiums(df),
        "grid 1..40": check_between(df, "grid", 1, 40),
        "qualifying gap 0..100 %": check_between(df, "quali_gap_pct", 0, 100),
        "form 1..40": (check_between(df, "driver_form", 1, 40)
                       + check_between(df, "team_form", 1, 40)),
        "air -10..60 and track -10..80 degrees": (check_between(df, "air_temp_c", -10, 60)
                                                  + check_between(df, "track_temp_c", -10, 80)),
        "clues mostly filled": check_mostly_filled(df),
        "no clue is too good to be true": check_too_good(df),
    }


def save_pre_race(df: pd.DataFrame, path: Path | None = None) -> Path:
    """Check the table, then save it. Writes nothing if any check fails."""
    path = path or PRE_RACE_PATH
    raise_if_failed(check_pre_race(df), "features")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)
    return path


def read_pre_race(path: Path | None = None) -> pd.DataFrame:
    """The saved table, ready for a model. No database needed."""
    return pd.read_parquet(path or PRE_RACE_PATH)
