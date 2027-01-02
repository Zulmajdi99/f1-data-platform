"""The "Driver or car?" tab: small tables, the seat swap, and three pictures.

The page must be fast and must work online, where there is no silver. So the command

    python -m f1platform drivers

saves two small tables, and the page makes the ratings from them in less than a second.
"""
from dataclasses import dataclass

import altair as alt
import numpy as np
import pandas as pd

from f1platform.conditions import laps_together, pace_duels
from f1platform.features import load_qualifying
from f1platform.laps import read_laps
from f1platform.look import RED, SILVER, name_axis, name_badges
from f1platform.ratings import (
    Ratings,
    chance_best,
    compare_spread,
    quali_pace,
    race_pace,
    rate_cars,
    rate_drivers,
    season_gaps,
)
from f1platform.settings import settings
from f1platform.teammates import SEASONS, load_duels

FOLDER = settings.data_dir / "features"
KINDS = ["Qualifying", "Race"]
BLUE = "#3d9bff"
TEAMS = {"rb": "RB", "mclaren": "McLaren", "alphatauri": "AlphaTauri", "hrt": "HRT",
         "bmw_sauber": "BMW Sauber", "lotus_f1": "Lotus F1",
         "alfa": "Alfa Romeo", "bar": "BAR", "brm": "BRM", "lago": "Talbot-Lago", "leyton": "Leyton House",
         "moda": "Andrea Moda", "hill": "Embassy Hill", "tomaso": "De Tomaso", "eurobrun": "Euro Brun",
         "butterworth": "Aston Butterworth", "vhristensen": "Christensen", "seren": "Serenissima",
         "pw": "Pratt & Whitney", "spyker_mf1": "Spyker MF1", "mf1": "MF1"} | {
             name: name.upper() for name in ["afm", "ags", "ats", "bmw", "brp", "emw", "enb", "era", "hwm",
                                             "jbw", "lds", "lec", "mbm", "osca", "ram", "re"]}
# The others: Title Case. An old team can have two names, chassis and engine: "cooper-climax".

# ---------- The two small tables ----------


def make_tables(silver_root=None) -> dict[str, pd.DataFrame]:
    """teammate_gaps for the drivers and team_pace for the cars, for qualifying and the race."""
    laps = read_laps()
    seasons = sorted(set(SEASONS) & set(laps["season"]))
    race = pace_duels(laps_together(laps))
    gaps = [season_gaps(load_duels(laps, seasons, silver_root), "quali_gap_pct"),
            season_gaps(race[race["weather"] == "dry"], "gap_pct")]
    pace = [quali_pace(load_qualifying(seasons, silver_root)), race_pace(laps)]
    return {name: pd.concat([table.assign(kind=kind) for kind, table in
                             zip(KINDS, tables, strict=True)], ignore_index=True)
            for name, tables in [("teammate_gaps", gaps), ("team_pace", pace)]}


def save_tables(tables: dict[str, pd.DataFrame], folder=None) -> list:
    folder = folder or FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, table in tables.items():
        paths.append(folder / f"{name}.parquet")
        table.to_parquet(paths[-1], index=False)
    return paths


@dataclass
class Season:
    """Everything the tab needs for one kind (Qualifying or Race)."""
    drivers: Ratings
    cars: Ratings
    pace: pd.DataFrame


def read_ratings(folder=None) -> dict[str, Season]:
    folder = folder or FOLDER
    gaps = pd.read_parquet(folder / "teammate_gaps.parquet")
    pace = pd.read_parquet(folder / "team_pace.parquet")
    answer = {}
    for kind in KINDS:
        drivers = rate_drivers(gaps[gaps["kind"] == kind].drop(columns="kind"))
        here = pace[pace["kind"] == kind].drop(columns="kind")
        answer[kind] = Season(drivers, rate_cars(here, drivers, race_luck=True), here)
    return answer


def team_name(constructor_id: str) -> str:
    return "-".join(TEAMS.get(part, part.replace("_", " ").title())
                    for part in constructor_id.split("-"))


def driver_name(driver_id: str) -> str:
    return driver_id.replace("_", " ").title()


def seats(data: Season, season: int) -> pd.DataFrame:
    """Who really drove what: the team with most races, best rating first."""
    here = data.pace[data.pace["season"] == season]
    count = here.groupby(["driver_id", "constructor_id"]).size().sort_values(ascending=False)
    teams = count.reset_index().drop_duplicates("driver_id").set_index("driver_id")
    best = chance_best(data.drivers, season)
    best["constructor_id"] = best["driver_id"].map(teams["constructor_id"])
    best["races"] = best["driver_id"].map(teams[0])
    return best.dropna(subset=["constructor_id"]).reset_index(drop=True)


def not_rated(gaps: pd.DataFrame, seats: pd.DataFrame, season: int) -> list[str]:
    """The names of the drivers that we cannot rate. They only drove against each other, so no chain
    of teammates links them to the other drivers (Alfa Romeo in 2021)."""
    here = gaps[gaps["season"] == season]
    missing = set(here["driver_id"]) | set(here["teammate_id"])
    return sorted(driver_name(driver) for driver in missing - set(seats["driver_id"]))


# ---------- Swap the seats ----------


def together(data: Season, season: int, driver: str, team: str) -> np.ndarray:
    """Driver + car, in each of the 4,000 possible worlds."""
    here = (data.cars.table["season"] == season) & (data.cars.table["constructor_id"] == team)
    return data.drivers.column(driver, season) + data.cars.draws[:, here.to_numpy()][:, 0]


def swap(data: Season, season: int, first: tuple[str, str], second: tuple[str, str]) -> dict:
    """Two drivers, each in a car you choose. gap above 0 = the first one is faster.

    chance is the share of the possible worlds in which the first one is faster over a whole
    season. low and high show how sure we are of the gap. One single race has much more luck."""
    one, two = together(data, season, *first), together(data, season, *second)
    gap = one - two
    low, high = np.percentile(gap, [2.5, 97.5])
    same = first == second
    return {"first": one.mean(), "second": two.mean(), "gap": gap.mean(), "low": low,
            "high": high, "chance": 0.5 if same else float((gap > 0).mean())}


def car_against_driver(data: Season, season: int) -> float:
    """How many times bigger are the differences between cars than between drivers?"""
    spread = compare_spread(data.drivers, data.cars)
    spread = spread[spread["season"] == season].set_index("what")["spread_pct"]
    return float(spread["car"] / spread["driver"])


# ---------- The pictures ----------


def draw_ratings(table: pd.DataFrame, chosen: list[str], title: str) -> alt.LayerChart:
    """A dot with its range per row. table needs name, rating, low and high, and may have
    a badge. chosen = red."""
    table = table.assign(chosen=table["name"].isin(chosen))
    names = name_axis(table, table["name"].tolist())
    base = alt.Chart(table).encode(
        y=names,
        color=alt.Color("chosen:N", legend=None,
                        scale=alt.Scale(domain=[True, False], range=[RED, SILVER])),
        tooltip=["name", *(alt.Tooltip(f"{one}:Q", format="+.2f")
                           for one in ("rating", "low", "high"))])
    lines = base.mark_rule(strokeWidth=2).encode(x=alt.X("low:Q", title=title), x2="high:Q")
    dots = base.mark_circle(size=110, opacity=1).encode(x="rating:Q")
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#8b93a0", strokeDash=[4, 4]
                                                        ).encode(x="x:Q")
    return alt.layer(zero, lines, dots, *name_badges(table, names)
                     ).properties(height=24 * len(table) + 40)


def draw_spread(data: Season) -> alt.Chart:
    """Two bars per season: how far drivers are apart, and how far cars are apart."""
    table = compare_spread(data.drivers, data.cars)
    table["what"] = table["what"].map({"driver": "Drivers", "car": "Cars"})
    return alt.Chart(table).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("spread_pct:Q", title="Usual distance from the average, in %"),
        y=alt.Y("season:O", title=None),
        yOffset=alt.YOffset("what:N", sort=["Drivers", "Cars"]),
        color=alt.Color("what:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=["Drivers", "Cars"], range=[BLUE, RED])),
        tooltip=["season", "what", alt.Tooltip("spread_pct:Q", format=".2f")],
    ).properties(height=44 * table["season"].nunique() + 40)
