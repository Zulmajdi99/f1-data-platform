"""The "2027 forecast" tab. Only for fun: in the test a simple rule was just as good.

The command

    python -m f1platform forecast

plays the seasons and saves three small tables, and the page only reads those. It needs the old
seasons: python -m f1platform history
"""
import altair as alt
import pandas as pd

from f1platform import badges, season_forecast
from f1platform.driver_car import FOLDER, driver_name, team_name
from f1platform.look import RED, SILVER, name_axis, name_badges
from f1platform.simulator_page import percent
from f1platform.title_fight import WHO
from f1platform.title_page import nice

TABLES = ["next_chances", "next_both", "next_test"]
HALF = 11                               # the what-if uses only the rounds after this one
CHANCES = ["title", "again", "average_end", "low", "high", "second_half"]

TEAM_OF = {driver: team for team, drivers in season_forecast.GRID.items() for driver in drivers}

# ---------- The three small tables ----------


def second_half(results: pd.DataFrame) -> pd.DataFrame:
    """What if the last season had only its second half? Round 12 becomes round 1."""
    last = results["season"] == season_forecast.NEXT - 1
    late = results[~last | (results["round"] > HALF)].copy()
    late.loc[late["season"] == season_forecast.NEXT - 1, "round"] -= HALF
    return late


def make_tables(seasons=season_forecast.TEST_SEASONS, throws: int = season_forecast.THROWS
                ) -> dict[str, pd.DataFrame]:
    """next_chances = one row per driver and per team, next_both = who wins the two titles in the
    same game, next_test = how the same forecast did in the old seasons."""
    from f1platform import history

    points, results, _ = history.load_all()
    games = season_forecast.play_next(points, results, throws)
    late = season_forecast.play_next(points, second_half(results), throws)
    old = season_forecast.try_seasons(points, results, seasons, throws)
    chances, tests = [], []
    for who, name in WHO.items():
        half = late[who].table().set_index(name)["title"]
        table = season_forecast.next_table(games[who], points)
        table["second_half"] = table[name].map(half)
        chances.append(table.rename(columns={name: "id"})[["id", *CHANCES]].assign(who=who))
        tests.append(season_forecast.favourites(old[who], who).assign(who=who))
    both = season_forecast.both_titles(games).stack().rename("share").reset_index()
    return {"next_chances": pd.concat(chances, ignore_index=True), "next_both": both,
            "next_test": pd.concat(tests, ignore_index=True)}


def read_tables(folder=None) -> dict[str, pd.DataFrame]:
    return {name: pd.read_parquet((folder or FOLDER) / f"{name}.parquet") for name in TABLES}


# ---------- Ready to show ----------


def choose(tables: dict, who: str) -> pd.DataFrame:
    """The drivers or the teams with nice names, the favourite first."""
    table = tables["next_chances"]
    table = table[table["who"] == who].reset_index(drop=True)
    return table.assign(name=table["id"].map(lambda one: nice(one, who)),
                        badge=[badges.badge(one, who, TEAM_OF) for one in table["id"]])


def chance_table(table: pd.DataFrame, what_if: bool = False, how_many: int = 10) -> pd.DataFrame:
    table = table.head(how_many)
    shown = pd.DataFrame({"Badge": table["badge"], "Name": table["name"], "Champion": table["title"].map(percent)})
    if what_if:
        shown["Only the second half of 2026"] = table["second_half"].map(percent)
    shown["Simple rule"] = table["again"].map(percent)
    shown["Points (average)"] = table["average_end"].round().astype(int)
    shown["In 95% of the games"] = [f"{low:.0f} to {high:.0f}" for low, high
                                    in zip(table["low"], table["high"], strict=True)]
    return shown


def your_pick(tables: dict, driver: str, team: str) -> dict[str, float]:
    """The chance of your driver, of your team, and of both in the same season (names = ids)."""
    chances = tables["next_chances"].set_index(["who", "id"])["title"]
    both = tables["next_both"]
    both = both[(both["drivers"] == driver) & (both["teams"] == team)]["share"].sum()
    return {"driver": float(chances["drivers", driver]), "team": float(chances["teams", team]),
            "both": float(both)}


def old_seasons(tables: dict, who: str) -> tuple[pd.DataFrame, int, int]:
    """Every old season, and in how many of them our favourite won."""
    table = tables["next_test"]
    table = table[table["who"] == who].sort_values("season", ascending=False)
    right = table["favourite"] == table["champion"]
    shown = pd.DataFrame({
        "Season": table["season"], "Our favourite": table["favourite"].map(lambda x: nice(x, who)),
        "Chance": table["chance"].map(percent),
        "Real champion": table["champion"].map(lambda x: nice(x, who)),
        "We gave the champion": table["chance_champion"].map(percent),
        "Right?": right.map(badges.mark)})
    return shown.reset_index(drop=True), int(right.sum()), len(table)


def draw_future(table: pd.DataFrame, how_many: int = 10) -> alt.LayerChart:
    """The dot is the average, the line holds 95% of the games, the number is the title chance."""
    table = table.head(how_many).assign(text=lambda one: one["title"].map(percent))
    order = table.sort_values("average_end", ascending=False)["name"].tolist()
    names = name_axis(table, order)
    base = alt.Chart(table).encode(
        y=names,
        tooltip=[alt.Tooltip("name", title="Name"), alt.Tooltip("text", title="Champion"),
                 alt.Tooltip("average_end", title="Points (average)", format=".0f"),
                 alt.Tooltip("low", title="From", format=".0f"),
                 alt.Tooltip("high", title="To", format=".0f")])
    line = base.mark_bar(height=7, cornerRadius=3, color=SILVER, opacity=0.45).encode(
        x=alt.X("low:Q", title="Points at the end of 2027"), x2="high:Q")
    dot = base.mark_circle(size=130, color=RED, opacity=1).encode(x="average_end:Q")
    text = base.mark_text(align="left", dx=8, color=SILVER).encode(x="high:Q", text="text:N")
    return alt.layer(line, dot, text, *name_badges(table, names)
                     ).properties(height=34 * len(table) + 40)


def pick_boxes(tables: dict) -> tuple[dict[str, str], dict[str, str]]:
    """id -> nice name for the two boxes, sorted A to Z."""
    ids = tables["next_chances"].groupby("who")["id"].unique()
    return tuple(dict(sorted(((one, nicer(one)) for one in ids[who]),
                             key=lambda pair: pair[1].lower()))
                 for who, nicer in [("drivers", driver_name), ("teams", team_name)])
