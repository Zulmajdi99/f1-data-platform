"""The "Simulator" tab: play the rest of a season yourself.

The command

    python -m f1platform simulator

saves three small tables. So the page does not have to learn anything, it only throws the dice.
"""
import altair as alt
import numpy as np
import pandas as pd

from f1platform import badges, simulator
from f1platform.dice import Dice
from f1platform.driver_car import FOLDER
from f1platform.teammates import load_results
from f1platform.title_fight import SEASONS, WHO, load_points, points_left
from f1platform.title_page import COLOURS, nice

TABLES = ["sim_results", "sim_rules", "sim_story"]
RESULT_COLUMNS = ["season", "round", "driver_id", "constructor_id", "position", "finished"]
SIZES = list(Dice.__dataclass_fields__)
THROWS = 5_000
UPGRADES = {"Much slower": -0.6, "A bit slower": -0.3, "No change": 0.0, "A bit faster": 0.3,
            "Much faster": 0.6}

# ---------- The three small tables ----------


def rules_to_row(rules: simulator.Rules) -> dict:
    return {**{size: getattr(rules.dice, size) for size in SIZES}, "sprint_out": rules.sprint_out,
            **{f"fastest_{place}": share for place, share in enumerate(rules.fastest, start=1)}}


def row_to_rules(row: pd.Series) -> simulator.Rules:
    fastest = np.array([row[f"fastest_{place}"] for place in range(1, 11)])
    return simulator.Rules(Dice(*(float(row[size]) for size in SIZES)), float(row["sprint_out"]),
                           fastest / fastest.sum())


def make_tables(seasons=SEASONS, silver_root=None, throws: int = 2_000) -> dict[str, pd.DataFrame]:
    """sim_results = who finished where, sim_rules = the sizes of the dice for every season
    (learned from earlier seasons only), sim_story = the chances after every round."""
    points, results = load_points(seasons, silver_root), load_results(seasons, silver_root)
    rows, stories = [], []
    for season in list(seasons)[1:]:                    # the first season has nothing to learn from
        rules = simulator.learn_rules(points, results, season)
        rows.append({"season": season, **rules_to_row(rules)})
        for who, name in WHO.items():
            story = simulator.chances_per_round(points[points["season"] == season],
                                                results[results["season"] == season], rules, who,
                                                throws=throws)
            stories.append(story.rename(columns={name: "id"})[["round", "id", "title"]]
                           .assign(season=season, who=who))
    return {"sim_results": results[RESULT_COLUMNS].astype({"finished": bool}),
            "sim_rules": pd.DataFrame(rows), "sim_story": pd.concat(stories, ignore_index=True)}


def read_tables(folder=None) -> dict[str, pd.DataFrame]:
    """The three tables, and the points of the "Title fight" tab."""
    folder = folder or FOLDER
    return {name: pd.read_parquet(folder / f"{name}.parquet") for name in [*TABLES, "championship"]}


# ---------- Play ----------


def play(tables: dict, season: int, after: int, upgrade: dict | None = None,
         throws: int | None = None, seed: int = 0) -> dict[str, simulator.Games]:
    """Stand after this round, and play the rest of the season."""
    points, results, rules = (tables[name][tables[name]["season"] == season]
                              for name in ["championship", "sim_results", "sim_rules"])
    return simulator.play(points, results, after, row_to_rules(rules.iloc[0]),
                          throws or THROWS, seed, upgrade)


def percent(chance: float) -> str:
    """Never 0% or 100%: the dice cannot be that sure."""
    return "< 1%" if chance < 0.01 else "> 99%" if chance > 0.99 else f"{chance:.0%}"


def what_is_known(points: pd.DataFrame, after: int) -> dict:
    """The points that can still be won, and what is on the calendar. points = one season."""
    events = simulator.what_is_left(points, after)["event"].value_counts()
    return {"races": int(events.get("grand prix", 0)), "sprints": int(events.get("sprint", 0)),
            "most": float(points_left(points)[after])}


def chance_table(games: simulator.Games, before: simulator.Games | None = None,
                 real: pd.Series | None = None, how_many: int = 6,
                 teams: dict | None = None) -> pd.DataFrame:
    """The favourites, ready to show. before = the same games without the what-if upgrade."""
    table = games.table().head(how_many)
    name = WHO[games.who]
    shown = pd.DataFrame({"Name": table[name].map(lambda one: nice(one, games.who)),
                          "Champion": table["title"].map(percent)})
    if before is not None:
        old = before.table().set_index(name)["title"]
        shown["Without the change"] = table[name].map(old).map(percent)
    shown["Points now"] = table["now"]
    shown["At the end (average)"] = table["average_end"].round().astype(int)
    shown["In 95% of the games"] = [f"{low:.0f} to {high:.0f}" for low, high
                                    in zip(table["low"], table["high"], strict=True)]
    if real is not None:
        shown["Real end"] = table[name].map(real)
    return badges.put_first(shown, table[name], games.who, teams)


def one_game(games: simulator.Games, how_many: int = 5, teams: dict | None = None
             ) -> pd.DataFrame:
    """The end of the first game: the champion on top."""
    order = np.argsort(games.rank[0])[:how_many]
    shown = pd.DataFrame({"Place": range(1, len(order) + 1),
                          "Name": [nice(one, games.who) for one in games.names[order]],
                          "Points": games.end[0][order]})
    return badges.put_first(shown, games.names[order], games.who, teams)


# ---------- The picture ----------


def story_lines(tables: dict, season: int, who: str) -> tuple[pd.DataFrame, list[str]]:
    """The chances after every round with nice names, and the 3 names with the biggest chances."""
    story = tables["sim_story"]
    story = story[(story["season"] == season) & (story["who"] == who)]
    races = tables["championship"].query("season == @season").drop_duplicates("round")
    races = races.set_index("round")["race_name"]
    story = story.assign(name=story["id"].map(lambda one: nice(one, who)),
                         race=story["round"].map(races))
    best = story.groupby("name")["title"].mean().sort_values(ascending=False)
    return story, best.index[:3].tolist()


def draw_story(story: pd.DataFrame, chosen: list[str], after: int) -> alt.Chart:
    """One line per name, and a line at the round where we stand."""
    lines = alt.Chart(story[story["name"].isin(chosen)]).mark_line(point=True, strokeWidth=2.5)
    lines = lines.encode(
        x=alt.X("round:Q", title="After round", axis=alt.Axis(tickMinStep=1, format="d"),
                scale=alt.Scale(zero=False, nice=False, padding=10)),
        y=alt.Y("title:Q", title="Estimated chance to be champion",
                axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("name:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=chosen, range=COLOURS[:len(chosen)])),
        tooltip=[alt.Tooltip("race", title="After"), "name",
                 alt.Tooltip("title", title="Chance", format=".0%")])
    here = alt.Chart(pd.DataFrame({"round": [after]})).mark_rule(strokeDash=[4, 4], color="#9a9a9a")
    return (here.encode(x="round:Q") + lines).properties(height=340)
