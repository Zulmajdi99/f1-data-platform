"""The "Title fight" tab: two small tables, the picture of the fight, and the what-if boxes.

The page has no silver online and must stay small. So the command

    python -m f1platform title

saves two small tables, and the page only reads those.
"""
import altair as alt
import pandas as pd

from f1platform import badges, what_if
from f1platform.driver_car import FOLDER, driver_name, team_name
from f1platform.look import RED, SILVER
from f1platform.silver import read_silver
from f1platform.title_fight import (
    SEASONS,
    WHO,
    leader_story,
    load_points,
    points_left,
    season_table,
)

COLOURS = [RED, "#3d9bff", SILVER, "#ffb02e", "#2ecc71", "#b58cff"]
CHANGES = ["Swap two drivers", "Take one driver out", "Cancel the weekend", "No sprints"]
EVENTS = {"Grand Prix": "grand prix", "Sprint": "sprint"}
SURPRISE_COLUMNS = ["season", "round", "race_name", "driver_id", "grid", "expected_place",
                    "finish_position", "surprise"]

# ---------- The two small tables ----------


def make_tables(seasons=SEASONS, silver_root=None) -> dict[str, pd.DataFrame]:
    """championship = all the points, and surprises = the drives of notebook 28."""
    from f1platform.features import read_pre_race
    from f1platform.surprises import add_finished, find_surprises  # needs xgboost: only here

    races = pd.concat([read_silver("jolpica", "races", {"season": season}, silver_root)
                       for season in seasons], ignore_index=True)
    points = load_points(seasons, silver_root).merge(
        races[["season", "round", "race_name"]], on=["season", "round"], how="left",
        validate="many_to_one")
    drives = find_surprises(add_finished(read_pre_race(), silver_root))
    return {"championship": points, "surprises": drives[SURPRISE_COLUMNS]}


def read_tables(folder=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    folder = folder or FOLDER
    return (pd.read_parquet(folder / "championship.parquet"),
            pd.read_parquet(folder / "surprises.parquet"))


def nice(name: str, who: str) -> str:
    return driver_name(name) if who == "drivers" else team_name(name)


# ---------- The fight ----------


def open_season(points: pd.DataFrame, who: str) -> tuple[pd.DataFrame, dict]:
    """The table after every round of ONE season, with nice names, and the story in one row."""
    table = season_table(points, who)
    story = leader_story(table, points_left(points, who), who)
    names = points.drop_duplicates("round").set_index("round")["race_name"]
    return table.assign(name=table[WHO[who]].map(lambda name: nice(name, who)),
                        race=table["round"].map(names)), story


def final_order(table: pd.DataFrame) -> list[str]:
    """The nice names, the champion first."""
    return table[table["round"] == table["round"].max()].sort_values("rank")["name"].tolist()


def draw_fight(table: pd.DataFrame, chosen: list[str]) -> alt.Chart:
    """One line per name: points behind the leader. The top (0) is the leader."""
    here = table[table["name"].isin(chosen)]
    return alt.Chart(here).mark_line(point=True, strokeWidth=2.5).encode(
        x=alt.X("round:Q", title="Round", axis=alt.Axis(tickMinStep=1, format="d"),
                scale=alt.Scale(zero=False, nice=False, padding=10)),
        y=alt.Y("behind:Q", title="Points behind the leader", scale=alt.Scale(reverse=True)),
        color=alt.Color("name:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=chosen, range=COLOURS[:len(chosen)])),
        tooltip=[alt.Tooltip("race", title="After"), "name", "total", "behind", "rank"],
    ).properties(height=380)


# ---------- What if? ----------


def race_labels(points: pd.DataFrame, sprint: bool = False) -> dict[int, str]:
    """Round -> "16. Italian Grand Prix". With sprint=True only the sprint weekends."""
    here = points[points["event"] == "sprint"] if sprint else points
    first = here.drop_duplicates("round").sort_values("round")
    return {int(row.round): f"{row.round}. {row.race_name}" for row in first.itertuples()}


def in_order(points: pd.DataFrame, round_: int, event: str) -> list[str]:
    """The drivers of one race, the winner first."""
    return what_if.find(points, round_, event).sort_values("place")["driver_id"].tolist()


def change(points: pd.DataFrame, how: str, round_: int | None = None, event: str = "grand prix",
           one: str | None = None, two: str | None = None) -> pd.DataFrame:
    """Do one of the CHANGES."""
    if how == "Swap two drivers":
        return what_if.swap(points, round_, one, two, event)
    if how == "Take one driver out":
        return what_if.take_out(points, round_, one, event)
    if how == "Cancel the weekend":
        return what_if.cancel(points, round_)
    return what_if.without_sprints(points)


def compare_table(real: pd.DataFrame, changed: pd.DataFrame, who: str,
                  teams: dict | None = None) -> pd.DataFrame:
    """The top 5 of the what-if championship, ready to show."""
    both = what_if.compare(real, changed, who)
    shown = pd.DataFrame({"Place": both["rank_what_if"],
                          "Name": both[WHO[who]].map(lambda name: nice(name, who)),
                          "Points": both["total_what_if"], "Real points": both["total_real"],
                          "Difference": both["difference"], "Real place": both["rank_real"]})
    return badges.put_first(shown, both[WHO[who]], who, teams)


# ---------- Surprises ----------


def surprise_table(drives: pd.DataFrame, season: int, worst: bool = False,
                   how_many: int = 5, teams: dict | None = None) -> pd.DataFrame:
    """The biggest surprises of one season, ready to show."""
    here = drives[drives["season"] == season].sort_values("surprise", ascending=worst)
    here = here.head(how_many).reset_index(drop=True)
    shown = pd.DataFrame({"Driver": here["driver_id"].map(driver_name),
                          "Race": here["race_name"].str.replace(" Grand Prix", ""),
                          "Expected": here["expected_place"].round(1),
                          "Finished": here["finish_position"].astype(int),
                          "Surprise": here["surprise"].round(1)})
    return badges.put_first(shown, here["driver_id"], "drivers", teams)
