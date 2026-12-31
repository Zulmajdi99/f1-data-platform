"""What if a result were different? Change the past, and count the championship again.

Every function takes the points of ONE season (from title_fight.load_points) and gives back a
changed copy, so the changes can be combined.

This is only counting. It is not a prediction and not a simulation: in real life the other drivers
would have raced differently too.
"""
import pandas as pd

from f1platform.title_fight import WHO, season_table

RACE = [25, 18, 15, 12, 10, 8, 6, 4, 2, 1]
SPRINT = [8, 7, 6, 5, 4, 3, 2, 1]
SPRINT_2021 = [3, 2, 1]


def points_for(season: int, event: str, place, factor: float = 1.0) -> float:
    """The points for one place, without the extra point for the fastest lap."""
    prizes = RACE if event == "grand prix" else SPRINT_2021 if season == 2021 else SPRINT
    if pd.isna(place) or place > len(prizes):
        return 0.0
    return prizes[int(place) - 1] * factor


def find(points: pd.DataFrame, round_: int, event: str = "grand prix") -> pd.DataFrame:
    """The rows of one sprint or one Grand Prix."""
    rows = points[(points["round"] == round_) & (points["event"] == event)]
    if rows.empty:
        raise ValueError(f"There is no {event} in round {round_}")
    return rows


def give_points(points: pd.DataFrame, rows: pd.DataFrame, new_place: pd.Series) -> pd.DataFrame:
    """Give the cars of one race new places, and the points that belong to them.

    The point for the fastest lap stays with the driver who won it. A race with half points
    (Belgium 2021) keeps half points."""
    season, event = int(rows["season"].iloc[0]), rows["event"].iloc[0]
    winner = rows.loc[rows["place"] == 1, "points"].max()
    factor = 0.5 if winner < points_for(season, event, 1) else 1.0

    def prizes(places):
        return places.map(lambda place: points_for(season, event, place, factor))
    extra = rows["points"] - prizes(rows["place"])
    changed = points.copy()
    changed.loc[rows.index, "place"] = new_place
    changed.loc[rows.index, "points"] = prizes(new_place) + extra
    return changed


def take_out(points: pd.DataFrame, round_: int, driver: str,
             event: str = "grand prix") -> pd.DataFrame:
    """This driver gets nothing, and everybody behind moves up one place."""
    rows = find(points, round_, event)
    mine = rows["driver_id"] == driver
    if not mine.any():
        raise ValueError(f"{driver} was not in the {event} of round {round_}")
    old = rows.loc[mine, "place"].iloc[0]
    new_place = rows["place"] - (rows["place"] > old).fillna(False).astype(int)
    changed = give_points(points, rows, new_place.mask(mine))
    changed.loc[rows.index[mine], "points"] = 0.0          # also not the fastest lap
    return changed


def swap(points: pd.DataFrame, round_: int, one: str, two: str,
         event: str = "grand prix") -> pd.DataFrame:
    """Two drivers trade places."""
    rows = find(points, round_, event)
    places = rows.set_index("driver_id")["place"]
    for driver in (one, two):
        if driver not in places.index:
            raise ValueError(f"{driver} was not in the {event} of round {round_}")
    new_place = rows["place"].copy()
    new_place[rows["driver_id"] == one] = places[two]
    new_place[rows["driver_id"] == two] = places[one]
    return give_points(points, rows, new_place)


def cancel(points: pd.DataFrame, round_: int) -> pd.DataFrame:
    """The whole weekend never happened, so nobody gets points."""
    here = points["round"] == round_
    changed = points.copy()
    changed.loc[here, "points"] = 0.0
    changed.loc[here, "place"] = pd.NA
    return changed


def without_sprints(points: pd.DataFrame) -> pd.DataFrame:
    """Only the Grands Prix count."""
    return points[points["event"] == "grand prix"].copy()


def final(points: pd.DataFrame, who: str = "drivers") -> pd.DataFrame:
    """The table after the last race, the champion first."""
    return season_table(points, who, only_last=True).set_index("rank")


def compare(real: pd.DataFrame, changed: pd.DataFrame, who: str = "drivers",
            top: int = 5) -> pd.DataFrame:
    """The real final table next to the what-if table, best what-if place first."""
    name = WHO[who]
    old, new = (final(points, who).reset_index().set_index(name)[["rank", "total"]]
                for points in (real, changed))
    both = new.add_suffix("_what_if").join(old.add_suffix("_real"))
    both["difference"] = both["total_what_if"] - both["total_real"]
    return both.reset_index().head(top)


def cancel_each(points: pd.DataFrame, who: str = "drivers") -> pd.DataFrame:
    """Cancel every weekend, one at a time. Who is the champion then, and by how much?"""
    name, champion = WHO[who], final(points, who).loc[1, WHO[who]]
    rows = []
    for number in sorted(points["round"].unique()):
        table = final(cancel(points, number), who)
        rows.append({"round": int(number), "champion": table.loc[1, name],
                     "gap": table.loc[2, "behind"], "other_champion": table.loc[1, name] != champion})
    return pd.DataFrame(rows)
