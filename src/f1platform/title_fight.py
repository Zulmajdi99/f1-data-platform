"""The title fight: the championship table after every race weekend, for drivers and for teams.

It is a bank account: every sprint and every Grand Prix is a deposit. This only counts points that
were really won. It is a look back, not a prediction.
"""
import pandas as pd

from f1platform.silver import read_silver

SEASONS = range(2021, 2027)
WHO = {"drivers": "driver_id", "teams": "constructor_id"}
FASTEST_LAP = range(2019, 2025)         # one extra point for the fastest lap in the top 10
DOUBLE_POINTS = 2014                    # in this season the last race gave double points
WORST_PLACE = 30            # more places than there are cars in a race


def load_points(seasons=SEASONS, silver_root=None) -> pd.DataFrame:
    """One row per car per sprint and per Grand Prix, with the points it brought home."""
    parts = []
    for event, table in [("sprint", "sprint"), ("grand prix", "results")]:
        for season in seasons:
            part = read_silver("jolpica", table, {"season": season}, silver_root)
            parts.append(part.assign(event=event))
    points = pd.concat(parts, ignore_index=True)
    # Jolpica also gives a retired car a place. It only counts if position_text is a number.
    points["place"] = points["position"].where(points["position_text"].str.isdigit())
    return points[["season", "round", "event", "driver_id", "constructor_id", "place", "points"]]


def season_table(points: pd.DataFrame, who: str = "drivers",
                 only_last: bool = False) -> pd.DataFrame:
    """The championship after every weekend of ONE season: total, rank, and gap to the leader.

    Same points? Then the most Grand Prix wins decide, then the most second places, and so on.
    only_last is much faster: it gives only the table after the last round."""
    name = WHO[who]
    rounds = range(1, int(points["round"].max()) + 1)
    weekend = points.pivot_table(index="round", columns=name, values="points", aggfunc="sum")
    weekend = weekend.reindex(rounds)
    joined = weekend.notna().cummax()                 # from the first race of this driver or team
    total = weekend.fillna(0).cumsum()

    races = points[points["event"] == "grand prix"]
    rows = []
    for number in rounds[-1:] if only_last else rounds:
        until_now = races[races["round"] <= number]
        places = pd.crosstab(until_now[name], until_now["place"]).reindex(
            index=total.columns, columns=range(1, WORST_PLACE), fill_value=0)
        now = pd.concat([total.loc[number].rename("total"), places], axis=1)[joined.loc[number]]
        now = now.sort_values(list(now.columns), ascending=False)
        rows.append(pd.DataFrame({
            "round": number, name: now.index, "weekend": weekend.loc[number, now.index].fillna(0),
            "total": now["total"], "wins": now[1], "rank": range(1, len(now) + 1),
            "behind": now["total"].max() - now["total"]}))
    return pd.concat(rows, ignore_index=True)


def all_tables(points: pd.DataFrame, who: str = "drivers") -> pd.DataFrame:
    """season_table for every season in points."""
    return pd.concat([season_table(part, who).assign(season=int(season))
                      for season, part in points.groupby("season")], ignore_index=True)


def points_left(points: pd.DataFrame, who: str = "drivers") -> pd.Series:
    """The most points that one driver (or one team) can still win after every round of a season.

    A win gives 25 and second place 18. Sprints: 3 and 2 in 2021, and 8 and 7 since 2022.
    The extra point for the fastest lap existed from 2019 until 2024."""
    season = int(points["season"].iloc[0])
    race, sprint = (25, 3 if season == 2021 else 8)
    if who == "teams":                                # a team can finish first and second
        race, sprint = race + 18, sprint + (2 if season == 2021 else 7)
    race += season in FASTEST_LAP
    last = int(points["round"].max())
    sprints = set(points.loc[points["event"] == "sprint", "round"])
    most = pd.Series({number: race + sprint * (number in sprints)
                      for number in range(1, last + 1)})
    if season == DOUBLE_POINTS:
        most[last] *= 2
    return most.sum() - most.cumsum()


def leader_story(table: pd.DataFrame, left: pd.Series, who: str = "drivers") -> dict:
    """One season in one row: the champion, the final gap, and how the lead moved.

    lead_changes  how often another name was on top than one weekend earlier
    biggest_hole  the most points that the champion was ever behind
    decided_after the first round after which nobody could catch the champion any more"""
    name = WHO[who]
    top = table[table["rank"] == 1].set_index("round")
    lead = table[table["rank"] == 2].set_index("round")["behind"]
    end = table[table["round"] == table["round"].max()].set_index("rank")
    champion = end.loc[1, name]
    safe = (top[name] == champion) & (lead > left)
    return {"champion": champion, "second": end.loc[2, name], "gap_at_the_end": end.loc[2, "behind"],
            "gap_one_race_before": lead.iloc[-2] if len(lead) > 1 else float("nan"),
            "lead_changes": int((top[name] != top[name].shift()).sum() - 1),
            "biggest_hole": table.loc[table[name] == champion, "behind"].max(),
            "decided_after": int(safe[safe].index[0]) if safe.any() else int(top.index[-1]),
            "rounds": int(top.index[-1])}


def compare_seasons(points: pd.DataFrame, who: str = "drivers") -> pd.DataFrame:
    """leader_story for every season."""
    return pd.DataFrame([{"season": int(season),
                          **leader_story(season_table(part, who), points_left(part, who), who)}
                         for season, part in points.groupby("season")])
