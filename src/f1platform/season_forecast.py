"""The forecast before the season: who will be champion, when nobody has driven a race yet?

    strength next season = what survives the winter (winter.py) + a surprise for every car
                                                                + a surprise for every driver

Then the simulator plays the whole season many times. Cutoff: before round 1. We know the earlier
seasons, who drives for which team in round 1, and the calendar.

The test: one season is ONE answer. miss = the sum over all names of (chance - what happened)^2,
0 = sure and right, 2 = sure and wrong. The rules were fixed before we saw any result.
"""
import numpy as np
import pandas as pd

from f1platform import simulator, winter
from f1platform.title_fight import WHO, season_table

THROWS = 10_000
TEST_SEASONS = range(2013, 2027)        # before 2013 there are not enough winters to learn from
NEED = 10                               # of 14 seasons


def draw_season(known: pd.DataFrame, learned: winter.Winter, throws: int, random) -> np.ndarray:
    """One possible strength per driver per game. Teammates share the surprise of their car."""
    teams, team = np.unique(known["constructor_id"], return_inverse=True)
    cars = random.normal(0, learned.car_surprise, (throws, len(teams)))[:, team]
    drivers = random.normal(0, learned.driver_surprise, (throws, len(known)))
    return learned.guess(known).to_numpy() + cars + drivers


def play_season(points: pd.DataFrame, results: pd.DataFrame, lineup: pd.DataFrame,
                calendar: pd.DataFrame, season: int, throws: int = THROWS
                ) -> dict[str, simulator.Games]:
    """Play a whole season before it starts. Gives the games for drivers and for teams.

    lineup = driver_id and constructor_id, calendar = season, round and event (one row each).
    Use the team names of winter.same_team everywhere. Seasons that are not earlier are ignored."""
    points, results = (table[table["season"] < season] for table in (points, results))
    rules = simulator.learn_rules(points, results, season)
    table = winter.winters(results, rules.dice)
    learned = winter.learn_winter(winter.like_this_season(table, season), rules.dice)
    known = winter.before(results[results["season"] == season - 1], lineup, rules.dice)
    random = np.random.default_rng(season)
    strengths = draw_season(known, learned, throws, random)
    empty = pd.concat([points.iloc[:0], calendar[["season", "round", "event"]]])
    return simulator.play_races(strengths, known, empty, 0, rules, random)


# ---------- The honest test ----------


def champions(points: pd.DataFrame, who: str) -> pd.Series:
    """The champion of every season."""
    found = {}
    for season, year in points.groupby("season"):
        table = season_table(year, who, only_last=True)
        found[int(season)] = table.loc[table["rank"] == 1, WHO[who]].item()
    return pd.Series(found)


def again_rule(names: pd.Series, won: pd.Series, season: int) -> np.ndarray:
    """Simple rule: the champion wins again as often as in earlier winters, the rest is equal.

    + 1 and + 2: after two winters we do not want to say 100% or 0%."""
    earlier = won[won.index < season]
    again = (earlier == earlier.shift()).iloc[1:]
    chance, last = (again.sum() + 1) / (len(again) + 2), names == earlier[season - 1]
    if not last.any():                                      # the champion stopped (Rosberg)
        return np.full(len(names), 1 / len(names))
    return np.where(last, chance, (1 - chance) / (len(names) - 1))


def try_seasons(points: pd.DataFrame, results: pd.DataFrame, seasons=TEST_SEASONS,
                 throws: int = THROWS) -> dict[str, pd.DataFrame]:
    """Stand before every old season and forecast it. One row per name per season.

    title = our chance, equal and again = the simple rules, real_end = the real points."""
    points, results = winter.same_team(points), winter.same_team(results)
    won = {who: champions(points, who) for who in WHO}
    rows = {who: [] for who in WHO}
    for season in seasons:
        year = points[points["season"] == season]
        lineup = winter.first_lineup(results[results["season"] == season])
        calendar = year[["season", "round", "event"]].drop_duplicates()
        for who, games in play_season(points, results, lineup, calendar, season, throws).items():
            table, name = games.table(), WHO[who]
            rows[who].append(table.assign(
                season=season, equal=1 / len(table), again=again_rule(table[name], won[who], season),
                champion=table[name] == won[who][season],
                real_end=table[name].map(year.groupby(name)["points"].sum()).fillna(0)))
    return {who: pd.concat(tables, ignore_index=True) for who, tables in rows.items()}


def misses(story: pd.DataFrame, versions=("title", "equal", "again")) -> pd.DataFrame:
    """One row per season. A champion who was not in round 1 costs everybody the same: 1."""
    missing = 1 - story.groupby("season")["champion"].sum()
    table = {name: ((story[name] - story["champion"])**2).groupby(story["season"]).sum() + missing
             for name in versions}
    return pd.DataFrame(table).reset_index()


def favourites(story: pd.DataFrame, who: str = "drivers") -> pd.DataFrame:
    """Per season: our favourite, the real champion, and the chance that we gave to both."""
    name = WHO[who]
    best = story.loc[story.groupby("season")["title"].idxmax()].set_index("season")
    real = story[story["champion"]].set_index("season")
    place = story.groupby("season")["title"].rank(ascending=False, method="first")
    return pd.DataFrame({"favourite": best[name], "chance": best["title"], "champion": real[name],
                         "chance_champion": real["title"],
                         "our_place": place[story["champion"]].to_numpy()}).reset_index()


# ---------- 2027 ----------

NEXT = 2027
# All 22 seats, confirmed by 26 November 2026 (formula1.com). Names as in Jolpica
GRID = {"mercedes": ["antonelli", "russell"], "ferrari": ["hamilton", "leclerc"],
        "mclaren": ["norris", "piastri"], "red_bull": ["hadjar", "max_verstappen"],
        "rb": ["arvid_lindblad", "lawson"], "alpine": ["colapinto", "gasly"],
        "audi": ["bortoleto", "hulkenberg"], "haas": ["bearman", "rafael_camara"],
        "williams": ["albon", "sainz"], "aston_martin": ["alonso", "stroll"],
        "cadillac": ["bottas", "perez"]}
RACES = 24                                          # the calendar of 16 September 2026
SPRINTS = [1, 3, 4, 7, 8, 10, 14, 21, 23, 24]


def next_lineup() -> pd.DataFrame:
    """Who drives for which team in 2027."""
    return pd.DataFrame([{"driver_id": driver, "constructor_id": team}
                         for team, drivers in GRID.items() for driver in drivers])


def next_calendar() -> pd.DataFrame:
    """The races and the sprints of 2027."""
    rows = [(number, "grand prix") for number in range(1, RACES + 1)]
    rows += [(number, "sprint") for number in SPRINTS]
    return pd.DataFrame(rows, columns=["round", "event"]).assign(season=NEXT)


def play_next(points: pd.DataFrame, results: pd.DataFrame, throws: int = THROWS
              ) -> dict[str, simulator.Games]:
    """Play the season 2027. Cutoff: 1 January 2027."""
    return play_season(winter.same_team(points), winter.same_team(results), next_lineup(),
                       next_calendar(), NEXT, throws)


def next_table(games: simulator.Games, points: pd.DataFrame) -> pd.DataFrame:
    """Our chances, next to the simple rule that was just as good in the test."""
    table = games.table().drop(columns="now")
    won = champions(winter.same_team(points), games.who)
    return table.assign(again=again_rule(table[WHO[games.who]], won, NEXT))


def both_titles(games: dict[str, simulator.Games]) -> pd.DataFrame:
    """In the same game: who wins the drivers' title AND who wins the teams' title? From 0 to 1."""
    best = {who: pd.Series(one.names[one.rank.argmin(axis=1)], name=who)
            for who, one in games.items()}
    return pd.crosstab(best["drivers"], best["teams"], normalize="all")
