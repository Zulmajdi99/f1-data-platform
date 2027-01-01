"""The honest test: are the title chances of the simulator better than simple rules?

After every round of an old season we ask: who will be champion? Then we look at the real champion.
The rules of this test were fixed before we saw any result.

    miss of one round = the sum over all drivers of (chance - what happened)^2
    0 = sure and right, 2 = sure and wrong. Lower is better.

The rounds of one season are alike (they have the same champion), so one season counts as ONE
answer: first the average miss per season, and then we compare seasons.
"""
from dataclasses import replace

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from f1platform import dice as one_race
from f1platform import simulator
from f1platform.title_fight import points_left, season_table

RACE = ["season", "round"]
FIRST_ROUND = 3             # with fewer races nobody knows much
SIMPLE = ["leader", "gap"]
THROWS = 2_000


# ---------- The simple rules ----------


def leaders(points: pd.DataFrame) -> pd.DataFrame:
    """After every round: the leader, the second, and how safe the lead is.

    safe = gap / points that are left. 0 = equal points, 1 or more = nobody can catch the leader."""
    rows = []
    for season, year in points.groupby("season"):
        table = season_table(year)
        left, last = points_left(year), table["round"].max()
        first, second = (table[table["rank"] == rank].set_index("round") for rank in (1, 2))
        now = pd.DataFrame({"season": int(season), "leader": first["driver_id"],
                            "second": second["driver_id"], "gap": second["behind"],
                            "left": left, "champion": first["driver_id"][last]}).rename_axis("round")
        rows.append(now[(now.index >= FIRST_ROUND) & (now.index < last)].reset_index())
    table = pd.concat(rows, ignore_index=True)
    return table.assign(safe=(table["gap"] / table["left"]).clip(upper=1))


def gap_rule(table: pd.DataFrame, season: int) -> np.ndarray:
    """How often does a leader with such a lead become champion? Learned from earlier seasons."""
    earlier, now = table[table["season"] < season], table[table["season"] == season]
    model = LogisticRegression().fit(earlier[["safe"]], earlier["leader"] == earlier["champion"])
    return model.predict_proba(now[["safe"]])[:, 1]


# ---------- Three versions of the simulator ----------


def with_qualifying(results: pd.DataFrame, qualifying: pd.DataFrame) -> pd.DataFrame:
    """Every qualifying counts as one more race when we measure the strength.

    The qualifying of round 5 gets the number 4.5, so it never counts as known before round 5."""
    extra = qualifying[[*RACE, "driver_id", "constructor_id", "position"]].assign(finished=True)
    extra["round"] = extra["round"] - 0.5
    races = results[[*RACE, "driver_id", "constructor_id", "position", "finished"]]
    return pd.concat([races, extra], ignore_index=True).astype({"round": float, "finished": bool})


def title_chances(points, results, season: int, learn_from: int, version: str = "now",
                  qualifying=None, throws: int = THROWS) -> pd.DataFrame:
    """The chances after every round of one season. Learn only from learn_from until last season.

    version: now = the simulator of notebook 48, jumps = with the bag of real jumps,
    qualifying = the strength also uses the qualifyings of the rounds that are over."""
    points, results = (one[one["season"] >= learn_from] for one in (points, results))
    rules = simulator.learn_rules(points, results, season)
    if version == "jumps":
        bag = one_race.learn_jumps(results[results["season"] < season], rules.dice)
        rules = replace(rules, jumps=bag)
    if version == "qualifying":
        results = with_qualifying(results, qualifying[qualifying["season"] >= learn_from])
        rules = replace(rules, strength_dice=one_race.learn_dice(
            results[results["season"] < season]))
    story = simulator.chances_per_round(points[points["season"] == season],
                                        results[results["season"] == season], rules,
                                        first_round=FIRST_ROUND, throws=throws)
    return story.assign(season=season)


# ---------- The misses ----------


def miss_of(story: pd.DataFrame, champion: str) -> pd.Series:
    """The miss of the simulator after every round of one season."""
    happened = (story["driver_id"] == champion).astype(float)
    return ((story["title"] - happened)**2).groupby(story["round"]).sum()


def simple_misses(table: pd.DataFrame, season: int) -> pd.DataFrame:
    """The misses of both simple rules. The gap rule gives the rest of the chance to the second."""
    now = table[table["season"] == season].set_index("round")
    chance = gap_rule(table, season)
    first, second = now["leader"] == now["champion"], now["second"] == now["champion"]
    other = ~first & ~second                            # somebody else won: both are wrong
    return pd.DataFrame({"leader": 2.0 * ~first, "gap":
                         (chance - first)**2 + (1 - chance - second)**2 + other})


def compare(misses: pd.DataFrame, new: str, old: str, draws: int = 10_000) -> dict:
    """Is new better than old? One number per season, and the range from redrawing seasons."""
    season = misses.groupby("season")[[new, old]].mean()
    better = (season[old] - season[new]).to_numpy()
    random = np.random.default_rng(0)
    means = random.choice(better, (draws, len(better))).mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return {"new": new, "against": old, "miss_new": season[new].mean(),
            "miss_old": season[old].mean(), "better_by": better.mean(), "low": low, "high": high,
            "seasons_won": int((better > 0).sum()), "seasons": len(better)}


def play_seasons(points, results, seasons, learn_from: int, version: str = "now", qualifying=None,
                 throws: int = THROWS) -> pd.DataFrame:
    """title_chances for many seasons, with what really happened: champion and real_end."""
    end = points.groupby(RACE[:1] + ["driver_id"])["points"].sum().rename("real_end").reset_index()
    stories = []
    for season in seasons:
        story = title_chances(points, results, season, learn_from, version, qualifying, throws)
        table = season_table(points[points["season"] == season], only_last=True)
        stories.append(story.assign(champion=table.loc[table["rank"] == 1, "driver_id"].item()))
    return pd.concat(stories, ignore_index=True).merge(end, on=["season", "driver_id"])


def all_misses(points: pd.DataFrame, stories: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per season and round: the misses of the simple rules and of every version."""
    table = leaders(points)
    seasons = next(iter(stories.values()))["season"].unique()
    misses = pd.concat([simple_misses(table, season).reset_index().assign(season=season)
                        for season in seasons]).set_index(RACE)
    for name, story in stories.items():
        for season, part in story.groupby("season"):
            miss = miss_of(part, part["champion"].iloc[0])
            misses.loc[[(season, number) for number in miss.index], name] = miss.to_numpy()
    return misses.reset_index()


def said_and_happened(story: pd.DataFrame) -> pd.DataFrame:
    """Put title chances that are alike together. Honest = said and happened are about the same."""
    return one_race.said_and_happened(story.assign(won=story["driver_id"] == story["champion"]),
                                      "title", "won")


def inside_range(story: pd.DataFrame) -> float:
    """How often the real end was between low and high. It should be 0.95."""
    return float(story["real_end"].between(story["low"], story["high"]).mean())
