"""The championship simulator: play the rest of a season many times, and count who wins.

It stands right after a race weekend. It knows the results so far and the calendar of what is left,
and nothing else. All sizes (luck, not finishing, fastest lap) come from EARLIER seasons only.

The answer is a simulation frequency: how often somebody won in our games. We may only call it a
chance after the honest test on old seasons.
"""
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from f1platform import dice as one_race
from f1platform.title_fight import DOUBLE_POINTS, FASTEST_LAP, WHO
from f1platform.what_if import points_for

THROWS = 10_000
FIRST_ROUND = 3             # with fewer races nobody knows much
COUNTBACK = [1e-3, 1e-5, 1e-7]          # same points? first the most wins, then seconds, thirds


@dataclass
class Rules:
    """Everything that we learn from earlier seasons."""
    dice: one_race.Dice
    sprint_out: float           # the chance not to finish a sprint (short, so fewer accidents)
    fastest: np.ndarray         # how often the extra point went to place 1, 2, ... 10
    jumps: np.ndarray | None = None             # idea 1: a bag with real jumps of cars
    strength_dice: one_race.Dice | None = None  # idea 2: other sizes to measure the strength


def extra_points(points: pd.DataFrame) -> pd.Series:
    """The Grand Prix rows that got the extra point for the fastest lap."""
    races = points[(points["event"] == "grand prix") & points["season"].isin(FASTEST_LAP)
                   & (points["place"] <= 10)]
    normal = [points_for(season, "grand prix", place)
              for season, place in zip(races["season"], races["place"], strict=True)]
    return races.loc[races["points"] - normal == 1, "place"].astype(int)


def learn_rules(points: pd.DataFrame, results: pd.DataFrame, season: int) -> Rules:
    """Learn from the seasons before this one."""
    earlier = points[points["season"] < season]
    sprints = earlier[earlier["event"] == "sprint"]
    found = extra_points(earlier).value_counts().reindex(range(1, 11), fill_value=0)
    dice = one_race.learn_dice(results[results["season"] < season])
    # a sprint is one third of a race, so before the first sprint we expect one third
    sprint_out = sprints["place"].isna().mean() if len(sprints) else dice.not_finish / 3
    return Rules(dice, float(sprint_out),
                 ((found + 1) / (found + 1).sum()).to_numpy())     # + 1: no place is impossible


def what_is_left(points: pd.DataFrame, after: int) -> pd.DataFrame:
    """The calendar after this round of ONE season: only round and event, no results."""
    left = points.loc[points["round"] > after, ["round", "event"]].drop_duplicates()
    return left.sort_values(["round", "event"], ascending=[True, False]).reset_index(drop=True)


def prizes(season: int, event: str, many: int) -> np.ndarray:
    """The points for every place. Number 0 = did not finish."""
    return np.array([0.0] + [points_for(season, event, place) for place in range(1, many + 1)])


@dataclass
class Games:
    """The end of the season in every game. One row per game, one column per name."""
    who: str                    # drivers or teams
    names: np.ndarray
    now: np.ndarray             # the points that are already in the bank
    end: np.ndarray             # the points at the end
    rank: np.ndarray            # 1 = champion

    def table(self) -> pd.DataFrame:
        """title = how often this name was champion. In 95% of the games: between low and high."""
        low, high = np.percentile(self.end, [2.5, 97.5], axis=0)
        table = pd.DataFrame({WHO[self.who]: self.names, "now": self.now,
                              "average_end": self.end.mean(axis=0), "low": low, "high": high,
                              "title": (self.rank == 1).mean(axis=0),
                              "top_3": (self.rank <= 3).mean(axis=0)})
        return table.sort_values(["title", "average_end"], ascending=False, ignore_index=True)


def so_far(points: pd.DataFrame, who: str) -> pd.DataFrame:
    """Points and the number of first, second and third places per name."""
    name, races = WHO[who], points[points["event"] == "grand prix"]
    table = points.groupby(name)["points"].sum().to_frame("points")
    for place in (1, 2, 3):
        table[place] = races[races["place"] == place].groupby(name).size()
    return table.fillna(0).astype(float)


def finish(who: str, bank: pd.DataFrame, won: np.ndarray, medals: list[np.ndarray]) -> Games:
    """Add the points from the games to the bank, and put everybody in order."""
    end = bank["points"].to_numpy() + won
    order = end.copy()
    for place, size in enumerate(COUNTBACK, start=1):
        order += size * (bank[place].to_numpy() + medals[place - 1])
    rank = (-order).argsort(axis=1, kind="stable").argsort(axis=1) + 1
    return Games(who, bank.index.to_numpy(), bank["points"].to_numpy(), end, rank)


def play(points: pd.DataFrame, results: pd.DataFrame, after: int, rules: Rules,
         throws: int = THROWS, seed: int = 0, upgrade: dict[str, float] | None = None
         ) -> dict[str, Games]:
    """Play the rest of ONE season. Gives the games for drivers and for teams.

    Every game first draws one strength per driver (we never know it exactly) and one change per
    car (upgrades). These stay the same until the end of that game. Then it throws every race.

    The change always has the size of one half season. Our estimate is the average of the races so
    far, and we need the average of the races to come. If you cut a season in two parts, the middles
    of the two parts are always half a season away from each other, wherever you cut.

    upgrade = what if? {"red_bull": 0.3} makes that car stronger from now on."""
    random = np.random.default_rng(seed)
    strength = one_race.rate(results[results["round"] <= after],
                             rules.strength_dice or rules.dice)
    strengths = one_race.draw_strengths(strength, rules.dice, throws, random, 1, rules.jumps)
    cars = strength.table["constructor_id"]
    strengths = strengths + cars.map(upgrade or {}).fillna(0).to_numpy(float)
    return play_races(strengths, strength.table, points, after, rules, random)


def play_races(strengths: np.ndarray, lineup: pd.DataFrame, points: pd.DataFrame, after: int,
               rules: Rules, random) -> dict[str, Games]:
    """Throw every race after this round. One row per game, one column per driver in lineup.

    From points of the later rounds we use only the calendar."""
    past, season = points[points["round"] <= after], int(points["season"].iloc[0])
    throws, drivers, seat = len(strengths), lineup["driver_id"], lineup["constructor_id"]
    team = np.unique(seat, return_inverse=True)[1]
    sprint_dice = replace(rules.dice, not_finish=rules.sprint_out)

    won = np.zeros(strengths.shape)
    medals = [np.zeros(strengths.shape) for _ in COUNTBACK]
    for number, event in what_is_left(points, after).itertuples(index=False):
        race = event == "grand prix"
        places = one_race.throw_race(strengths, team, rules.dice if race else sprint_dice, random)
        double = season == DOUBLE_POINTS and number == points["round"].max()
        won += prizes(season, event, len(drivers))[places] * (2 if double else 1)
        if race:
            for place, medal in enumerate(medals, start=1):
                medal += places == place
        if race and season in FASTEST_LAP:
            lucky = random.choice(np.arange(1, 11), size=(throws, 1), p=rules.fastest)
            won += places == lucky

    games = {}
    for who, names in [("drivers", drivers), ("teams", seat)]:
        bank = so_far(past, who)
        bank = bank.reindex(bank.index.union(names.unique()), fill_value=0.0)
        owner = (names.to_numpy()[:, None] == bank.index.to_numpy()[None, :]).astype(float)
        games[who] = finish(who, bank, won @ owner, [medal @ owner for medal in medals])
    return games


def chances_per_round(points: pd.DataFrame, results: pd.DataFrame, rules: Rules, who="drivers",
                      first_round: int = FIRST_ROUND, throws: int = 2_000) -> pd.DataFrame:
    """Stand after every round of ONE season, and play the rest again. One row per name."""
    rows = []
    for after in range(first_round, int(points["round"].max())):
        table = play(points, results, after, rules, throws, seed=after)[who].table()
        rows.append(table.assign(round=after))
    return pd.concat(rows, ignore_index=True)
