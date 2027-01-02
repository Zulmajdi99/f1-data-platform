"""Do older seasons help? The same models, once with a short and once with a long memory.

    short = learn from 2021 on        long = learn from 2010 on

Both get the same clues and take the same exams. Only the seasons they learn from are different.
The weather is left out, because we do not have it before 2021.

The rules were fixed on 2 January 2027, before we saw any result. Do not change them afterwards.
"""
import pandas as pd

from f1platform import features, history
from f1platform.checks import raise_if_failed
from f1platform.final_exam import PODIUM_MODEL, luck_check
from f1platform.models import finish_model
from f1platform.scoring import pick_podium, score_finish, score_podium
from f1platform.silver import read_silver

MEMORY = {"short": 2021, "long": 2010}          # the first season that each memory knows
EXAMS = range(2022, 2027)
NEED = 4                                        # seasons out of 5 that the long memory must win
WEATHER = ["air_temp_c", "track_temp_c", "rain_before_start"]
CLUES = [clue for clue in features.FEATURES if clue not in WEATHER]
FINISH_MODEL = finish_model(CLUES)              # the weights of step 7c, without the weather
MARKS = {"podium": "miss", "finishing place": "places_off"}         # for both: lower is better

# ---------- The clues since 2010 ----------


def make_clues(results: pd.DataFrame, qualifying: pd.DataFrame) -> pd.DataFrame:
    """The feature table of step 7a, but since 2010 and without the weather. Both memories use this
    one table, so a clue (such as the form) has the same value for both."""
    no_weather = results[features.RACE].drop_duplicates().assign(**dict.fromkeys(WEATHER))
    table = features.build_pre_race(results, qualifying, no_weather).drop(columns=WEATHER)
    raise_if_failed({
        "one row per driver per race": features.check_unique(table, [*features.RACE, "driver_id"]),
        "exactly 3 podiums per race": features.check_three_podiums(table),
        "form 1..40": features.check_between(table, "driver_form", 1, 40),
    }, "old seasons")
    return table


def load_clues() -> pd.DataFrame:
    """Read all seasons from data/history and data/silver, and make the table."""
    _, results, qualifying = history.load_all()
    races = pd.concat([read_silver("jolpica", "races", {"season": season},
                                   history.HISTORY / "silver" if season in history.OLD_SEASONS
                                   else None)
                       for season in sorted(results["season"].unique())], ignore_index=True)
    results = results.merge(races[[*features.RACE, "race_name", "circuit_id"]], on=features.RACE,
                            validate="many_to_one")
    columns = [*features.KEYS, "grid", "position", "points"]
    return make_clues(results[columns], qualifying)


# ---------- The exams ----------


def take_exams(table: pd.DataFrame, seasons=EXAMS) -> pd.DataFrame:
    """Every driver in every exam race, with the predictions of both memories side by side."""
    exams = []
    for season in seasons:
        exam = table[table["season"] == season].copy()
        for name, first in MEMORY.items():
            past = table[table["season"].between(first, season - 1)]
            exam[f"{name}_chance"] = PODIUM_MODEL(past, exam)
            exam[f"{name}_place"] = FINISH_MODEL(past, exam)
        exams.append(exam)
    return pd.concat(exams, ignore_index=True)


def marks_per_season(exams: pd.DataFrame) -> pd.DataFrame:
    """One row per season per memory: right podiums, miss, and places off."""
    rows = []
    for season, exam in exams.groupby("season"):
        for name in MEMORY:
            rows.append({"season": season, "memory": name,
                         **score_podium(exam, exam[f"{name}_chance"]),
                         **score_finish(exam, exam[f"{name}_place"])})
    return pd.DataFrame(rows)


def better_per_race(exams: pd.DataFrame) -> pd.DataFrame:
    """One row per race: how much the long memory was better. ABOVE 0 = the long memory wins."""
    def miss(name):
        return (exams[f"{name}_chance"] - exams["podium"].astype("float64")) ** 2

    def places_off(name):
        return (exams[f"{name}_place"] - exams["finish_position"]).abs()

    better = pd.DataFrame({"podium": miss("short") - miss("long"),
                           "finishing place": places_off("short") - places_off("long")})
    return better.groupby([exams[key] for key in [*features.RACE, "race_name"]]).mean().reset_index()


def verdict(exams: pd.DataFrame) -> pd.DataFrame:
    """The rule: better in at least 4 of 5 seasons, AND the whole range above 0."""
    marks, races, rows = marks_per_season(exams), better_per_race(exams), []
    for what, mark in MARKS.items():
        seasons = marks.pivot(index="season", columns="memory", values=mark)
        won = int((seasons["long"] < seasons["short"]).sum())
        luck = luck_check(races[what])
        rows.append({"what": what, "seasons_won": won, "better_by": luck["average"],
                     "low": luck["low"], "high": luck["high"],
                     "long_wins": won >= NEED and luck["low"] > 0})
    return pd.DataFrame(rows)


def different_picks(exams: pd.DataFrame) -> pd.DataFrame:
    """The races where the two memories picked another podium."""
    table = exams.assign(**{name: pick_podium(exams, exams[f"{name}_chance"]) for name in MEMORY})
    table = table[table["short"] != table["long"]]
    return table[["season", "round", "race_name", "driver_id", "grid", "short", "long",
                  "finish_position"]].sort_values(["season", "round", "finish_position"],
                                                  ignore_index=True)
