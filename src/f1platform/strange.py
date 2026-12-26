"""Yellow cards: data that is possible, but unusual enough that a person should look at it.

The checks in checks.py are red cards: they stop the pipeline. These only leave a warning.
The limits come from looking at every race in the warehouse (see notebooks/20_strange_data.ipynb).
"""
import pandas as pd
from sqlalchemy import Engine, text

DAYS_TO_WAIT = 3     # a race may need a few days before all its data is online

# One row per race, with the numbers we want to look at.
RACE_NUMBERS = text("""
WITH official AS (
    SELECT race_key, COUNT(*) AS drivers, SUM(laps) AS official_laps, MAX(laps) AS race_laps
    FROM fact_race_result
    GROUP BY race_key
),
timed AS (
    SELECT race_key, COUNT(*) AS timed_laps,
           100.0 * COUNT(*) FILTER (WHERE lap_number > 1 AND lap_seconds IS NULL) / COUNT(*)
               AS pct_no_time,
           100.0 * COUNT(*) FILTER (WHERE compound IS NULL) / COUNT(*) AS pct_no_tyre
    FROM fact_lap JOIN fact_race_result USING (race_key, driver_key)
    WHERE laps > 0      -- a disqualified driver has 0 official laps, so leave them out
    GROUP BY race_key
),
pits AS (
    SELECT race_key, COUNT(*) AS stops,
           PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY pit_lane_seconds) AS middle_stop_seconds
    FROM fact_pit_stop
    GROUP BY race_key
),
usual AS (      -- the middle race length of every circuit, over all seasons
    SELECT circuit_key, PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY race_laps) AS usual_laps
    FROM dim_race JOIN official USING (race_key)
    GROUP BY circuit_key
)
SELECT season, round, race_name, race_start_utc, drivers, race_laps, usual_laps,
       100.0 * timed_laps / NULLIF(official_laps, 0) AS pct_laps_found,
       pct_no_time, pct_no_tyre,
       1.0 * COALESCE(stops, 0) / drivers AS stops_per_driver, middle_stop_seconds
FROM dim_race
LEFT JOIN official USING (race_key)
LEFT JOIN timed USING (race_key)
LEFT JOIN pits USING (race_key)
LEFT JOIN usual USING (circuit_key)
WHERE season = :season
ORDER BY round
""")


def race_numbers(engine: Engine, season: int) -> pd.DataFrame:
    """One row per race of a season."""
    with engine.connect() as connection:
        races = pd.read_sql(RACE_NUMBERS, connection, params={"season": season})
    names = ("season", "round", "race_name", "race_start_utc")
    numbers = [column for column in races if column not in names]
    return races.astype({column: float for column in numbers})


def find_strange(races: pd.DataFrame, now: pd.Timestamp) -> dict[str, list[str]]:
    """Look at every race. Returns {rule: list of strange races}, in the same shape as the checks.
    An empty number is never strange, except in the first rule, which looks for missing data."""

    def strange(is_strange: pd.Series, sentence: str) -> list[str]:
        return [f"round {race['round']} {race['race_name']}: " + sentence.format(**race)
                for race in races[is_strange].to_dict("records")]

    finished = races["race_start_utc"] < now - pd.Timedelta(days=DAYS_TO_WAIT)
    missing = races["drivers"].isna() | races["pct_laps_found"].isna()
    return {
        "every finished race has results and laps": strange(
            finished & missing, "no results or no laps"),
        "laps found: 98..102% of the official number": strange(
            (races["pct_laps_found"] - 100).abs() > 2, "{pct_laps_found:.0f}% of the laps"),
        "race length: at least 75% of usual at this circuit": strange(
            races["race_laps"] < 0.75 * races["usual_laps"],
            "{race_laps:.0f} laps, usually {usual_laps:.0f}"),
        "laps without a time: at most 5%": strange(
            races["pct_no_time"] > 5, "{pct_no_time:.1f}% have no time"),
        "laps without a tyre: at most 2%": strange(
            races["pct_no_tyre"] > 2, "{pct_no_tyre:.1f}% have no tyre"),
        "pit stops per driver: 0.5..5": strange(
            (races["stops_per_driver"] < 0.5) | (races["stops_per_driver"] > 5),
            "{stops_per_driver:.2f} stops per driver"),
        "middle pit stop: 15..60 s": strange(
            (races["middle_stop_seconds"] < 15) | (races["middle_stop_seconds"] > 60),
            "{middle_stop_seconds:.0f} s in the pit lane"),
    }
