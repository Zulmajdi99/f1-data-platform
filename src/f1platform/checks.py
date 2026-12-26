"""Data quality checks for silver tables.

Every check returns a list of problems. An empty list means the check passed.
"""


class DataQualityError(Exception):
    """Raised when silver data fails one or more checks."""


# ---------- Reusable checks ----------

def check_unique(df, keys):
    """No two rows may share the same key."""
    dupes = df.duplicated(keys, keep=False)
    if dupes.any():
        return [f"{dupes.sum()} rows share a key {keys}: {df.loc[dupes, keys].head(3).to_dict('records')}"]
    return []


def check_not_null(df, columns):
    """These columns must always have a value."""
    return [f"{col}: {n} empty values" for col in columns if (n := df[col].isna().sum())]


def check_between(df, column, low, high):
    """Values (when present) must lie between low and high."""
    bad = df[column].notna() & ~df[column].between(low, high)
    if bad.any():
        return [f"{column}: {bad.sum()} values outside {low}..{high}, e.g. {df.loc[bad, column].head(3).tolist()}"]
    return []


def check_group_size(df, keys, low, high):
    """Each group (e.g. each race) must have between low and high rows."""
    sizes = df.groupby(keys).size()
    bad = sizes[(sizes < low) | (sizes > high)]
    if len(bad):
        return [f"groups with size outside {low}..{high}: {bad.head(3).to_dict()}"]
    return []


def check_exists_in(df, column, other, other_column):
    """Every value in df[column] must exist in other[other_column] (no orphans)."""
    missing = set(df[column].dropna()) - set(other[other_column].dropna())
    if missing:
        return [f"{column}: {len(missing)} values not found in lookup, e.g. {sorted(missing)[:3]}"]
    return []


def check_one_winner(results):
    """Every race has exactly one row with position 1."""
    winners = results[results["position"] == 1].groupby(["season", "round"]).size()
    races = results.groupby(["season", "round"]).size()
    bad = winners.reindex(races.index, fill_value=0)
    bad = bad[bad != 1]
    if len(bad):
        return [f"races without exactly one winner: {bad.head(3).to_dict()}"]
    return []


def check_rounds_complete(races):
    """Rounds in a season are 1, 2, 3, ... N with no gaps."""
    problems = []
    for season, rounds in races.groupby("season")["round"]:
        expected = list(range(1, len(rounds) + 1))
        if sorted(rounds.tolist()) != expected:
            problems.append(f"season {season}: rounds are {sorted(rounds.tolist())}")
    return problems


# ---------- The rules for one Jolpica season ----------

RACE_KEY = ["season", "round"]
DRIVER_RACE_KEY = ["season", "round", "driver_id"]


def check_jolpica_season(tables):
    """Run every rule. Returns {rule description: list of problems}."""
    results, sprint, quali = tables["results"], tables["sprint"], tables["qualifying"]
    races, drivers = tables["races"], tables["drivers"]
    constructors, circuits = tables["constructors"], tables["circuits"]

    return {
        # results
        "results: one row per driver per race": check_unique(results, DRIVER_RACE_KEY),
        "results: key columns filled": check_not_null(
            results, DRIVER_RACE_KEY + ["constructor_id", "position", "points"]),
        "results: position 1..40": check_between(results, "position", 1, 40),
        "results: points 0..50": check_between(results, "points", 0, 50),
        "results: 10..40 drivers per race": check_group_size(results, RACE_KEY, 10, 40),
        "results: exactly one winner per race": check_one_winner(results),
        # sprint
        "sprint: one row per driver per sprint": check_unique(sprint, DRIVER_RACE_KEY),
        "sprint: points 0..8": check_between(sprint, "points", 0, 8),
        # qualifying
        "qualifying: one row per driver per race": check_unique(quali, DRIVER_RACE_KEY),
        "qualifying: Q1 times 40..200 s": check_between(quali, "q1_seconds", 40, 200),
        # races
        "races: one row per round": check_unique(races, RACE_KEY),
        "races: rounds 1..N without gaps": check_rounds_complete(races),
        # lookups
        "drivers: unique id": check_unique(drivers, ["driver_id"]),
        "constructors: unique id": check_unique(constructors, ["constructor_id"]),
        "circuits: unique id": check_unique(circuits, ["circuit_id"]),
        # cross-table: no orphans
        "results -> races": check_exists_in(results, "round", races, "round"),
        "results -> drivers": check_exists_in(results, "driver_id", drivers, "driver_id"),
        "results -> constructors": check_exists_in(results, "constructor_id", constructors, "constructor_id"),
        "races -> circuits": check_exists_in(races, "circuit_id", circuits, "circuit_id"),
    }


# ---------- The rules for one OpenF1 race ----------

DRIVER_KEY = ["session_key", "driver_number"]
LAP_KEY = ["session_key", "driver_number", "lap_number"]


def check_not_empty(df):
    """The table must have at least one row."""
    return [] if len(df) else ["the table is empty"]


def check_one_tyre_per_lap(laps, stints):
    """Every completed lap must fall inside exactly one stint.

    Laps without a time are skipped: when a driver retires, OpenF1 lists the lap
    they never finished, but their last stint ends on the lap before.
    """
    laps = laps[laps["lap_seconds"].notna()]
    pairs = laps[LAP_KEY].merge(stints, on=DRIVER_KEY)
    inside = pairs[pairs["lap_number"].between(pairs["lap_start"], pairs["lap_end"])]
    found = inside.groupby(LAP_KEY).size()
    counts = found.reindex(laps.set_index(LAP_KEY).index, fill_value=0)
    bad = counts[counts != 1]
    if len(bad):
        return [f"{len(bad)} laps without exactly one stint, e.g. {bad.head(3).to_dict()}"]
    return []


def check_openf1_session(tables):
    """Run every rule for one race. Returns {rule description: list of problems}."""
    drivers, laps, stints = tables["drivers"], tables["laps"], tables["stints"]
    pit, weather, result = tables["pit"], tables["weather"], tables["session_result"]

    return {
        "drivers: not empty": check_not_empty(drivers),
        "laps: not empty": check_not_empty(laps),
        "result: not empty": check_not_empty(result),
        "drivers: one row per driver": check_unique(drivers, DRIVER_KEY),
        "laps: one row per driver per lap": check_unique(laps, LAP_KEY),
        "laps: key columns filled": check_not_null(laps, LAP_KEY),
        "laps: at least 40 s": check_between(laps, "lap_seconds", 40, float("inf")),
        "stints: one row per driver per stint": check_unique(stints, DRIVER_KEY + ["stint_number"]),
        "laps -> stints: exactly one tyre per completed lap": check_one_tyre_per_lap(laps, stints),
        "weather: track temperature 0..80 C": check_between(weather, "track_temp_c", 0, 80),
        "result: one row per driver": check_unique(result, DRIVER_KEY),
        "result: exactly one winner": check_group_size(
            result[result["position"] == 1], ["session_key"], 1, 1),
        # cross-table: no orphans
        "laps -> drivers": check_exists_in(laps, "driver_number", drivers, "driver_number"),
        "stints -> drivers": check_exists_in(stints, "driver_number", drivers, "driver_number"),
        "pit -> drivers": check_exists_in(pit, "driver_number", drivers, "driver_number"),
        "result -> drivers": check_exists_in(result, "driver_number", drivers, "driver_number"),
    }


# ---------- The rules for the telemetry of one driver in one race ----------

def check_lap_distance(telemetry, tolerance=0.05):
    """Every lap is the same track, so every lap's distance must be close to the middle one."""
    distance = telemetry.groupby("lap_number")["distance_m"].max()
    typical = distance.median()
    bad = distance[(distance / typical - 1).abs() > tolerance]
    if len(bad):
        return [f"{len(bad)} laps are not close to {typical:.0f} m, e.g. {bad.head(3).round().to_dict()}"]
    return []


def check_telemetry(telemetry, laps):
    """Run every rule for one driver. Returns {rule description: list of problems}."""
    finished = laps[laps["lap_seconds"].notna()]
    return {
        "telemetry: not empty": check_not_empty(telemetry),
        "telemetry: one row per moment": check_unique(telemetry, ["driver_number", "sample_time_utc"]),
        "telemetry: key columns filled": check_not_null(
            telemetry, LAP_KEY + ["sample_time_utc", "distance_m", "speed_kph"]),
        "telemetry: speed 0..400 km/h": check_between(telemetry, "speed_kph", 0, 400),
        "telemetry: every finished lap has data": check_exists_in(
            finished, "lap_number", telemetry, "lap_number"),
        "telemetry: every lap about equally long": check_lap_distance(telemetry),
    }


def print_report(report, card="FAIL"):
    """Show PASS, or the card (FAIL or WARN), for each rule."""
    for rule, problems in report.items():
        print(("PASS  " if not problems else card + "  ") + rule)
        for problem in problems:
            print("        -", problem)


# The tray: every result of this run. The logbook collects them when the run ends.
REMEMBERED: list[dict] = []


def remember_report(report, source, season=None, session_key=None, card="fail"):
    """Put every result in the tray, as rows for the log_check table.
    card: what a problem means, "fail" (red card) or "warn" (yellow card)."""
    for rule, problems in report.items():
        REMEMBERED.append({
            "source": source, "season": season, "session_key": session_key, "rule": rule,
            "result": card if problems else "pass",
            "problems": "; ".join(problems) or None,
        })


def raise_if_failed(report, source="unknown", season=None, session_key=None):
    """Remember every result, then stop the pipeline if any rule failed."""
    remember_report(report, source, season, session_key)
    failed = {rule: problems for rule, problems in report.items() if problems}
    if failed:
        raise DataQualityError(f"{len(failed)} check(s) failed: {list(failed)}")
