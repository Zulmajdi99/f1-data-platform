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


def print_report(report):
    """Show a tick or a cross for each rule."""
    for rule, problems in report.items():
        print(("PASS  " if not problems else "FAIL  ") + rule)
        for problem in problems:
            print("        -", problem)


def raise_if_failed(report):
    """Stop the pipeline if any rule failed."""
    failed = {rule: problems for rule, problems in report.items() if problems}
    if failed:
        raise DataQualityError(f"{len(failed)} check(s) failed: {list(failed)}")
