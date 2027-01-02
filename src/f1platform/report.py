"""The health report: one web page that says how the pipeline and the data are doing.

It only reads. It never changes the data, and it never writes in the logbook.
"""
from html import escape
from pathlib import Path

import pandas as pd
from sqlalchemy import Engine, func, select

from f1platform.settings import settings
from f1platform.silver import read_silver, silver_path
from f1platform.strange import find_strange, race_numbers
from f1platform.tables import (
    dim_race,
    fact_lap,
    fact_pit_stop,
    fact_race_result,
    log_check,
    log_run,
)

REPORT_PATH = settings.data_dir / "reports" / "health.html"
OLD_ROOT = settings.data_dir / "history"  # 1950-2020, the same folder as history.HISTORY
FULL_QUALIFYING = 2003                   # before this, Jolpica misses many (or all) qualifyings
FIRST_SEASON = 2021                      # older seasons in the logbook were only practice
CUT_OFF_AFTER = pd.Timedelta(hours=2)    # still "running" after this? Then it was cut off
NEWEST_RUNS = 15                         # how many runs the page shows

CARDS = {"green": "✓", "yellow": "!", "red": "✕", "none": "·"}


class EmptyWarehouseError(Exception):
    """There are no races to report about yet."""


# ---------- Read ----------

def read_runs(engine: Engine) -> pd.DataFrame:
    """The whole logbook, oldest first. A run that never signed out counts as 'cut off'."""
    with engine.connect() as connection:
        runs = pd.read_sql(select(log_run).order_by(log_run.c.run_key), connection)
    runs["season"] = runs["season"].astype("Int64")
    for column in ("started_at", "finished_at"):
        runs[column] = pd.to_datetime(runs[column], utc=True)
    return runs


def read_failed_checks(engine: Engine, run_keys: list[int]) -> dict[int, list[str]]:
    """{run number: its red cards}, only for these runs."""
    query = select(log_check).where(log_check.c.run_key.in_(run_keys), log_check.c.result == "fail")
    found: dict[int, list[str]] = {}
    with engine.connect() as connection:
        for check in connection.execute(query):
            found.setdefault(check.run_key, []).append(f"{check.rule}: {check.problems}")
    return found


def read_sizes(engine: Engine) -> pd.DataFrame:
    """One row per season: how many results, laps and pit stops the warehouse holds."""
    sizes = {}
    with engine.connect() as connection:
        for name, fact in (("results", fact_race_result), ("laps", fact_lap),
                           ("pit stops", fact_pit_stop)):
            query = (select(dim_race.c.season, func.count())
                     .join_from(fact, dim_race).group_by(dim_race.c.season))
            sizes[name] = {season: rows for season, rows in connection.execute(query)}
    return pd.DataFrame(sizes).fillna(0).astype(int).sort_index()


def read_old_races(root: Path = OLD_ROOT) -> pd.DataFrame:
    """One row per race of 1950-2020: how many drivers have a result, and a place in qualifying.
    Jolpica misses many qualifyings before 2003. We know that, so there it is 0 and not strange.

    These seasons are files in data/history and not in the warehouse, because they have no laps."""
    seasons = []
    for shelf in sorted((root / "silver").glob("jolpica/races/season=*")):
        season = {"season": int(shelf.name.split("=")[1])}
        races = read_silver("jolpica", "races", season, root / "silver")[
            ["season", "round", "race_name"]]
        for column, name in (("drivers", "results"), ("qualified", "qualifying")):
            there = silver_path("jolpica", name, season, root / "silver").exists()
            rows = (read_silver("jolpica", name, season, root / "silver").groupby("round").size()
                    if there else {})
            races[column] = races["round"].map(rows).astype("float64")
        if season["season"] < FULL_QUALIFYING:
            races["qualified"] = races["qualified"].fillna(0)
        seasons.append(races)
    return pd.concat(seasons, ignore_index=True) if seasons else pd.DataFrame()


# ---------- Think ----------

def open_problems(runs: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    """Runs that failed, and that nobody has repaired yet.

    Repaired = the same command worked later, for the same season or for all seasons."""
    cut_off = (runs["status"] == "running") & (runs["started_at"] < now - CUT_OFF_AFTER)
    failed = runs[(runs["status"] == "failed") | cut_off]
    failed = failed[failed["season"].isna() | (failed["season"] >= FIRST_SEASON).fillna(False)]
    worked = runs[runs["status"] == "success"]

    def is_open(run: pd.Series) -> bool:
        later = worked[(worked["command"] == run["command"]) & (worked["run_key"] > run["run_key"])]
        same = later["season"].isna()
        if pd.notna(run["season"]):
            same |= (later["season"] == run["season"]).fillna(False)
        return not same.any()

    still_open = [run["run_key"] for _, run in failed.iterrows() if is_open(run)]
    return failed[failed["run_key"].isin(still_open)].drop_duplicates(["command", "season"], keep="last")


def yellow_cards(races: pd.DataFrame, now: pd.Timestamp) -> dict[tuple[int, int], list[str]]:
    """{(season, round): what is strange about this race}"""
    cards: dict[tuple[int, int], list[str]] = {}
    for season, group in races.groupby("season"):
        for rule, sentences in find_strange(group, now).items():
            for sentence in sentences:                   # "round 12 Belgian Grand Prix: 1 laps..."
                place, what = sentence.split(": ", 1)
                cards.setdefault((season, int(place.split()[1])), []).append(
                    f"{what} (rule: {rule})")
    return cards


def old_yellow_cards(old: pd.DataFrame) -> dict[tuple[int, int], list[str]]:
    """{(season, round): what is missing}. An old race needs its results and its qualifying."""
    cards: dict[tuple[int, int], list[str]] = {}
    for race in old.to_dict("records"):
        missing = [name for name, column in (("results", "drivers"), ("qualifying", "qualified"))
                   if pd.isna(race[column])]
        if missing:
            cards[race["season"], race["round"]] = [f"no {' and no '.join(missing)}"]
    return cards


# ---------- Write the page ----------

def when(moment: pd.Timestamp) -> str:
    """A time on the clock of this computer, e.g. "27 Dec 2026, 02:15"."""
    if pd.isna(moment):
        return "never"
    return f"{moment.to_pydatetime().astimezone():%d %b %Y, %H:%M}"


def races_word(number: int) -> str:
    return "1 race looks" if number == 1 else f"{number} races look"


def table(headers: list[str], rows: list[list[str]]) -> str:
    """An HTML table. The cells must be safe HTML already."""
    head = "".join(f"<th>{escape(header)}</th>" for header in headers)
    body = "".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows)
    return f'<div class="wide"><table><tr>{head}</tr>{body}</table></div>'


def badge(card: str, words: str) -> str:
    """A small colored sign, always together with a word."""
    return f'<span class="sign {card}">{CARDS[card]}</span> {escape(words)}'


def race_wall(races: pd.DataFrame, cards: dict) -> str:
    """One square per race. Point at a square to read what it is."""
    lines = []
    for season, group in races.groupby("season"):
        squares = []
        for race in group.to_dict("records"):
            found = cards.get((season, race["round"]), [])
            if found:
                card, words = "yellow", "; ".join(found)
            elif pd.isna(race["drivers"]):
                card, words = "none", "no data yet"
            else:
                card, words = "green", "looks normal"
            title = escape(f"{season} round {race['round']}, {race['race_name']}: {words}")
            squares.append(f'<span class="race {card}" title="{title}" tabindex="0">'
                           f'{race["round"]}<small>{CARDS[card]}</small></span>')
        lines.append(f'<div class="season"><b>{season}</b><div>{"".join(squares)}</div></div>')
    return "".join(lines)


def run_row(run: dict) -> list[str]:
    """One line of the logbook."""
    card = {"success": "green", "failed": "red"}.get(run["status"], "none")
    seconds = (run["finished_at"] - run["started_at"]).total_seconds()
    return [str(run["run_key"]), when(run["started_at"]), escape(run["command"]),
            "all" if pd.isna(run["season"]) else str(run["season"]),
            "by hand" if pd.isna(run["airflow_run_id"]) else "Airflow",
            badge(card, run["status"]),
            "" if pd.isna(seconds) else f"{seconds:.0f} s"]


def old_part(old: pd.DataFrame, cards: dict) -> str:
    """The seasons with only results: a square per race, and how much there is."""
    if old.empty:
        return ('<p class="quiet">Not downloaded yet. Run: python -m f1platform history</p>')
    first, last = old["season"].min(), old["season"].max()
    return (f'<p class="quiet">{first} to {last}, from Jolpica, in data/history. They have no laps '
            f'and no tyres, so they are not in the warehouse. {len(old)} races, '
            f'{old["drivers"].sum():,.0f} results and {old["qualified"].sum():,.0f} places in '
            f'qualifying (Jolpica has all of those since {FULL_QUALIFYING}).</p>{race_wall(old, cards)}')


def build_page(runs: pd.DataFrame, failed_checks: dict, races: pd.DataFrame, sizes: pd.DataFrame,
               now: pd.Timestamp, old: pd.DataFrame | None = None) -> tuple[str, str]:
    """Returns the verdict in one sentence, and the whole page."""
    problems = open_problems(runs, now)
    old = pd.DataFrame() if old is None else old
    old_cards = old_yellow_cards(old)
    cards = yellow_cards(races, now) | old_cards
    if len(problems):
        color, verdict = "red", f"{len(problems)} failed and not repaired yet"
    elif cards:
        color, verdict = "yellow", f"Everything runs. {races_word(len(cards))} strange"
    else:
        color, verdict = "green", "Everything runs and no race looks strange"

    loads = runs[(runs["command"] == "warehouse") & (runs["status"] == "success")]
    last_load = when(loads["finished_at"].max())
    names = {(race["season"], race["round"]): race["race_name"] for race in races.to_dict("records") + old.to_dict("records")}

    red_rows = [[str(run["run_key"]), escape(run["command"]),
                 "all" if pd.isna(run["season"]) else str(run["season"]), when(run["started_at"]),
                 "<br>".join(escape(line) for line in (
                     ["It was cut off before it could finish."] if run["status"] == "running" else
                     (run["message"] or "No reason given.").splitlines())
                     + failed_checks.get(run["run_key"], []))]
                for run in problems.astype(object).to_dict("records")]
    yellow_rows = [[str(season), str(round_), escape(names[season, round_]),
                    "<br>".join(escape(what) for what in found)]
                   for (season, round_), found in sorted(cards.items(), reverse=True)]
    size_rows = [[str(season), *(f"{number:,}" for number in row)]
                 for season, row in zip(sizes.index, sizes.to_numpy(), strict=True)]
    size_rows.append(["<b>Total</b>", *(f"<b>{number:,}</b>" for number in sizes.sum())])
    newest = runs.iloc[::-1].head(NEWEST_RUNS).astype(object).to_dict("records")

    tiles = "".join(f'<div class="tile"><small>{name}</small><b>{value}</b></div>' for name, value in (
        ("Failed, not repaired", len(problems)),
        ("Races that look strange", len(cards)),
        ("Races with laps", int(races["drivers"].notna().sum())),
        ("Older races, only results", int(old["drivers"].notna().sum()) if len(old) else 0),
        ("Warehouse last loaded", last_load)))

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>F1 pipeline health</title>
<style>{STYLE}</style>
</head>
<body>
<h1>F1 pipeline health</h1>
<p class="verdict {color}"><span class="sign {color}">{CARDS[color]}</span> {verdict}</p>
<p class="quiet">Made on {when(now)}</p>
<div class="tiles">{tiles}</div>

<h2>Red cards: failed and not repaired yet</h2>
{table(["Run", "Command", "Season", "Started", "Reason"], red_rows) if red_rows
 else '<p class="quiet">None.</p>'}

<h2>Seasons with laps</h2>
<p class="quiet">{badge("green", "looks normal")} &nbsp; {badge("yellow", "look at it")} &nbsp;
{badge("none", "no data yet")} &nbsp; Point at a square to see the race.</p>
{race_wall(races, cards)}

<h2>Older seasons: only results</h2>
{old_part(old, old_cards)}

<h2>Yellow cards: strange, but maybe right</h2>
{table(["Season", "Round", "Race", "What is strange"], yellow_rows) if yellow_rows
 else '<p class="quiet">None.</p>'}

<h2>What is in the warehouse</h2>
{table(["Season", *sizes.columns.str.capitalize()], size_rows)}

<h2>The last {len(newest)} runs</h2>
{table(["Run", "Started", "Command", "Season", "Started by", "Result", "Took"],
       [run_row(run) for run in newest])}
</body>
</html>
"""
    return verdict, page


STYLE = """
:root { color-scheme: light dark; --back: #fff; --ink: #191919; --quiet: #666; --line: #ddd;
        --none: #efefef; }
@media (prefers-color-scheme: dark) {
  :root { --back: #191919; --ink: #efefef; --quiet: #9c9c9c; --line: #383838; --none: #2b2b2b; } }
body { background: var(--back); color: var(--ink); font: 15px/1.5 system-ui, sans-serif;
       max-width: 960px; margin: 32px auto; padding: 0 16px; }
h1 { font-size: 24px; margin: 0; }
h2 { font-size: 17px; margin: 36px 0 8px; }
.quiet, small, th { color: var(--quiet); }
.verdict { font-size: 20px; margin: 12px 0 0; }
.sign { display: inline-block; width: 1.4em; line-height: 1.4em; text-align: center;
        border-radius: 4px; font-weight: 700; }
.green { --card: #0aac23; --on: #000; }
.yellow { --card: #fbb315; --on: #000; }
.red { --card: #dc3c3d; --on: #fff; }
.none { --card: var(--none); --on: var(--quiet); }
.sign, .race { background: var(--card); color: var(--on); }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(165px, 1fr)); gap: 12px;
         margin-top: 20px; }
.tile { border: 1px solid var(--line); border-radius: 8px; padding: 12px 14px; }
.tile small, .tile b { display: block; }
.tile b { font-size: 20px; font-weight: 600; }
.season { display: flex; gap: 12px; margin: 8px 0; }
.season b { width: 40px; line-height: 34px; }
.season div { display: flex; flex-wrap: wrap; gap: 3px; flex: 1; }
.race { width: 30px; height: 34px; border-radius: 4px; text-align: center; font-size: 12px;
        line-height: 16px; cursor: default; }
.race small { display: block; color: inherit; font-weight: 700; }
.race:hover, .race:focus { outline: 2px solid var(--ink); }
.wide { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; }
th, td { text-align: left; vertical-align: top; padding: 6px 12px 6px 0;
         border-bottom: 1px solid var(--line); }
th { font-weight: 500; font-size: 13px; }
td { font-variant-numeric: tabular-nums; }
"""


def make_report(engine: Engine, path: Path = REPORT_PATH, old_root: Path = OLD_ROOT) -> str:
    """Read everything, write the page, and return the verdict."""
    now = pd.Timestamp.now(tz="UTC")
    runs = read_runs(engine)
    sizes = read_sizes(engine)
    with engine.connect() as connection:
        seasons = connection.scalars(
            select(dim_race.c.season).distinct().order_by(dim_race.c.season)).all()
    if not seasons:
        raise EmptyWarehouseError("The warehouse is empty")
    races = pd.concat([race_numbers(engine, season) for season in seasons], ignore_index=True)
    failed_checks = read_failed_checks(engine, open_problems(runs, now)["run_key"].tolist())
    verdict, page = build_page(runs, failed_checks, races, sizes, now, read_old_races(old_root))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")
    return verdict
