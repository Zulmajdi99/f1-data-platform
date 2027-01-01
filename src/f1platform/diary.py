"""The prediction diary of 2027: write first, race later.

One file, diary/2027.jsonl, with one page per line. It lives in git, so everybody can see when a page
was pushed. The rules, fixed before the season:

- A page only counts if it was written before the next race starts.
- Old pages are never changed. Every page holds the fingerprint of the page before it, so a change
  in an old page breaks the chain, and check_chain finds it.
- Page 1 = the forecast of notebook 52 and our bets. After round 3 and every later round: the title
  chances (the simulator) and the podium chances of the next race (the dice).

Next to it stands diary/2027_results.csv with the real results, for the "Prediction diary" tab of the page. That
file is not a part of the diary: it is made again every time.
"""
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from f1platform import dice, simulator
from f1platform.settings import PROJECT_ROOT
from f1platform.simulator import FIRST_ROUND
from f1platform.title_fight import WHO, season_table

SEASON = 2027
FOLDER = PROJECT_ROOT / "diary"
FIRST_DAY = "2027-03-12T00:00:00+00:00"     # Bahrain, the first practice day
BETS = {"Dee": {"drivers": "max_verstappen", "teams": "mercedes", "verstappen_wins": 12,
                "bahrain": "max_verstappen"},
        "Claude": {"drivers": "antonelli", "teams": "mercedes", "verstappen_wins": 7,
                   "bahrain": "antonelli"}}
DIGITS = 4


# ---------- The book ----------


def fingerprint(page: dict) -> str:
    """64 letters and digits that change completely if one sign of the page changes (SHA-256)."""
    text = json.dumps({key: value for key, value in page.items() if key != "fingerprint"},
                      sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()


def book(season: int = SEASON, folder: Path | None = None) -> Path:
    return (folder or FOLDER) / f"{season}.jsonl"


def read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]


def check_chain(pages: list[dict]) -> list[str]:
    """Everything that is wrong with the diary. An empty list = nobody changed a page."""
    problems, before = [], ""
    for number, page in enumerate(pages, start=1):
        if page["page"] != number:
            problems.append(f"Page {number} has the number {page['page']}")
        if page["fingerprint"] != fingerprint(page):
            problems.append(f"Page {number} was changed after it was written")
        if page["before"] != before:
            problems.append(f"Page {number} does not follow the page before it")
        if page["written_at"] >= page["deadline"]:
            problems.append(f"Page {number} was written too late")
        before = page["fingerprint"]
    return problems


def add(path: Path, content: dict, deadline: str, now: datetime | None = None) -> dict:
    """Write one new page at the end. Refuses if it is too late, or if the book is damaged."""
    pages = read(path)
    problems = check_chain(pages)
    if problems:
        raise ValueError("The diary is damaged: " + "; ".join(problems))
    written_at = (now or datetime.now(UTC)).isoformat(timespec="seconds")
    if written_at >= deadline:
        raise ValueError(f"Too late: this page had to be written before {deadline}")
    if pages and pages[-1]["after_round"] >= content["after_round"]:
        raise ValueError(f"There is already a page after round {content['after_round']}")
    page = {"page": len(pages) + 1, "written_at": written_at, "deadline": deadline, **content,
            "before": pages[-1]["fingerprint"] if pages else ""}
    page["fingerprint"] = fingerprint(page)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as file:
        file.write(json.dumps(page, ensure_ascii=False) + "\n")
    return page


# ---------- What goes on a page ----------


def to_dict(names: pd.Series, numbers: pd.Series) -> dict[str, float]:
    return {name: round(float(number), DIGITS) for name, number
            in zip(names, numbers, strict=True)}


def first_page(chances: pd.DataFrame, bets: dict = BETS) -> dict:
    """The forecast before the season. chances = the table next_chances of forecast_page."""
    title, simple = {}, {}
    for who, table in chances.groupby("who"):
        title[who] = to_dict(table["id"], table["title"])
        simple[who] = to_dict(table["id"], table["again"])
    return {"after_round": 0, "title": title, "simple_title": simple, "bets": bets}


def round_page(points: pd.DataFrame, results: pd.DataFrame, rules: simulator.Rules, after: int,
               throws: int = simulator.THROWS) -> dict:
    """After a round of ONE season. Later rounds may be in the tables: only their calendar is used.

    The simple rules: the leader wins the title, and the podium chance is the podium share so far."""
    if after < FIRST_ROUND:
        raise ValueError(f"The simulator needs {FIRST_ROUND} races, and there are only {after}")
    title, simple = {}, {}
    for who, games in simulator.play(points, results, after, rules, throws, seed=after).items():
        table, name = games.table(), WHO[who]
        leader = season_table(points[points["round"] <= after], who, only_last=True)
        leader = leader.loc[leader["rank"] == 1, name].item()
        title[who] = to_dict(table[name], table["title"])
        simple[who] = {leader: 1.0}
    past = results[results["round"] <= after]
    race = dice.next_race(dice.rate(past, rules.dice), rules.dice, throws, seed=after)
    so_far = (past["position"] <= 3).groupby(past["driver_id"]).mean()
    return {"after_round": after, "title": title, "simple_title": simple,
            "podium": to_dict(race["driver_id"], race["podium"]),
            "simple_podium": to_dict(race["driver_id"], race["driver_id"].map(so_far))}


def next_start(races: pd.DataFrame, after: int) -> str:
    """When the next race starts (UTC). races = the silver table races of ONE season."""
    start = races.loc[races["round"] == after + 1, "race_start_utc"]
    if start.empty:
        raise ValueError("The season is over, there is no next race")
    return start.item().isoformat()


# ---------- The score ----------


def miss(chances: dict[str, float], winners: set[str]) -> float:
    """The sum over all names of (chance - what happened)^2. 0 = sure and right."""
    names = set(chances) | winners
    return float(sum((chances.get(name, 0.0) - (name in winners))**2 for name in names))


def score(pages: list[dict], results: pd.DataFrame, champions: dict[str, str] | None = None
          ) -> pd.DataFrame:
    """One row per page. podium_... needs the next race, title_... needs the champions.

    results = ONE season. champions = {"drivers": ..., "teams": ...} when the season is over."""
    rows = []
    for page in pages:
        row = {"page": page["page"], "after_round": page["after_round"],
               "podium": np.nan, "simple_podium": np.nan, "title": np.nan, "simple_title": np.nan}
        race = results[(results["round"] == page["after_round"] + 1) & (results["position"] <= 3)]
        if "podium" in page and not race.empty:
            real = set(race["driver_id"])
            row["podium"] = miss(page["podium"], real)
            row["simple_podium"] = miss(page["simple_podium"], real)
        if champions:
            row["title"] = miss(page["title"]["drivers"], {champions["drivers"]})
            row["simple_title"] = miss(page["simple_title"]["drivers"], {champions["drivers"]})
        rows.append(row)
    return pd.DataFrame(rows)


def verdict(scores: pd.DataFrame, draws: int = 10_000) -> dict[str, float]:
    """Podiums: are we better than the simple rule? The range comes from redrawing the races."""
    better = (scores["simple_podium"] - scores["podium"]).dropna().to_numpy()
    means = np.random.default_rng(0).choice(better, (draws, len(better))).mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return {"races": len(better), "races_won": int((better > 0).sum()),
            "better_by": float(better.mean()), "low": float(low), "high": float(high)}


def rehearse(points: pd.DataFrame, results: pd.DataFrame, races: pd.DataFrame, season: int,
             folder: Path, throws: int = simulator.THROWS) -> list[dict]:
    """Pretend that an old season is happening now: one page on the day after every race."""
    rules = simulator.learn_rules(points, results, season)
    points, results = (table[table["season"] == season] for table in (points, results))
    starts = races.set_index("round")["race_start_utc"]
    for after in range(FIRST_ROUND, int(results["round"].max())):
        add(book(season, folder), round_page(points, results, rules, after, throws),
            next_start(races, after), now=starts[after] + pd.Timedelta(days=1))
    return read(book(season, folder))


# ---------- The real results, for the page ----------


def results_path(season: int = SEASON, folder: Path | None = None) -> Path:
    return (folder or FOLDER) / f"{season}_results.csv"


def save_results(points: pd.DataFrame, races: pd.DataFrame, path: Path) -> Path:
    """points and races = ONE season. The column races says how many races the calendar has."""
    path.parent.mkdir(parents=True, exist_ok=True)
    points.assign(races=int(races["round"].max())).to_csv(path, index=False, lineterminator="\n")
    return path


def read_results(path: Path) -> pd.DataFrame | None:
    """None = no race yet."""
    return pd.read_csv(path) if path.exists() else None


# ---------- The command: python -m f1platform diary ----------


def write_next(folder: Path | None = None, now: datetime | None = None) -> dict:
    """Page 1, or the page after the newest round that is in silver. The results are saved first,
    so the tab also gets them when it is too early or too late for a new page."""
    from f1platform import forecast_page
    from f1platform.silver import read_silver
    from f1platform.teammates import load_results
    from f1platform.title_fight import SEASONS, load_points

    path = book(folder=folder)
    if not read(path):
        return add(path, first_page(forecast_page.read_tables()["next_chances"]), FIRST_DAY, now)
    seasons = sorted({*SEASONS, SEASON})
    points, results = load_points(seasons), load_results(seasons)
    races = read_silver("jolpica", "races", {"season": SEASON})
    save_results(points[points["season"] == SEASON], races, results_path(folder=folder))
    rules = simulator.learn_rules(points, results, SEASON)
    points, results = (table[table["season"] == SEASON] for table in (points, results))
    after = int(results["round"].max())
    return add(path, round_page(with_calendar(points, races), results, rules, after),
               next_start(races, after), now)


def with_calendar(points: pd.DataFrame, races: pd.DataFrame) -> pd.DataFrame:
    """Add the races that still come, without drivers, so the simulator knows what is left."""
    from f1platform.season_forecast import next_calendar

    left = next_calendar()
    left = left[(left["round"] > points["round"].max()) & left["round"].isin(races["round"])]
    return pd.concat([points, left], ignore_index=True)
