"""The "Prediction diary" tab: the sealed pages, the bets and the score. It only reads, it never writes.

The two files in diary/ are in git, so the online page can read them directly.
"""
from datetime import datetime
from html import escape

import pandas as pd

from f1platform import badges, diary, look
from f1platform.forecast_page import TEAM_OF
from f1platform.season_forecast import RACES
from f1platform.simulator_page import percent
from f1platform.title_fight import WHO, season_table
from f1platform.title_page import nice

SHOWN = 6                                   # bars per list
MAX = "max_verstappen"


def read_pages() -> list[dict]:
    return diary.read(diary.book())


def read_results() -> pd.DataFrame | None:
    return diary.read_results(diary.results_path())


# ---------- What really happened ----------


def grands_prix(results: pd.DataFrame | None) -> pd.DataFrame:
    """Only the Sunday races, with the columns that diary.score needs."""
    if results is None:
        return pd.DataFrame(columns=["round", "driver_id", "position"])
    return results[results["event"] == "grand prix"].rename(columns={"place": "position"})


def winners(results: pd.DataFrame | None) -> dict[int, str]:
    """round -> who won."""
    races = grands_prix(results)
    return races[races["position"] == 1].set_index("round")["driver_id"].to_dict()


def teams_now(results: pd.DataFrame | None) -> dict[str, str]:
    """The team of every driver: the plan for 2027, or the newest race if it is different."""
    races = grands_prix(results)
    if races.empty:
        return TEAM_OF
    return {**TEAM_OF, **badges.teams_of(races)}


def leaders(results: pd.DataFrame | None) -> tuple[dict[str, str], bool]:
    """Who leads both championships, and if the season is over (then they are the champions)."""
    races = grands_prix(results)
    if races.empty:
        return {}, False
    done = races["round"].max()
    points = results[results["round"] <= done]
    first = {who: season_table(points, who, only_last=True).query("rank == 1")[name].item()
             for who, name in WHO.items()}
    return first, bool(done >= results["races"].max())


# ---------- The seal ----------


def day(moment: str) -> str:
    date = datetime.fromisoformat(moment)
    return f"{date.day} {date:%B %Y}"


def seal(pages: list[dict]) -> str:
    """The newest page, and the check of the whole chain."""
    problems, last = diary.check_chain(pages), pages[-1]
    if problems:
        return ('<div class="seal broken"><div class="big">' + look.icon("lock_open")
                + '</div><div><b>The seal is broken</b>'
                f'<br><small>{escape(". ".join(problems))}.</small></div></div>')
    title = "Page 1 is sealed" if len(pages) == 1 else f"All {len(pages)} pages are sealed"
    written = datetime.fromisoformat(last["written_at"])
    return (f'<div class="seal"><div class="big">{look.icon("lock")}</div>'
            f'<div><b>{title}</b><br><small>'
            f'Page {last["page"]} was written on {day(last["written_at"])} at {written:%H:%M} UTC. '
            f'It had to be ready before {day(last["deadline"])}. Checked just now: nobody changed '
            'a page.</small></div></div>')


# ---------- The bets ----------


def line(picture: str, label: str, value: str, news: str = "") -> str:
    small = f"<small>{news}</small>" if news else ""          # news = ready-made HTML
    return (f'<div class="bet">{picture}<span>{escape(label)}{small}</span>'
            f"<b>{escape(value)}</b></div>")


def verdict(right: bool, final: bool = True) -> str:
    if final:
        return (look.icon("check_circle", "good") + " right" if right else
                look.icon("cancel", "bad") + " wrong")
    return "leads now" if right else "does not lead now"


def bet_cards(page: dict, results: pd.DataFrame | None, teams: dict[str, str]) -> str:
    """The bets of page 1 with the news of the season, and the favourites of the computer."""
    won = winners(results)
    first, over = leaders(results)
    wins = list(won.values()).count(MAX)

    def picture(name: str, who: str = "drivers") -> str:
        return badges.image(badges.badge(name, who, teams), nice(name, who))

    def title_line(who: str, name: str, value: str | None = None) -> str:
        news = verdict(first[who] == name, over) if first else ""
        label = {"drivers": "Best driver", "teams": "Best team"}[who]
        return line(picture(name, who), label, value or nice(name, who), news)

    shown = []
    for person, bet in page["bets"].items():
        count = bet["verstappen_wins"]
        news = verdict(wins == count) if over else f"{wins} so far" if won else ""
        bahrain = verdict(won[1] == bet["bahrain"]) if 1 in won else ""
        rows = [title_line("drivers", bet["drivers"]), title_line("teams", bet["teams"]),
                line(picture(bet["bahrain"]), "Wins in Bahrain", nice(bet["bahrain"], "drivers"),
                     bahrain),
                line(picture(MAX), "Verstappen wins", f"{count} of {RACES}", news)]
        shown.append(bet_card(person, "Bet for 2027", rows, "red" if not shown else "silver"))
    rows = []
    for who in WHO:
        name = max(page["title"][who], key=page["title"][who].get)
        chance = percent(page["title"][who][name])
        rows.append(title_line(who, name, f"{nice(name, who)} {chance}"))
    shown.append(bet_card("The computer", "Forecast, only for fun", rows, "silver"))
    return look.cards(*shown)


def bet_card(name: str, what: str, rows: list[str], colour: str) -> str:
    return (f'<div class="card {colour}"><div class="name">{escape(name)}</div>'
            f'<div class="what">{escape(what)}</div>{"".join(rows)}</div>')


# ---------- One page ----------


def page_name(page: dict) -> str:
    when = "before the season" if page["after_round"] == 0 else f"after round {page['after_round']}"
    return f"Page {page['page']}, {when}"


def bars(chances: dict[str, float], who: str, teams: dict[str, str]) -> str:
    """The biggest chances as coloured bars, each with its badge."""
    parts = []
    for name, chance in sorted(chances.items(), key=lambda pair: -pair[1])[:SHOWN]:
        colour = badges.colour(teams.get(name) if who == "drivers" else name)
        picture = badges.image(badges.badge(name, who, teams), nice(name, who), 36)
        parts.append(f'<div class="bar">{picture}<div class="of">{escape(nice(name, who))}</div>'
                     f'<div class="line"><div style="width:{100 * chance:.0f}%;'
                     f'background:{colour}"></div></div><b>{escape(percent(chance))}</b></div>')
    return "".join(parts)


def chances(page: dict, teams: dict[str, str]) -> dict[str, str]:
    """Two lists: the drivers' title, and the next podium (or the teams' title on page 1)."""
    shown = {"Drivers' champion": bars(page["title"]["drivers"], "drivers", teams)}
    if "podium" in page:
        shown[f"On the podium in round {page['after_round'] + 1}"] = bars(
            page["podium"], "drivers", teams)
    else:
        shown["Teams' champion"] = bars(page["title"]["teams"], "teams", teams)
    return shown


# ---------- The score ----------


def score_table(pages: list[dict], results: pd.DataFrame | None) -> pd.DataFrame:
    """One row per race that we guessed and that is finished, the newest first."""
    scores = diary.score(pages, grands_prix(results)).dropna(subset=["podium"])
    return pd.DataFrame({
        "Round": scores["after_round"] + 1, "Our miss": scores["podium"].round(2),
        "Simple rule": scores["simple_podium"].round(2),
        "Better?": (scores["podium"] < scores["simple_podium"]).map(badges.mark),
    }).iloc[::-1].reset_index(drop=True)
