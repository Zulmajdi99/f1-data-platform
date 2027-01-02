"""Results & history: what really happened since 1950. Facts only, no predictions."""
from html import escape

import pandas as pd
import streamlit as st

from f1platform import badges, driver_car, look, seasons_page, tracks
from f1platform.flags import people_flag, with_flag
from f1platform.page_parts import KEEP, open_ratings, open_tracks, race_names, section


@st.cache_resource(show_spinner="Opening the history book...")
def open_seasons():
    return seasons_page.read_tables()


@st.cache_data(show_spinner=False, max_entries=300)
def write_once(what: str, *about) -> str:
    """Make one table of seasons_page, and keep it. So the next click is fast."""
    return getattr(seasons_page, what)(open_seasons(), *about)


def choose_season(tables: dict, name: str, place=st) -> int:
    seasons = sorted(tables["season_results"]["season"].unique().tolist(), reverse=True)
    return place.selectbox("Season", seasons, key=f"{name}_season", **KEEP)


clicks = st.components.v2.component(
    "clicks", html='<div class="clicks"></div>', js=look.CLICKS, isolate_styles=False)


def clickable(html: str, key: str) -> None:
    """Show our own HTML. A click on a button in it fills in the boxes of the tab where it goes."""
    def go() -> None:
        what, *which = st.session_state[key].go.split(":")
        if what == "race":
            season, round_ = map(int, which)
            st.session_state.update({"results_season": season, f"results_race_{season}": round_})
        else:
            box = "history_track" if what == "track" else f"profile_{what}"
            st.session_state[box] = which[0]

    clicks(data={"html": html}, key=key, on_go_change=go)


def jump_back(key: str) -> None:
    """Somebody clicked the barrier in a list. It is not a real choice, so keep the last one."""
    if st.session_state[key] == seasons_page.BARRIER:
        st.session_state[key] = st.session_state[f"{key}_before"]


def choose(label: str, options: list, first, key: str, format_func, place=st):
    """A select box that a click can fill in too. first = the choice at the start."""
    if key not in st.session_state:
        st.session_state[key] = first if first in options else options[0]
    st.session_state[f"{key}_before"] = st.session_state[key]
    return place.selectbox(label, options, key=key, format_func=format_func, on_change=jump_back,
                           args=(key,), **KEEP)


def show_schedule(tables: dict) -> None:
    pages, results = seasons_page.read_diary()
    race = seasons_page.next_race()
    if race is not None:
        days = (race["first_day"] - pd.Timestamp.today().date()).days
        boxes = st.columns(3)
        boxes[0].metric("Next race", race["race"])
        boxes[1].metric("Weekend", seasons_page.weekend(race))
        boxes[2].metric("Starts in", f"{days} days" if days > 1 else "1 day" if days == 1 else "Now!")
    with section(f"The calendar of {seasons_page.NEXT}"):
        clickable(seasons_page.schedule_html(tables, pages, results), "click_schedule")
        st.caption("Click a Grand Prix to see the history of its track. Red row = the next race. Our diary = the bets for Bahrain now, and from round 4 on "
                   "the three drivers with the best podium chances. As of 31 December 2026: the four races "
                   "in the Middle East may still change.")


def show_results(tables: dict) -> None:
    left, middle, right = st.columns([1, 2, 1])
    season = choose_season(tables, "results", left)
    results = seasons_page.one_season(tables["season_results"], season)
    races = seasons_page.one_season(tables["season_races"], season).set_index("round")["race_name"]
    done = [0, *sorted(results["round"].unique().tolist())]
    round_ = middle.selectbox("Race", done, key=f"results_race_{season}", format_func=lambda one:
                              with_flag(f"{one}. {races[one]}") if one else "All races", **KEEP)
    if not round_:
        with section(f"All races of {season}"):
            clickable(write_once("race_list", season), "click_races")
            st.caption("Click a Grand Prix to open its result.")
        return
    st.button("All races", icon=":material/arrow_back:", key="results_back", on_click=lambda:
              st.session_state.update({f"results_race_{season}": 0}))
    sprint = (results[results["round"] == round_]["event"] == "sprint").any()
    timed = not seasons_page.one_race(tables["season_qualifying"], season, round_).empty
    event = right.radio("Which one?", ["Grand Prix", *(["Sprint"] if sprint else []),
                                       *(["Qualifying"] if timed else [])],
                        horizontal=True, key=f"results_event_{season}_{round_}", **KEEP)
    if event == "Qualifying":
        with section(f"{races[round_]} {season}, qualifying"):
            clickable(write_once("qualifying_result", season, round_), "click_qualifying")
            if not seasons_page.has_times(tables, season, round_):
                st.info("Our source has the places of this qualifying, but not the lap times.")
            st.caption(seasons_page.qualifying_rule(season) + " The start of "
                       "the race can be different, because of penalties"
                       + (", or a sprint in 2021 and 2022." if season in (2021, 2022) else ".")
                       + (" This is the qualifying for the Grand Prix, not for the sprint." if sprint
                          else ""))
        return
    with section(f"{races[round_]} {season}" + (", the sprint" if event == "Sprint" else "")):
        clickable(write_once("race_result", season, round_, seasons_page.EVENTS[event]), "click_result")
        st.caption("Click a driver to see every season. Won or lost = places between the start and the finish. Green = went forward." + seasons_page.old_words(tables, season, round_))


def ratings_of(season: int) -> dict[str, float]:
    """How fast every driver is in the race without the car. Empty if we have no rating."""
    try:
        data = open_ratings()["Race"]
    except FileNotFoundError:
        return {}
    if season not in set(data.cars.table["season"]):
        return {}
    return {driver: float(data.drivers.column(driver, season).mean())
            for driver in driver_car.seats(data, season)["driver_id"]}


def show_standings(tables: dict) -> None:
    left, right = st.columns(2)
    season = choose_season(tables, "standings", left)
    who = right.radio("Whose championship?", ["Drivers", "Teams"], horizontal=True,
                      key="standings_who", **KEEP).lower()
    ratings = ratings_of(season) if who == "drivers" else None
    with section(f"The championship of {season}"):
        clickable(write_once("standing_html", season, who, ratings), "click_standings")
        words = f"Click a {who.removesuffix('s')} to see every season. " + seasons_page.points_rule(season, who)
        if ratings:
            words += (" Without the car = our own estimate from \"Driver or car?\": race pace in % "
                      "against an average driver in the same car. So you see who is high because of "
                      "the car, and who is good in a slow one. It is an estimate, not a fact.")
        if who == "teams" and (season, "racing_point") in seasons_page.PENALTIES:
            words += " Racing Point lost 15 points as a penalty for copied brake ducts."
        st.caption(words)


def show_profile(tables: dict, who: str) -> None:
    """Choose one driver or one team, and see every season."""
    if who == "drivers":
        label = seasons_page.names(tables)
    else:
        label = {one: driver_car.team_name(one)
                 for one in tables["season_results"]["constructor_id"].unique()}
    ids = seasons_page.now_first(tables, who, label)
    with section("One driver, season by season" if who == "drivers" else
                 "One team, season by season"):
        people = tables["season_drivers"].set_index("driver_id")["nationality"]

        newest = tables["season_results"]["season"].max()

        def shown(one: str) -> str:
            if one == seasons_page.BARRIER:
                return f"────────  Previous {who}  ────────"
            return f"{people_flag(people[one])} {label[one]}" if who == "drivers" else badges.with_badge(one)

        first = {"drivers": "max_verstappen", "teams": "mercedes"}[who]
        name = choose(who.removesuffix("s").title(), ids, first, f"profile_{who}", shown)
        every = seasons_page.numbers(tables, who, name)
        for box, (title, key) in zip(st.columns(3), [("World titles", "titles"), ("Wins", "wins"),
                                                     ("Podiums", "podiums")], strict=True):
            box.metric(title, every[key])
        st.html(write_once("by_season", who, name))
        st.caption(f"In the list, the {who} of {newest} come first. Below the line are "
                   "all others, from A to Z. You can also type a name. The three big numbers count everything since 1950, Grands Prix only. The table starts in "
                   f"{tables['season_results']['season'].min()}." + (" A team that changed its name starts again at 0: "
                   "Audi was Sauber before, and RB was AlphaTauri." if who == "teams" else ""))


def show_people(tables: dict, who: str) -> None:
    """The cards of all drivers or all teams of one season, and one profile."""
    season = choose_season(tables, who, st.columns(3)[0])
    clickable(write_once("driver_cards" if who == "drivers" else "team_cards", season), f"click_{who}")
    if who == "teams" and season < seasons_page.FIRST_TEAM_TITLE:
        st.caption(seasons_page.points_rule(season, who))
    show_profile(tables, who)


def show_track_history(tables: dict) -> None:
    """Every race on one track since 1950, and who won most."""
    podiums = tables["podiums"]
    listed = seasons_page.track_list(podiums)
    ids = list(listed)
    track = choose("Track", ids, "sepang", "history_track", listed.get, st.columns(2)[0])
    story = seasons_page.track_story(podiums, track)
    boxes = st.container(key="track_facts").columns([2, 3, 5, 5, 4])
    boxes[0].metric("Races", story["races"])
    boxes[1].metric("First and last", f"{story['first']} - {story['last']}")
    boxes[2].metric("Last winner", story["newest"])
    boxes[3].metric("Most wins, driver", seasons_page.best_words(story["drivers"]))
    boxes[4].metric("Most wins, team", seasons_page.best_words(story["teams"]))
    try:
        points = open_tracks(race_names())[1]
        lap = points[points["circuit_id"] == track]
    except FileNotFoundError:
        lap = pd.DataFrame()
    columns = st.columns([1, 1] if lap.empty else [3, 3, 2], gap="large")
    for column, who in zip(columns, ["drivers", "teams"], strict=False):
        column.markdown(f"**Wins per {who.removesuffix('s')}**")
        column.altair_chart(seasons_page.draw_most(podiums, track, who), width="stretch")
    if not lap.empty:
        columns[2].markdown("**The track today**")
        columns[2].altair_chart(tracks.draw_map(lap).properties(width=230, height=230))
    st.caption("The colour of a driver is the team of the newest win here. At most 12 names.")
    with section("Every race here"):
        clickable(write_once("winners_html", track), "click_history")
        st.caption("Click a race to see its result. In the 1950s two drivers could share one car, so a race "
                   "can have two winners. In old seasons a team counts apart for every engine, like "
                   "Lotus-Climax and Lotus-Ford.")


def show_champions(tables: dict) -> None:
    champions = tables["champions"]
    for column, who in zip(st.columns(2, gap="large"), ["drivers", "teams"], strict=True):
        column.markdown(f"**Most titles, {who}**")
        best = seasons_page.most_titles(champions, who)
        column.html(look.table(["", "Titles", "Last one"], [
            [escape(row.name), str(row.titles), str(row.last)]
            for row in best.itertuples(index=False)], right=("Titles", "Last one")))
    with section("Every champion since 1950"):
        st.html(write_once("champions_html"))
        st.caption("Teams have their own title since 1958. In old seasons a team counts apart for every "
                   "engine, so the titles of Lotus are split over a few names.")


def show_page() -> None:
    try:
        tables = open_seasons()
    except FileNotFoundError:
        st.info("The results are not there yet. Run this first: python -m f1platform seasons")
        return
    tabs = st.tabs([":material/calendar_month: Schedule", ":material/flag: Results",
                    ":material/format_list_numbered: Standings", ":material/person: Drivers",
                    ":material/groups: Teams", ":material/route: Track history",
                    ":material/emoji_events: Champions"])
    with tabs[0]:
        show_schedule(tables)
    with tabs[1]:
        show_results(tables)
    with tabs[2]:
        show_standings(tables)
    with tabs[3]:
        show_people(tables, "drivers")
    with tabs[4]:
        show_people(tables, "teams")
    with tabs[5]:
        show_track_history(tables)
    with tabs[6]:
        show_champions(tables)
    st.divider()
    st.caption("Results from [Jolpica-F1](https://github.com/jolpica/jolpica-f1), under "
               "[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), not for sale. "
               "Wins and podiums are counted by us, points too since 2010.")


show_page()
