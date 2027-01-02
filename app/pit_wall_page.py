"""The pit wall: your first page in the browser. Start it from the project folder with

    python -m streamlit run app/pit_wall_page.py
"""
import random
from dataclasses import replace
from html import escape

import pandas as pd
import streamlit as st

from f1platform import (
    badges,
    diary_page,
    driver_car,
    engineer,
    forecast_page,
    look,
    seasons_page,
    simulator_page,
    title_page,
    tracks,
)
from f1platform.duels import chance_curve, compare_moves, find_pairs, learn_duels
from f1platform.features import read_pre_race
from f1platform.flags import flag, people_flag, with_flag
from f1platform.flags import style as flags_style
from f1platform.laps import DRY, read_laps
from f1platform.luck import learn_luck, play, summary
from f1platform.pit_wall import (
    NEW_RACES,
    add_new_races,
    against_the_computer,
    check_plan,
    circuit_names,
    draw_stints,
    draw_wins,
    radio_call,
    stints,
    track_name,
)
from f1platform.replay import (
    all_drivers,
    check_races,
    computer_drives,
    make_replay,
    next_question,
    nice_name,
    real_plans,
    seconds_lost,
)
from f1platform.strategy import all_strategies, learn

FIRST_LOCKED_SEASON = 2026      # the strategy tabs learned from 2021 to 2025, as in the exam
NOT_PLAYABLE = "  ·  not playable"            # behind the name of such an old race

st.set_page_config(page_title="The pit wall", page_icon=":material/sports_score:", layout="wide")


def section(title: str):
    """A box with a thin border and a title. Use it like this: with section("The score"):"""
    box = st.container(border=True)
    box.subheader(title)
    return box


def show_names(table: pd.DataFrame, place=st) -> None:
    """A table with small pictures: the badges in the first column, and a tick or a cross."""
    picture = st.column_config.ImageColumn
    place.dataframe(table, hide_index=True, width="stretch", height="content", column_config={
        "Badge": picture("", width=40), "Right?": picture(width=60), "Better?": picture(width=60)})


@st.cache_resource(show_spinner="Learning from the earlier races...")
def learn_once():
    """This takes a few seconds, so we do it only once and keep the answer."""
    laps = read_laps()
    laps = laps[laps["season"] < FIRST_LOCKED_SEASON]
    known = learn(laps)
    return add_new_races(circuit_names(laps)), known, learn_luck(laps), learn_duels(known, find_pairs(laps))


@st.cache_resource(show_spinner="Opening the old races...")
def open_old_races():
    """All races, the newest on top. The column reason says why we cannot replay a race. 2026 may be
    here: for every race the computer learns only from the seasons before it."""
    laps = read_laps()
    plans = real_plans(laps)
    races = check_races(laps, plans)
    races = races[races["season"] > laps["season"].min()]       # we need an earlier season
    races = races.sort_values(["season", "round"], ascending=False)
    races["label"] = races["season"].astype(str) + " " + races["race_name"]
    twice = races["label"].duplicated(keep=False)       # two races with one name: add the track
    races.loc[twice, "label"] += " (" + races["circuit_id"].map(track_name) + ")"
    try:
        finish = read_pre_race()[["season", "round", "driver_id", "finish_position"]]
    except FileNotFoundError:
        finish = plans[["season", "round", "driver_id"]].assign(finish_position=float("nan"))
    return laps, plans.merge(finish, how="left"), races.set_index("label")


@st.cache_resource(show_spinner="Forgetting everything after this race...")
def learn_before(season: int):
    """What we knew before this season. So the computer cannot cheat."""
    laps = open_old_races()[0]
    past = laps[laps["season"] < season]
    return learn(past), learn_luck(past)


@st.cache_resource(show_spinner=False)
def open_tracks(names: dict):
    return tracks.read_tracks(names)


def show_track(here: str, names: dict) -> None:
    """The map of this track, its family, and the tracks that are most like it."""
    try:
        table, points = open_tracks(names)
    except FileNotFoundError:
        st.info("The track maps are not there yet. Run this first: python -m f1platform tracks")
        return
    if here not in table.index:
        st.info("We have no fast lap of this track. For a new track, run this again: "
                "python -m f1platform tracks")
    else:
        track = table.loc[here]
        left, right = st.columns([3, 2])
        left.altair_chart(tracks.draw_map(points[points["circuit_id"] == here]))
        with right:
            st.html(f'<div class="track"><span class="flag">{flag(names.get(here, ""))}</span>'
                    f"{track_name(here)}</div>")
            st.metric("Family", track["family"])
            if track["turns"] > 0:              # not known for every track
                st.metric("Turns", f"{track['turns']:.0f}")
            st.metric("Top speed", f"{track['top_speed']:.0f} km/h")
            st.metric("Full throttle", f"{track['full_throttle']:.0f}% of the lap")
            st.metric("Hard brakings", f"{track['hard_braking']:.0f} per lap")
            alike = [names.get(one, one) for one in tracks.look_alikes(table, here)]
            st.write("**Most like this track:** " + ", ".join(alike))
        st.caption("One fast lap, seen from above. Blue = fast, red = medium, "
                   "yellow = slow. Hold the mouse on the track to see the speed.")
        if here in tracks.EXTRA_TRACKS:
            st.caption(f"This lap is from {tracks.EXTRA_TRACKS[here]}, and the laps of most other tracks "
                       "are from 2023 to 2025. Other years have other cars and rules, so do not compare "
                       "the speeds and the full throttle too strictly.")
    with section("The three track families"):
        st.altair_chart(tracks.draw_families(table, here), width="stretch")
        st.caption("How to read it: every dot is a track. More to the right = more fast corners. "
                   "Higher = more hard brakings. The ring is your track. The computer also used full "
                   "throttle and slow corners, so colours can overlap here. The family does not tell "
                   "you how fast the tyres wear: we tested that, and found no clear link.")
    if table["turns"].notna().any():
        with section("Do more turns mean more hard braking?"):
            st.altair_chart(tracks.draw_families(table, here, "turns", "Turns per lap"),
                            width="stretch")
            most = table.loc[table["turns"].idxmax()]
            st.caption(f"Not really. {most['track']} has the most turns ({most['turns']:.0f}), but "
                       f"only {most['hard_braking']:.0f} hard brakings. A turn needs hard braking when "
                       "it is slow and comes after a long straight. So the kind of turn matters more "
                       "than the number.")


@st.cache_resource(show_spinner="Comparing teammates...")
def open_ratings():
    return driver_car.read_ratings()


@st.cache_resource(show_spinner=False)
def open_gaps():
    return pd.read_parquet(driver_car.FOLDER / "teammate_gaps.parquet")


def choose_seat(column, title: str, drivers: list[str], teams: list[str], who: str, car: str,
                season: int) -> tuple[str, str]:
    """One driver and one car, both from A to Z. At first the driver sits in their own car."""
    drivers = sorted(drivers, key=driver_car.driver_name)
    teams = sorted(teams, key=lambda team: driver_car.team_name(team).lower())
    with column:
        st.markdown(f"**Choice {title}**")
        driver = st.selectbox("Driver", drivers, index=drivers.index(who),
                              format_func=driver_car.driver_name, key=f"driver_{title}_{season}")
        team = st.selectbox("Car", teams, index=teams.index(car),
                            format_func=badges.with_badge, key=f"car_{title}_{season}")
    return driver, team


def show_driver_or_car() -> None:
    """Swap the seats, and see the drivers without the car and the cars without the driver."""
    try:
        ratings = open_ratings()
    except FileNotFoundError:
        st.info("The driver tables are not there yet. Run this first: python -m f1platform drivers")
        return
    st.write("Teammates drive the same car, so the gap between them shows the **driver**. What is "
             "left of the pace is the **car**. Put any driver in any car!")
    one, two = st.columns(2)
    kind = one.radio("What do you want to see?", driver_car.KINDS, horizontal=True, key="kind")
    data = ratings[kind]
    seasons = sorted(data.cars.table["season"].unique(), reverse=True)
    season = two.selectbox("Season", seasons, key="rating_season")
    drivers = driver_car.seats(data, season)
    cars = data.cars.table[data.cars.table["season"] == season].sort_values(
        "rating", ascending=False)
    teams = cars["constructor_id"].tolist()

    with section("Swap the seats"):
        # At the start: the best driver in their own car, against a driver of the best other car
        top = drivers.iloc[0]
        rival_car = next((team for team in teams if team != top["constructor_id"]), teams[0])
        rivals = drivers.index[drivers["constructor_id"] == rival_car]
        left, right = st.columns(2)
        everyone = drivers["driver_id"].tolist()
        rival = everyone[rivals[0]] if len(rivals) else everyone[0]
        first = choose_seat(left, "A", everyone, teams, top["driver_id"], top["constructor_id"],
                            season)
        second = choose_seat(right, "B", everyone, teams, rival, rival_car, season)
        result = driver_car.swap(data, season, first, second)
        shown = []
        for (driver, team), total, chance in [(first, result["first"], result["chance"]),
                                              (second, result["second"], 1 - result["chance"])]:
            car = f"in the {driver_car.team_name(team)}"
            shown.append(look.card(driver_car.driver_name(driver), car, {
                "The driver": f"{data.drivers.column(driver, season).mean():+.2f}%",
                "The car": f"{cars.set_index('constructor_id')['rating'][team]:+.2f}%",
                "Together": f"{total:+.2f}%",
                "Chance to be the faster one": f"{chance:.0%}",
            }, "red" if chance > 0.5 else "silver", chance,
                badges.driver_image(driver, team) + badges.team_image(team)))
        st.html(look.cards(*shown))
        faster, seconds = abs(result["gap"]), abs(result["gap"]) * 0.9
        if first == second:
            st.info("The same driver in the same car. Choose another driver or another car!")
        else:
            winner = first if result["gap"] > 0 else second
            st.write(f"**{driver_car.driver_name(winner[0])}** in the "
                     f"{driver_car.team_name(winner[1])} is faster by about **{faster:.2f}%**. "
                     f"That is {seconds:.2f} seconds on a lap of 90 seconds.")
            low, high = sorted([result["low"], result["high"]]
                               if winner == first else [-result["high"], -result["low"]])
            words = f"The range of this gap goes from {low:+.2f}% to {high:+.2f}%."
            st.write(f":material/help: {words} It contains 0, so the model is **not sure**." if low <= 0
                     else f":material/check_circle: {words} It stays above 0, so the model is **quite sure**.")
        st.caption("How to read it: 0% is an average driver or an average car of this season, and higher "
                   "is faster. The model draws 4,000 possible worlds that fit the duels, and the chance "
                   "is the share of them in which this driver is faster over a whole season. It is "
                   "only as good as the model, and one single race has much more luck. We also do not "
                   "know how a driver gets used to a new car.")
        missing = driver_car.not_rated(open_gaps(), drivers, season)
        if missing:
            st.caption(f"**Not in the lists: {', '.join(missing)}.** They only drove against each other. "
                       "We compare drivers through their teammates, like links of a chain, and no link "
                       "goes from them to the other drivers. So we cannot tell the driver from the car.")

    with section(f"The drivers of {season}, without the car"):
        drivers["name"] = drivers["driver_id"].map(driver_car.driver_name)
        drivers["badge"] = [badges.driver_badge(row.driver_id, row.constructor_id)
                            for row in drivers.itertuples()]
        chosen = [driver_car.driver_name(first[0]), driver_car.driver_name(second[0])]
        st.altair_chart(driver_car.draw_ratings(
            drivers, chosen, "Faster than an average driver in the same car, in %"), width="stretch")
        st.caption("How to read it: the dot is our estimate and the line is the range. If two lines "
                   "overlap a lot, we cannot say who is better. Red = the drivers that you chose. "
                   + ("We tested this by hiding duels: in qualifying the chain picked the faster "
                      "teammate 14 of 21 times, so be careful with it." if kind == "Qualifying" else
                      "We tested this by hiding duels: in the race the chain picked the faster "
                      "teammate 17 of 19 times."))

    with section(f"The cars of {season}, without the driver"):
        cars = cars.assign(name=cars["constructor_id"].map(driver_car.team_name),
                           badge=cars["constructor_id"].map(badges.team_badge))
        st.altair_chart(driver_car.draw_ratings(
            cars, [driver_car.team_name(first[1]), driver_car.team_name(second[1])],
            "Faster than an average car, in %"), width="stretch")

    with section("So: driver or car?"):
        times = driver_car.car_against_driver(data, season)
        st.write(f"In {season}, the cars were **{times:.1f} times** as far apart as the drivers.")
        st.altair_chart(driver_car.draw_spread(data), width="stretch")
        st.caption("How to read it: a longer bar = bigger differences. All these drivers are among the "
                   "best in the world, so of course they are close together.")


@st.cache_resource(show_spinner="Adding up the points...")
def open_title_tables():
    return title_page.read_tables()


@st.cache_resource(show_spinner=False)
def open_title_season(season: int, who: str):
    points = open_title_tables()[0]
    return title_page.open_season(points[points["season"] == season], who)


def choose_change(points: pd.DataFrame, season: int) -> pd.DataFrame | None:
    """The what-if boxes. Gives back the changed points, or None if nothing changes."""
    def nice(driver):
        return driver_car.driver_name(driver)
    start = {"title_change": title_page.CHANGES[0], "title_event": "Grand Prix"}
    for key, value in start.items():
        st.session_state.setdefault(key, value)
    sprints = title_page.race_labels(points, sprint=True)
    boxes = st.columns(4)
    how = boxes[0].selectbox("What do you want to change?", title_page.CHANGES, key="title_change")
    if how == "No sprints":
        return title_page.change(points, how)
    event = "Grand Prix"
    races = title_page.race_labels(points)
    last = max(races)
    race_box = boxes[1].container()              # the race goes above "Which one?"
    if how != "Cancel the weekend" and sprints:
        event = boxes[1].radio("Which one?", list(title_page.EVENTS), key="title_event",
                               horizontal=True)
        races = sprints if event == "Sprint" else races
    round_ = race_box.selectbox("Race", list(races), format_func=lambda one: with_flag(races[one]),
                                index=list(races).index(last) if last in races else 0,
                                key=f"title_race_{season}_{event}")
    if how == "Cancel the weekend":
        return title_page.change(points, how, round_)
    event = title_page.EVENTS[event]
    order = title_page.in_order(points, round_, event)
    drivers = sorted(order, key=nice)
    names = f"{season}_{round_}_{event}"
    one = boxes[2].selectbox("Driver", drivers, index=drivers.index(order[0]), format_func=nice,
                             key=f"title_one_{names}")
    two = None
    if how == "Swap two drivers":
        two = boxes[3].selectbox("Trades places with", drivers, index=drivers.index(order[1]),
                                 format_func=nice, key=f"title_two_{names}")
        if one == two:
            st.info("That is the same driver twice. Choose another one!")
            return None
    return title_page.change(points, how, round_, event, one, two)


def forget_change() -> None:
    """Back to the start: forget every what-if box."""
    for key in list(st.session_state):
        if key.startswith(("title_change", "title_event", "title_race", "title_one", "title_two")):
            del st.session_state[key]


def show_title_fight() -> None:
    """The championship after every race, the what-if boxes, and the surprises."""
    try:
        every_point, drives = open_title_tables()
    except FileNotFoundError:
        st.info("The title tables are not there yet. Run this first: python -m f1platform title")
        return
    st.write("A championship is like a bank account: every sprint and every Grand Prix is a "
             "deposit.")
    left, right = st.columns(2)
    who = left.radio("Whose title?", ["Drivers", "Teams"], horizontal=True, key="title_who").lower()
    seasons = sorted(every_point["season"].unique().tolist(), reverse=True)
    season = right.selectbox("Season", seasons, key="title_season")
    points = every_point[every_point["season"] == season]
    table, story = open_title_season(season, who)

    order = title_page.final_order(table)
    boxes = st.columns(4)
    boxes[0].metric("Champion", order[0])
    boxes[1].metric(f"Ahead of {order[1]}", f"{story['gap_at_the_end']:g} points")
    boxes[2].metric("Lead changes", story["lead_changes"])
    boxes[3].metric("Decided after round", f"{story['decided_after']} of {story['rounds']}")
    chosen = st.multiselect("Lines in the picture", sorted(order, key=str.lower),
                            default=order[:3], max_selections=len(title_page.COLOURS),
                            key=f"title_lines_{who}_{season}")
    if chosen:
        st.altair_chart(title_page.draw_fight(table, chosen), width="stretch")
    st.caption("How to read it: the top (0) is the leader, and a lower line = more points behind. "
               "When two lines cross at the top, the lead changes hands. Decided = nobody can "
               "catch the leader any more, even with all the points that are left.")

    with section("What if a result were different?"):
        changed = choose_change(points, season)
        st.button(":material/restart_alt: Back to the start", on_click=forget_change, key="title_reset")
        if changed is not None:
            result = title_page.compare_table(points, changed, who, badges.teams_of(points))
            champion, gap = result["Name"][0], result["Points"][0] - result["Points"][1]
            words = (f"by {gap:g} points" if gap != 1 else "by 1 point") if gap else "on wins"
            if champion == order[0]:
                st.write(f":material/check_circle: **{champion}** is still the champion, {words}.")
            else:
                st.write(f":material/autorenew: The points now say **{champion}** is the champion, {words}!")
            show_names(result)
        st.caption("This is only counting, not a prediction. In real life the other drivers would have "
                   "raced differently too. If a driver is taken out, everybody behind moves up one "
                   "place. The point for the fastest lap (until 2024) stays with the driver who won it.")

    with section(f"The biggest surprises of {season}"):
        if season not in set(drives["season"]):
            st.info("Our model needs earlier seasons to learn from, so the surprises start in "
                    f"{drives['season'].min()}.")
        else:
            for column, title, worst in zip(st.columns(2), ["Better than expected",
                                                            "Worse than expected"], [False, True],
                                            strict=True):
                column.markdown(f"**{title}**")
                show_names(title_page.surprise_table(drives, season, worst,
                                                     teams=badges.teams_of(points)), column)
            st.caption("Expected = the place that our model guessed before the start. Surprise = "
                       "expected minus finished, so +7 = 7 places better. Only cars that reached the "
                       "finish count.")
    with section("Does momentum exist?"):
        st.write("We tested it: do the last 3 races help to guess the next one, if we already know the "
                 "season so far? A tiny bit, only **0.009 places**. And if we also know the form of "
                 "the team, the form of the driver adds nothing. So \"on a roll\" is mostly the car.")


@st.cache_resource(show_spinner="Opening the simulator...")
def open_simulator():
    return simulator_page.read_tables()


@st.cache_resource(show_spinner="Playing 5,000 seasons...", max_entries=20)
def play_season(season: int, after: int, team: str | None, change: float):
    """The same boxes always give the same answer."""
    upgrade = {team: change} if change else None
    return simulator_page.play(open_simulator(), season, after, upgrade)


def throw_one_season() -> None:
    st.session_state["sim_throw"] = st.session_state.get("sim_throw", 0) + 1


def show_simulator() -> None:
    """Stand after a round, and play the rest of the season."""
    try:
        tables = open_simulator()
    except FileNotFoundError:
        st.info("The simulator tables are not there yet. Run these first: "
                "python -m f1platform title and then python -m f1platform simulator")
        return
    st.write("Stand after a race, and play the rest of the season **5,000 times** with dice. "
             "The simulator knows only the results so far and the calendar of what is left.")
    left, middle, right = st.columns([1, 1, 2])
    who = left.radio("Whose title?", ["Drivers", "Teams"], horizontal=True, key="sim_who").lower()
    seasons = sorted(tables["sim_rules"]["season"].tolist(), reverse=True)
    season = middle.selectbox("Season", seasons, key="sim_season")
    points = tables["championship"]
    points = points[points["season"] == season]
    last = int(points["round"].max())
    races = title_page.race_labels(points)
    after = right.select_slider("We stand after round", range(3, last), value=(last + 1) // 2,
                                format_func=races.get, key=f"sim_after_{season}")

    st.markdown("**What if a team brings an upgrade now?**")
    left, right = st.columns([1, 2])
    now = tables["sim_results"].query("season == @season and round == @after")
    teams = sorted(now["constructor_id"].unique(), key=driver_car.team_name)
    team = left.selectbox("Team", teams, format_func=badges.with_badge,
                          key=f"sim_team_{season}")
    words = right.select_slider("Their car is from now on", list(simulator_page.UPGRADES),
                                value="No change", key=f"sim_upgrade_{season}")
    change = simulator_page.UPGRADES[words]
    games = play_season(season, after, team if change else None, change)[who]
    before = play_season(season, after, None, 0.0)[who] if change else None

    known, best = simulator_page.what_is_known(points, after), games.table().iloc[0]
    boxes = st.columns(4)
    boxes[0].metric("Favourite", title_page.nice(best.iloc[0], who))
    boxes[1].metric("Estimated chance", simulator_page.percent(best["title"]))
    boxes[2].metric("Grands Prix left", known["races"])
    boxes[3].metric("Sprints left", known["sprints"])
    real = None
    if st.toggle("Show what really happened", key="sim_real"):
        real = points.groupby(title_page.WHO[who])["points"].sum()
    driver_teams = badges.teams_of(points[points["round"] <= after])
    show_names(simulator_page.chance_table(games, before, real, teams=driver_teams))
    st.caption("How to read it: 30% = champion in 1,500 of the 5,000 games. We tested this on old "
               "seasons: when it said about 30%, it happened in about 30% of the cases. But there "
               "were only 14 champions, so it is an estimate and not a proof. The range of the "
               "points is a little too narrow: the real end was inside in 93% of the cases.")

    with section(":material/casino: Throw one season"):
        st.button("Throw the dice", on_click=throw_one_season, key="sim_button")
        throw = st.session_state.get("sim_throw", 0)
        if throw:
            upgrade = {team: change} if change else None
            thrown = simulator_page.play(tables, season, after, upgrade, 1, seed=throw)[who]
            game = simulator_page.one_game(thrown, teams=driver_teams)
            st.write(f"Season number {throw}: **{game['Name'][0]}** is the champion!")
            show_names(game)
            st.caption("This is one possible end. Throw again, and it can be somebody else.")

    with section(f"The whole story of {season}"):
        story, top = simulator_page.story_lines(tables, season, who)
        chosen = st.multiselect("Lines in the picture", sorted(story["name"].unique(), key=str.lower),
                                default=top, max_selections=len(title_page.COLOURS),
                                key=f"sim_lines_{who}_{season}")
        if chosen:
            st.altair_chart(simulator_page.draw_story(story, chosen, after), width="stretch")
        st.caption("How to read it: after every round we played the rest again, without your what-if "
                   "upgrade. The dashed line is the round where you stand. A comeback is hard to see "
                   "before it starts: after round 15 of 2025 Verstappen had less than 1%, and he "
                   "missed the title by 2 points.")


def show_forecast() -> None:
    """2027 before the first race. Everything is ready-made, the page only shows it."""
    try:
        tables = forecast_page.read_tables()
    except FileNotFoundError:
        st.info("The forecast tables are not there yet. Run this first: "
                "python -m f1platform forecast")
        return
    st.warning("**Only for fun!** We tested this forecast on 14 old seasons. It was better than "
               "giving everybody the same chance, but not better than the simple rule \"last "
               "year's champion wins again\".")
    st.write("Who wins in 2027? Made on **1 January 2027**, before any test or race. The computer "
             "played the whole season 10,000 times.")
    who = st.radio("Whose title?", ["Drivers", "Teams"], horizontal=True, key="next_who").lower()
    table = forecast_page.choose(tables, who)
    best, rule = table.iloc[0], table.loc[table["again"].idxmax()]
    boxes = st.columns(3)
    boxes[0].metric("Favourite", best["name"])
    boxes[1].metric("Estimated chance", forecast_page.percent(best["title"]))
    boxes[2].metric(f"Simple rule: {rule['name']} again", forecast_page.percent(rule["again"]))
    st.altair_chart(forecast_page.draw_future(table), width="stretch")
    st.caption("How to read it: the red dot is the average of all games, and the line holds 95% of "
               "them. The number is the chance to be champion. Real seasons surprise us more: in "
               "the test the real points were on the line in only 85% of the cases.")
    what_if = st.toggle("What if only the second half of 2026 counts?", key="next_half")
    show_names(forecast_page.chance_table(table, what_if))
    if what_if:
        st.caption("Verstappen was much stronger after round 11 of 2026. This is a what-if: we did "
                   "not test if the second half says more about the next season.")

    with section(":material/handshake: Your bet"):
        drivers, teams = forecast_page.pick_boxes(tables)
        top_driver, top_team = (forecast_page.choose(tables, one)["id"][0] for one in
                                ("drivers", "teams"))
        left, right = st.columns(2)
        driver = left.selectbox("Drivers' champion", list(drivers), format_func=drivers.get,
                                index=list(drivers).index(top_driver), key="next_driver")
        team = right.selectbox("Teams' champion", list(teams), format_func=badges.with_badge,
                               index=list(teams).index(top_team), key="next_team")
        pick = forecast_page.your_pick(tables, driver, team)
        boxes = st.columns(3)
        boxes[0].metric(drivers[driver], forecast_page.percent(pick["driver"]))
        boxes[1].metric(teams[team], forecast_page.percent(pick["team"]))
        boxes[2].metric("Both in the same season", forecast_page.percent(pick["both"]))
        st.caption("Car and driver go together: if a driver wins the title, their team often wins "
                   "too. So two picks from different teams come true together less often.")

    with section("Would this have worked before?"):
        old, right_ones, many = forecast_page.old_seasons(tables, who)
        st.write(f"We stood before every old season and used only what we knew then. Our favourite won "
                 f"**{right_ones} of {many}** times.")
        show_names(old)
        st.caption("The biggest surprises came with big new rules, in 2014 and 2026. The engine rules "
                   "change a little in 2027 too, and the computer does not know that.")


def show_diary() -> None:
    """What we wrote before the races, and how it went. Nothing here can change the diary."""
    pages = diary_page.read_pages()
    if not pages:
        st.info("The diary is still empty. Write page 1 with: python -m f1platform diary")
        return
    results = diary_page.read_results()
    teams = diary_page.teams_now(results)
    st.write("**Write first, race later.** Every page is written before the next race, and nobody "
             "can change it after that.")
    st.html(diary_page.seal(pages))

    with section(":material/handshake: The bets"):
        st.html(diary_page.bet_cards(pages[0], results, teams))

    with section("What the computer wrote"):
        numbers = [page["page"] for page in reversed(pages)]
        number = numbers[0]
        if len(numbers) > 1:
            number = st.selectbox("Page", numbers, key="diary_page",
                                  format_func=lambda one: diary_page.page_name(pages[one - 1]))
        page = pages[number - 1]
        for column, (title, bars) in zip(st.columns(2, gap="large"),
                                         diary_page.chances(page, teams).items(), strict=True):
            column.write(f"**{title}**")
            column.html(bars)
        st.caption("How to read it: a longer bar = a bigger chance. Page 1 is the forecast of 2027, "
                   "which is only for fun.")

    with section(":material/sports_score: The score"):
        scores = diary_page.score_table(pages, results)
        if scores.empty:
            st.info("No score yet. After round 3 we write the podium chances for every next race, and "
                    "after that race you see here how good they were.")
            return
        won = int((scores["Our miss"] < scores["Simple rule"]).sum())
        st.metric("Better than the simple rule", f"{won} of {len(scores)} races")
        show_names(scores)
        st.caption("How to read it: a miss of 0 is perfect, and lower is better. The simple rule says: "
                   "your podium chance is your share of podiums so far this season.")


@st.cache_resource(show_spinner="Opening the history book...")
def open_seasons():
    return seasons_page.read_tables()


@st.cache_data(show_spinner=False, max_entries=300)
def write_once(what: str, *about) -> str:
    """Make one table of seasons_page, and keep it. So the next click is fast."""
    return getattr(seasons_page, what)(open_seasons(), *about)


def choose_season(tables: dict, name: str, place=st) -> int:
    seasons = sorted(tables["season_results"]["season"].unique().tolist(), reverse=True)
    return place.selectbox("Season", seasons, key=f"{name}_season")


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
                           args=(key,))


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
                              with_flag(f"{one}. {races[one]}") if one else "All races")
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
                        horizontal=True, key=f"results_event_{season}_{round_}")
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
                      key="standings_who").lower()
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


def show_track_history(tables: dict, names: dict) -> None:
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
        points = open_tracks(names)[1]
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


def choose_plan(race_laps: int, name: str) -> tuple[list[str], list[int]]:
    """The boxes to make your own strategy. name keeps the boxes of two tabs apart."""
    stops = st.radio("Pit stops", [1, 2, 3], horizontal=True, key=f"{name}_stops")
    tyres, stop_laps = [], []
    for number, column in enumerate(st.columns(stops + 1)):
        with column:
            tyres.append(st.selectbox(f"Tyre {number + 1}", DRY, index=min(number + 1, 2),
                                      key=f"{name}_tyre_{number}"))
            if number < stops:
                start = max(race_laps * (number + 1) // (stops + 1) - 6, number + 1)
                stop_laps.append(st.number_input(
                    f"Stop {number + 1} on lap", 1, race_laps - 1, start,
                    key=f"{name}_stop_{race_laps}_{stops}_{number}"))
    return tyres, stop_laps


def random_race(labels: list[str]) -> None:
    st.session_state["old_race"] = random.choice(labels)


def show_result(replay, plans, label: str, game: dict) -> None:
    """The big moment: you, the computer and the real drivers in one list."""
    drivers = all_drivers(replay, plans)
    mine = seconds_lost(replay, game["tyres"], game["stop_laps"])
    machine_tyres, machine_stops = computer_drives(replay)
    machine = seconds_lost(replay, machine_tyres, machine_stops)
    beaten = int((drivers["seconds"] > mine).sum())
    against = f"{abs(machine - mine):.1f} seconds " + ("faster" if mine < machine else "slower")
    scores = st.session_state.setdefault("scores", {})
    scores.setdefault(label, {"You beat": f"{beaten} of {len(drivers)} drivers",
                              "Against the computer": against})

    place = 1 + len(drivers) - beaten
    words = f"Your strategy is number {place} of {len(drivers) + 1}"
    if beaten >= len(drivers) * 0.75:
        st.success(f"## :material/trophy: {words}!\nYou beat {beaten} of the {len(drivers)} real strategies.")
    elif beaten >= len(drivers) * 0.4:
        st.info(f"## :material/thumb_up: {words}\nYou beat {beaten} of the {len(drivers)} real strategies.")
    else:
        st.warning(f"## :material/build: {words}\nYou beat {beaten} of the {len(drivers)} real strategies.")
    st.write(f"You were **{against}** than the computer.")

    podium = drivers[drivers["finish_position"] <= 3].sort_values("finish_position")
    rows = [("You", game["tyres"], game["stop_laps"], mine),
            ("Computer", machine_tyres, machine_stops, machine)]
    rows += [(f"P{driver.finish_position:.0f} {nice_name(driver.driver_id)}", driver.tyres,
              driver.stop_laps, driver.seconds) for driver in podium.itertuples()]
    top = drivers.iloc[0]
    rows.append((f"Best strategy: {nice_name(top['driver_id'])}", top["tyres"], top["stop_laps"],
                 top["seconds"]))
    fastest = min(row[3] for row in rows)
    shown = pd.DataFrame([{"name": f"{name}  +{lost - fastest:.1f} s",
                           "tyres": " - ".join(tyres), "stop_laps": stops}
                          for name, tyres, stops, lost in rows])
    st.altair_chart(draw_stints(stints(shown, replay.real.race_laps), replay.real.race_laps),
                    width="stretch")
    out = sorted(replay.safety_laps)
    st.write(":material/car_crash: Slow laps behind a safety car: "
             + (", ".join(map(str, out)) if out else "none"))
    st.caption("How to read it: +5.0 s = this strategy loses 5 seconds against the best one here, "
               "if everybody drives the same car. P1, P2 and P3 are the real podium. A fast car can "
               "win with a slow strategy, so the winner is not always on top.")


def show_footer() -> None:
    """Formula 1 asks for these words in the footer of an unofficial website. Do not change them:
    https://www.formula1.com/en/toolbar/guidelines.html"""
    st.caption("This website is unofficial and is not associated in any way with the Formula 1 "
               "companies. F1, FORMULA ONE, FORMULA 1, FIA FORMULA ONE WORLD CHAMPIONSHIP, GRAND "
               "PRIX and related marks are trade marks of Formula One Licensing B.V.")


st.html(look.STYLE)
st.html(flags_style())
st.html(look.behind_the_title(look.chequered_flag()))
with st.container(key="top"):
    st.title("The :red[pit wall]")
    st.html('<div class="fan">Race strategy, predictions and results since 1950, '
            'built from real race data</div>')
try:
    names, known, luck, duels = learn_once()
except FileNotFoundError:
    st.error("The lap table is missing. Run this first: python -m f1platform features")
    show_footer()
    st.stop()

race_group, teams_group, season_group, history_group = st.tabs(
    [":material/sports_score: One race", ":material/headset_mic: Against the teams",
     ":material/trophy: The season", ":material/history: Results & history"])

# ---------- The season ----------

driver_tab, title_tab, season_tab, next_tab, diary_tab = season_group.tabs(
    [":material/sports_motorsports: Driver or car?", ":material/leaderboard: Title fight",
     ":material/memory: Simulator", ":material/query_stats: 2027 forecast",
     ":material/menu_book: Prediction diary"])

with driver_tab:
    show_driver_or_car()

with title_tab:
    show_title_fight()

with season_tab:
    show_simulator()

with next_tab:
    show_forecast()

with diary_tab:
    show_diary()

# ---------- Results and history ----------

with history_group:
    try:
        seasons_tables = open_seasons()
    except FileNotFoundError:
        seasons_tables = None
        st.info("The results are not there yet. Run this first: python -m f1platform seasons")
    if seasons_tables:
        tabs = st.tabs([":material/calendar_month: Schedule", ":material/flag: Results",
                        ":material/format_list_numbered: Standings", ":material/person: Drivers",
                        ":material/groups: Teams", ":material/route: Track history",
                        ":material/emoji_events: Champions"])
        with tabs[0]:
            show_schedule(seasons_tables)
        with tabs[1]:
            show_results(seasons_tables)
        with tabs[2]:
            show_standings(seasons_tables)
        with tabs[3]:
            show_people(seasons_tables, "drivers")
        with tabs[4]:
            show_people(seasons_tables, "teams")
        with tabs[5]:
            show_track_history(seasons_tables, names)
        with tabs[6]:
            show_champions(seasons_tables)
        st.caption("Results from [Jolpica-F1](https://github.com/jolpica/jolpica-f1), under "
                   "[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), not for sale. "
                   "Wins and podiums are counted by us, points too since 2010.")

# ---------- Against the teams ----------

with teams_group:
    try:
        old_laps, old_plans, races = open_old_races()
        labels = races.index.tolist()
        playable = races.index[races["reason"] == ""].tolist()
    except FileNotFoundError:
        playable = []
    if not playable:
        st.info("There are no old races to replay yet.")
    else:
        st.write("Go back in time! Choose an old race and make your strategy, **before** you know "
                 "what happened. Then see if you beat the real teams.")
        one, two = st.columns([3, 1], vertical_alignment="bottom")
        st.session_state.setdefault("old_race", playable[0])
        label = one.selectbox("Old race", labels, key="old_race", format_func=lambda name:
                              with_flag(name) + (NOT_PLAYABLE if races["reason"][name] else ""))
        two.button(":material/shuffle: Surprise me", on_click=random_race, args=[playable],
                   width="stretch")
        race = races.loc[label]
        if race["reason"]:
            st.info(f"**You cannot play this race.** {race['reason']}", icon=":material/info:")
        else:
            replay = make_replay(old_laps, race, *learn_before(int(race["season"])))
            game = st.session_state.get("game", {})
            if game.get("race") != label:
                game = st.session_state["game"] = {"race": label, "stage": "plan"}

            if game["stage"] == "plan":
                st.html(look.cards(look.card("Before the race", "This is all that you know", {
                    "Laps": f"{replay.before.race_laps}",
                    "A pit stop costs about": f"{replay.before.stop_cost:.1f} s",
                    "10 laps old tyres are slower by": f"{replay.before.wear * 10:.2f} s per lap",
                    "Tyres that teams used here": ", ".join(replay.before.options),
                }, "red")))
                tyres, stop_laps = choose_plan(replay.before.race_laps, "old")
                problem = check_plan(replay.before, tyres, stop_laps)
                if problem:
                    st.warning(problem)
                if st.button(":material/play_arrow: Start the race", type="primary", disabled=bool(problem)):
                    question = next_question(replay, tyres, stop_laps)
                    game.update(tyres=tyres, stop_laps=stop_laps, question=question,
                                stage="question" if question else "done")
                    st.rerun()
            elif game["stage"] == "question":
                lap, changed = game["question"]
                planned = next(stop for stop in game["stop_laps"] if stop > lap)
                st.error(f"## :material/car_crash: Lap {lap}: a safety car!\nYour next stop is planned on lap "
                         f"{planned}. A stop now is about {replay.luck.saved:.1f} seconds cheaper.")
                now, wait = st.columns(2)
                if now.button(":material/radio: Box now!", type="primary", width="stretch"):
                    game.update(stop_laps=changed, stage="done")
                    st.rerun()
                if wait.button("Stay out", width="stretch"):
                    game.update(stage="done")
                    st.rerun()
            else:
                here = old_plans[(old_plans["season"] == race["season"])
                                 & (old_plans["round"] == race["round"])]
                show_result(replay, here, label, game)
                if st.button("Play this race again"):
                    game["stage"] = "plan"
                    st.rerun()
            if st.session_state.get("scores"):
                with section("Your season"):
                    st.dataframe(pd.DataFrame(st.session_state["scores"]).T, width="stretch")
                    st.caption("Only your first try of every race counts. After that you know the answer! "
                               "Refresh the page to start a new season.")

# ---------- One race: choose a race, and play with "what if" ----------

with race_group:
    boxes = st.columns([1.3, 1, 1, 1, 1])
    ids = list(names)
    here = boxes[0].selectbox("Grand Prix", ids, key="circuit",
                              format_func=lambda one: with_flag(names[one]),
                              index=ids.index("monza") if "monza" in ids else 0)
    new_track = known.laps[known.laps["circuit_id"] == here].empty
    real = known.circuit(here, NEW_RACES[here][1] if new_track else None)
    usual = {f"cost_{here}": round(real.stop_cost, 1), f"wear_{here}": 100,
             f"laps_{here}": real.race_laps, f"start_{here}": "Any tyre"}
    for key, value in usual.items():
        st.session_state.setdefault(key, value)     # only the first time
    stop_cost = boxes[1].slider("A stop costs (seconds)", 10.0, 40.0, step=0.1, key=f"cost_{here}")
    wear = boxes[2].slider("Tyre wear (100% = usual)", 50, 200, step=10, format="%d%%",
                           key=f"wear_{here}")
    race_laps = boxes[3].slider("Laps in the race", 20, 90, key=f"laps_{here}")
    start_tyre = boxes[4].selectbox("Start on", ["Any tyre", *DRY], key=f"start_{here}")
    changed = (stop_cost, wear, race_laps, start_tyre) != tuple(usual.values())
    st.button(":material/restart_alt: Back to the real values", on_click=st.session_state.update, args=[usual],
              disabled=not changed, key="reset")
    note = st.empty()       # always there, or the page jumps to the first tab when the note comes
    if new_track:
        note.info(f"{track_name(here)} is a new track for the computer: it learned from 2021 to 2025. So "
                  "the tyre wear and the cost of a stop are the average of all other tracks.",
                  icon=":material/info:")

circuit = engineer.other_length(
    replace(real, stop_cost=stop_cost, wear=real.wear * wear / 100), race_laps)
team_circuit = circuit              # only the tyres that teams really use here
if start_tyre not in ("Any tyre", *circuit.options):        # but you may try another one
    circuit = replace(circuit, options=[*circuit.options, start_tyre])
table = all_strategies(circuit)
if start_tyre != "Any tyre" and not table.empty:
    table = engineer.start_on(table, circuit.race_laps, start_tyre)
if table.empty:
    race_group.warning("No sensible strategy for this race. Change one of the boxes.")
    show_footer()
    st.stop()
best = table.iloc[0]
best_tyres = best["tyres"].split(" - ")

(plan_tab, engineer_tab, track_tab, duel_tab, radio_tab, luck_tab, game_tab) = race_group.tabs(
    [":material/view_timeline: Best plan", ":material/tire_repair: Engineer", ":material/route: Track",
     ":material/swap_vert: Undercut", ":material/car_crash: Safety car",
     ":material/bar_chart: Strategy risk", ":material/computer: Beat the computer"])

# ---------- 1. The best plan ----------

with plan_tab:
    windows = engineer.pit_windows(circuit, best_tyres, best["stop_laps"])
    left, middle, window, right = st.columns(4)
    left.metric("Pit stops", int(best["stops"]))
    middle.metric("Stop on lap", " and ".join(map(str, best["stop_laps"])))
    window.metric("Pit window", " and ".join(f"{first}-{last}" for first, last in windows))
    right.metric("Race", f"{circuit.race_laps} laps")
    top = table.head(5).copy()
    top["name"] = [f"{place}. +{slower:.1f} s" for place, slower in
                   enumerate(top["slower_by"], start=1)]
    st.altair_chart(draw_stints(stints(top, circuit.race_laps), circuit.race_laps), width="stretch")
    st.caption("How to read it: every row is one strategy, the fastest on top. S, M and H are the "
               "tyres, and the number is how many laps they drive. +7.1 s = 7.1 seconds slower "
               "than the best plan, in a race without safety cars. The pit window shows on which "
               "laps the stop costs less than 2 seconds extra.")

# ---------- The track ----------

with track_tab:
    show_track(here, names)

# ---------- The engineer's corner ----------

with engineer_tab:
    with section("How fast is every tyre?"):
        st.altair_chart(engineer.draw_tyres(engineer.tyre_curves(circuit)), width="stretch")
        facts = []
        for soft, hard in [("SOFT", "MEDIUM"), ("MEDIUM", "HARD")]:
            until = engineer.faster_until(circuit, soft, hard)
            facts.append(f"{soft} is faster than {hard} for the first **{until} laps**."
                         if until is not None else f"{soft} is never faster than {hard}.")
        st.write(" ".join(facts))
        st.caption("How to read it: lower = faster. 0 is a new MEDIUM. Every line goes up, because "
                   "tyres get slower with every lap. A line stops where teams almost never drive "
                   "longer. This is the wear that you see in the lap times.")
    with section("Which tracks eat the most tyres?"):
        st.altair_chart(engineer.draw_tracks(engineer.hungry_tracks(known, names), here),
                        width="stretch")
        st.caption("Red is the track that you chose. The sliders do not change this chart. It "
                   "measures the track and the tyres that Pirelli brought there together. The tracks at "
                   "the bottom had no dry race from 2021 to 2025 that we could measure, so they "
                   "have no place in the ranking. The other tabs use the average of all tracks for them.")

# ---------- 2. Undercut or overcut ----------

with duel_tab:
    st.write("You are stuck behind a rival. Both cars are equally fast and still have to stop. "
             "Do you stop **first** (undercut) or **later** (overcut)?")
    one, two = st.columns(2)
    gap = one.slider("Gap to the car in front (seconds)", 0.0, 6.0, 1.5, 0.1, key="gap")
    between = two.slider("Laps between the two stops", 1, 6, 2, key="between")
    age = one.slider("Age of the old tyres (laps)", 5, 35, 20, key="age")
    old_tyre = two.selectbox("Tyres now", DRY, index=1, key="old_tyre")
    new_tyre = two.selectbox("New tyres", DRY, index=2, key="new_tyre")
    moves = compare_moves(circuit, duels, gap, old_tyre, age, new_tyre, between)
    best_move = moves["chance"].idxmax()
    shown = []
    for move, what in [("undercut", f"You stop first, the rival {between} laps later"),
                       ("overcut", f"The rival stops first, you {between} laps later")]:
        row = moves.loc[move]
        after = "in front" if row["gap_after"] < 0 else "behind"
        shown.append(look.card(move, what, {
            "Chance to be in front": f"{row['chance']:.0%}",
            "Seconds won on the rival": f"{row['seconds_won']:+.1f} s",
            "Most likely, after both stops": f"{abs(row['gap_after']):.1f} s {after}",
        }, "red" if move == best_move else "silver", row["chance"]))
    st.html(look.cards(*shown))
    watch = st.radio("Watch", ["undercut", "overcut"], horizontal=True, key="watch")
    st.iframe(look.duel_picture(watch, moves.loc[watch, "gap_after"], between), height="content")
    st.caption("The drawing shows the idea and the most likely end. The distances are not to scale.")
    st.altair_chart(look.draw_chances(
        chance_curve(circuit, duels, old_tyre, age, new_tyre, between), gap), width="stretch")
    st.caption("How to read it: higher = a better chance to be in front after both stops. Learned "
               "from more than 9,000 real pairs of cars. Traffic is only in here as luck: we do "
               "not know where you come out of the pits.")

# ---------- 3. Beat the computer ----------

with game_tab:
    st.write("Make your own plan. Can you get as close as possible to the computer?")
    tyres, stop_laps = choose_plan(circuit.race_laps, "mine")
    problem = check_plan(circuit, tyres, stop_laps)
    if problem:
        st.warning(problem)
    else:
        slower = against_the_computer(circuit, tyres, stop_laps)
        mine = pd.DataFrame({"name": ["You"], "tyres": [" - ".join(tyres)],
                             "stop_laps": [stop_laps]})
        if st.toggle("Show the plan of the computer", key="show_computer"):
            mine = pd.concat([mine, table.head(1).assign(name="Computer")])
        st.altair_chart(draw_stints(stints(mine, circuit.race_laps), circuit.race_laps),
                        width="stretch")
        if slower < 0.05:
            st.success("Perfect! You are as fast as the computer. :material/trophy:")
        elif slower < 2:
            st.success(f"Very good! Only {slower:.1f} seconds slower than the computer.")
        else:
            st.info(f"You are {slower:.1f} seconds slower than the computer. Try again!")

# ---------- 4. Safety car ----------

with radio_tab:
    st.write(f"Your plan is **{best['tyres']}**, and you are still on your first tyres "
             f"({best_tyres[0]}). The plan says: stop on lap {best['stop_laps'][0]}.")
    lap = st.slider("Lap now", 1, circuit.race_laps - 1, max(best["stop_laps"][0] - 4, 1),
                    key=f"lap_{here}_{circuit.race_laps}")
    safety_car = st.toggle("A safety car is out", key="safety_car")
    call, win = radio_call(circuit, luck, best_tyres, lap, safety_car)
    if call == "box":
        st.success(f"## :material/radio: Box, box!\nStopping now wins {win:.1f} seconds against waiting.")
    elif call == "stay out":
        st.info(f"## :material/radio: Stay out!\nStopping now loses {-win:.1f} seconds against waiting.")
    elif call == "last chance":
        st.success("## :material/radio: Box, box!\nThis is the last lap that these tyres can do.")
    elif call == "too early":
        st.info("## :material/radio: Stay out!\nToo early: the next tyres cannot reach the finish.")
    else:
        st.warning("Too late: teams almost never drive these tyres for so long.")
    says = engineer.radio_messages(circuit, luck, best_tyres, best["stop_laps"], lap, safety_car)
    st.html(look.radio(says))
    st.caption("These messages are simulated: simple rules that use the numbers of our simulator.")

# ---------- 5. Luck ----------

with luck_tab:
    played = play(known, luck, here, races=2000, circuit=team_circuit)
    result = summary(played)
    st.altair_chart(draw_wins(result["wins"].head(6)), width="stretch")
    st.caption("How to read it: we drive the race 2,000 times, with safety cars, tyre wear and pit "
               "stops drawn from real earlier races. A longer bar = wins more often. The chances "
               "are a bit too sure of themselves, so use them to compare, not to bet.")
    with section("How risky is every strategy?"):
        st.altair_chart(engineer.draw_risk(engineer.risk_table(played).head(6)), width="stretch")
        st.caption("How to read it: the red dot is a usual day. The line goes from a good day (left) to "
                   "a bad day (right), and 8 of 10 races are on the line. A short line = a safe "
                   "strategy, a long line = a gamble. The starting tyre does not change this tab.")
        shown = result.head(6).rename(columns={
            "wins": "Wins (%)", "usually_behind": "Average seconds behind the winner",
            "bad_day": "Seconds behind on a bad day (worst 1 in 10)"})
        st.dataframe(shown.round(1), width="stretch")

st.divider()
st.caption("The strategies are learned from the dry races of 2021 to 2025, without rain and traffic. "
           "\"Driver or car?\" and \"Title fight\" use 2021 to 2026, and "
           "\"Simulator\" plays 2022 to 2026. \"2027 forecast\" learns from 2010 to 2026.")
show_footer()
