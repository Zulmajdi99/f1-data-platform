"""The pit wall: your first page in the browser. Start it from the project folder with

    python -m streamlit run app/pit_wall_page.py
"""
import random
from dataclasses import replace

import pandas as pd
import streamlit as st

from f1platform import (
    driver_car,
    engineer,
    forecast_page,
    look,
    simulator_page,
    title_page,
    tracks,
)
from f1platform.duels import chance_curve, compare_moves, find_pairs, learn_duels
from f1platform.features import read_pre_race
from f1platform.laps import DRY, read_laps
from f1platform.luck import learn_luck, play, summary
from f1platform.pit_wall import (
    against_the_computer,
    check_plan,
    circuit_names,
    draw_stints,
    draw_wins,
    radio_call,
    stints,
)
from f1platform.replay import (
    all_drivers,
    computer_drives,
    make_replay,
    next_question,
    nice_name,
    old_races,
    real_plans,
    seconds_lost,
)
from f1platform.strategy import all_strategies, learn

FIRST_LOCKED_SEASON = 2026      # the strategy tabs learned from 2021 to 2025, as in the exam

st.set_page_config(page_title="F1 pit wall", page_icon="🏁", layout="wide")


@st.cache_resource(show_spinner="Learning from the earlier races...")
def learn_once():
    """This takes a few seconds, so we do it only once and keep the answer."""
    laps = read_laps()
    laps = laps[laps["season"] < FIRST_LOCKED_SEASON]
    known = learn(laps)
    return circuit_names(laps), known, learn_luck(laps), learn_duels(known, find_pairs(laps))


@st.cache_resource(show_spinner="Opening the old races...")
def open_old_races():
    laps = read_laps()
    laps = laps[laps["season"] < FIRST_LOCKED_SEASON]
    plans = real_plans(laps)
    races = old_races(laps, plans)
    races = races[races["season"] > laps["season"].min()]       # we need an earlier season
    races["label"] = races["season"].astype(str) + " " + races["race_name"]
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
        st.info("OpenF1 has no fast lap of this track (2023 to 2025).")
    else:
        track = table.loc[here]
        left, right = st.columns([3, 2])
        left.altair_chart(tracks.draw_map(points[points["circuit_id"] == here]))
        with right:
            st.metric("Family", track["family"])
            if track["turns"] > 0:              # not known for every track
                st.metric("Turns", f"{track['turns']:.0f}")
            st.metric("Top speed", f"{track['top_speed']:.0f} km/h")
            st.metric("Full throttle", f"{track['full_throttle']:.0f}% of the lap")
            st.metric("Hard brakings", f"{track['hard_braking']:.0f} per lap")
            alike = [names.get(one, one) for one in tracks.look_alikes(table, here)]
            st.write("**Most like this track:** " + ", ".join(alike))
        st.caption("One fast qualifying lap, seen from above. Blue = fast, red = medium, "
                   "yellow = slow. Hold the mouse on the track to see the speed.")
    st.subheader("The three track families")
    st.altair_chart(tracks.draw_families(table, here), width="stretch")
    st.caption("How to read it: every dot is a track. More to the right = more fast corners. "
               "Higher = more hard brakings. The ring is your track. The computer also used full "
               "throttle and slow corners, so colours can overlap here. The family does not tell "
               "you how fast the tyres wear: we tested that, and found no clear link.")
    if table["turns"].notna().any():
        st.subheader("Do more turns mean more hard braking?")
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
                            format_func=driver_car.team_name, key=f"car_{title}_{season}")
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

    st.subheader("Swap the seats")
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
        }, "red" if chance > 0.5 else "silver", chance))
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
        st.write(f"🤔 {words} It contains 0, so the model is **not sure**." if low <= 0
                 else f"✅ {words} It stays above 0, so the model is **quite sure**.")
    st.caption("How to read it: 0% is an average driver or an average car of this season, and higher "
               "is faster. The model draws 4,000 possible worlds that fit the duels, and the chance "
               "is the share of them in which this driver is faster over a whole season. It is "
               "only as good as the model, and one single race has much more luck. We also do not "
               "know how a driver gets used to a new car.")

    st.subheader(f"The drivers of {season}, without the car")
    drivers["name"] = drivers["driver_id"].map(driver_car.driver_name)
    chosen = [driver_car.driver_name(first[0]), driver_car.driver_name(second[0])]
    st.altair_chart(driver_car.draw_ratings(
        drivers, chosen, "Faster than an average driver in the same car, in %"), width="stretch")
    st.caption("How to read it: the dot is our estimate and the line is the range. If two lines "
               "overlap a lot, we cannot say who is better. Red = the drivers that you chose. "
               + ("We tested this by hiding duels: in qualifying the chain picked the faster "
                  "teammate 14 of 21 times, so be careful with it." if kind == "Qualifying" else
                  "We tested this by hiding duels: in the race the chain picked the faster "
                  "teammate 17 of 19 times."))

    st.subheader(f"The cars of {season}, without the driver")
    cars = cars.assign(name=cars["constructor_id"].map(driver_car.team_name))
    st.altair_chart(driver_car.draw_ratings(
        cars, [driver_car.team_name(first[1]), driver_car.team_name(second[1])],
        "Faster than an average car, in %"), width="stretch")

    st.subheader("So: driver or car?")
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
    round_ = race_box.selectbox("Race", list(races), format_func=races.get,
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

    st.subheader("What if a result were different?")
    changed = choose_change(points, season)
    st.button("↺ Back to the start", on_click=forget_change, key="title_reset")
    if changed is not None:
        result = title_page.compare_table(points, changed, who)
        champion, gap = result["Name"][0], result["Points"][0] - result["Points"][1]
        words = (f"by {gap:g} points" if gap != 1 else "by 1 point") if gap else "on wins"
        if champion == order[0]:
            st.write(f"✅ **{champion}** is still the champion, {words}.")
        else:
            st.write(f"🔄 The points now say **{champion}** is the champion, {words}!")
        st.dataframe(result, hide_index=True, width="stretch")
    st.caption("This is only counting, not a prediction. In real life the other drivers would have "
               "raced differently too. If a driver is taken out, everybody behind moves up one "
               "place. The point for the fastest lap (until 2024) stays with the driver who won it.")

    st.subheader(f"The biggest surprises of {season}")
    if season not in set(drives["season"]):
        st.info("Our model needs earlier seasons to learn from, so the surprises start in "
                f"{drives['season'].min()}.")
    else:
        for column, title, worst in zip(st.columns(2), ["Better than expected",
                                                        "Worse than expected"], [False, True],
                                        strict=True):
            column.markdown(f"**{title}**")
            column.dataframe(title_page.surprise_table(drives, season, worst), hide_index=True,
                             width="stretch")
        st.caption("Expected = the place that our model guessed before the start. Surprise = "
                   "expected minus finished, so +7 = 7 places better. Only cars that reached the "
                   "finish count.")
    st.subheader("Does momentum exist?")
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
    team = left.selectbox("Team", teams, format_func=driver_car.team_name,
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
    st.dataframe(simulator_page.chance_table(games, before, real), hide_index=True,
                 width="stretch")
    st.caption("How to read it: 30% = champion in 1,500 of the 5,000 games. We tested this on old "
               "seasons: when it said about 30%, it happened in about 30% of the cases. But there "
               "were only 14 champions, so it is an estimate and not a proof. The range of the "
               "points is a little too narrow: the real end was inside in 93% of the cases.")

    st.subheader("🎲 Throw one season")
    st.button("Throw the dice", on_click=throw_one_season, key="sim_button")
    throw = st.session_state.get("sim_throw", 0)
    if throw:
        upgrade = {team: change} if change else None
        game = simulator_page.one_game(simulator_page.play(tables, season, after, upgrade, 1,
                                                           seed=throw)[who])
        st.write(f"Season number {throw}: **{game['Name'][0]}** is the champion!")
        st.dataframe(game, hide_index=True, width="stretch")
        st.caption("This is one possible end. Throw again, and it can be somebody else.")

    st.subheader(f"The whole story of {season}")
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
    st.dataframe(forecast_page.chance_table(table, what_if), hide_index=True, width="stretch")
    if what_if:
        st.caption("Verstappen was much stronger after round 11 of 2026. This is a what-if: we did "
                   "not test if the second half says more about the next season.")

    st.subheader("🤝 Your bet")
    drivers, teams = forecast_page.pick_boxes(tables)
    top_driver, top_team = (forecast_page.choose(tables, one)["id"][0] for one in
                            ("drivers", "teams"))
    left, right = st.columns(2)
    driver = left.selectbox("Drivers' champion", list(drivers), format_func=drivers.get,
                            index=list(drivers).index(top_driver), key="next_driver")
    team = right.selectbox("Teams' champion", list(teams), format_func=teams.get,
                           index=list(teams).index(top_team), key="next_team")
    pick = forecast_page.your_pick(tables, driver, team)
    boxes = st.columns(3)
    boxes[0].metric(drivers[driver], forecast_page.percent(pick["driver"]))
    boxes[1].metric(teams[team], forecast_page.percent(pick["team"]))
    boxes[2].metric("Both in the same season", forecast_page.percent(pick["both"]))
    st.caption("Car and driver go together: if a driver wins the title, their team often wins "
               "too. So two picks from different teams come true together less often.")

    st.subheader("Would this have worked before?")
    old, right_ones, many = forecast_page.old_seasons(tables, who)
    st.write(f"We stood before every old season and used only what we knew then. Our favourite won "
             f"**{right_ones} of {many}** times.")
    st.dataframe(old, hide_index=True, width="stretch", height="content")
    st.caption("The biggest surprises came with big new rules, in 2014 and 2026. The engine rules "
               "change a little in 2027 too, and the computer does not know that.")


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
        st.success(f"## 🏆 {words}!\nYou beat {beaten} of the {len(drivers)} real strategies.")
    elif beaten >= len(drivers) * 0.4:
        st.info(f"## 👍 {words}\nYou beat {beaten} of the {len(drivers)} real strategies.")
    else:
        st.warning(f"## 🔧 {words}\nYou beat {beaten} of the {len(drivers)} real strategies.")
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
    st.write("🚨 Slow laps behind a safety car: " + (", ".join(map(str, out)) if out else "none"))
    st.caption("How to read it: +5.0 s = this strategy loses 5 seconds against the best one here, "
               "if everybody drives the same car. P1, P2 and P3 are the real podium. A fast car can "
               "win with a slow strategy, so the winner is not always on top.")


st.html(look.STYLE)
st.title("The :red[pit wall]")
try:
    names, known, luck, duels = learn_once()
except FileNotFoundError:
    st.error("The lap table is missing. Run this first: python -m f1platform features")
    st.stop()

race_group, teams_group, season_group = st.tabs(
    ["🏁 One race", "👥 Against the teams", "🏆 The season"])

# ---------- The season ----------

driver_tab, title_tab, season_tab, next_tab = season_group.tabs(
    ["🏎️ Driver or car?", "👑 Title fight", "🔮 Simulator", "🔭 2027 forecast"])

with driver_tab:
    show_driver_or_car()

with title_tab:
    show_title_fight()

with season_tab:
    show_simulator()

with next_tab:
    show_forecast()

# ---------- Against the teams ----------

with teams_group:
    try:
        old_laps, old_plans, races = open_old_races()
        labels = races.index.tolist()
    except FileNotFoundError:
        labels = []
    if not labels:
        st.info("There are no old races to replay yet.")
    else:
        st.write("Go back in time! Choose an old race and make your strategy, **before** you know "
                 "what happened. Then see if you beat the real teams.")
        one, two = st.columns([3, 1], vertical_alignment="bottom")
        label = one.selectbox("Old race", labels, key="old_race")
        two.button("🎲 Surprise me", on_click=random_race, args=[labels], width="stretch")
        race = races.loc[label]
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
            if st.button("🚦 Start the race", type="primary", disabled=bool(problem)):
                question = next_question(replay, tyres, stop_laps)
                game.update(tyres=tyres, stop_laps=stop_laps, question=question,
                            stage="question" if question else "done")
                st.rerun()
        elif game["stage"] == "question":
            lap, changed = game["question"]
            planned = next(stop for stop in game["stop_laps"] if stop > lap)
            st.error(f"## 🚨 Lap {lap}: a safety car!\nYour next stop is planned on lap "
                     f"{planned}. A stop now is about {replay.luck.saved:.1f} seconds cheaper.")
            now, wait = st.columns(2)
            if now.button("📻 Box now!", type="primary", width="stretch"):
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
            st.subheader("Your season")
            st.dataframe(pd.DataFrame(st.session_state["scores"]).T, width="stretch")
            st.caption("Only your first try of every race counts. After that you know the answer! "
                       "Refresh the page to start a new season.")

# ---------- One race: choose a race, and play with "what if" ----------

with race_group:
    boxes = st.columns([1.3, 1, 1, 1, 1])
    ids = list(names)
    here = boxes[0].selectbox("Grand Prix", ids, format_func=names.get, key="circuit",
                              index=ids.index("monza") if "monza" in ids else 0)
    real = known.circuit(here)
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
    st.button("↺ Back to the real values", on_click=st.session_state.update, args=[usual],
              disabled=not changed, key="reset")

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
    st.stop()
best = table.iloc[0]
best_tyres = best["tyres"].split(" - ")

(plan_tab, engineer_tab, track_tab, duel_tab, radio_tab, luck_tab, game_tab) = race_group.tabs(
    ["📋 Best plan", "🔧 Engineer", "🗺️ Track", "⚔️ Undercut", "🚨 Safety car!", "🎲 2,000 races",
     "🎮 Beat the computer"])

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
    st.subheader("How fast is every tyre?")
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
    st.subheader("Which tracks eat the most tyres?")
    st.altair_chart(engineer.draw_tracks(engineer.hungry_tracks(known, names), here),
                    width="stretch")
    st.caption("Red is the track that you chose. The sliders do not change this chart. It "
               "measures the track and the tyres that Pirelli brought there together.")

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
            st.success("Perfect! You are as fast as the computer. 🏆")
        elif slower < 2:
            st.success(f"Very good! Only {slower:.1f} seconds slower than the computer.")
        else:
            st.info(f"You are {slower:.1f} seconds slower than the computer. Try again!")

# ---------- 4. Safety car! ----------

with radio_tab:
    st.write(f"Your plan is **{best['tyres']}**, and you are still on your first tyres "
             f"({best_tyres[0]}). The plan says: stop on lap {best['stop_laps'][0]}.")
    lap = st.slider("Lap now", 1, circuit.race_laps - 1, max(best["stop_laps"][0] - 4, 1),
                    key=f"lap_{here}_{circuit.race_laps}")
    safety_car = st.toggle("A safety car is out", key="safety_car")
    call, win = radio_call(circuit, luck, best_tyres, lap, safety_car)
    if call == "box":
        st.success(f"## 📻 Box, box!\nStopping now wins {win:.1f} seconds against waiting.")
    elif call == "stay out":
        st.info(f"## 📻 Stay out!\nStopping now loses {-win:.1f} seconds against waiting.")
    elif call == "last chance":
        st.success("## 📻 Box, box!\nThis is the last lap that these tyres can do.")
    elif call == "too early":
        st.info("## 📻 Stay out!\nToo early: the next tyres cannot reach the finish.")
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
    st.subheader("How risky is every strategy?")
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
