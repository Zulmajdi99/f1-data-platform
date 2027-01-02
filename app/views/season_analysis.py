"""Season analysis: who is good, the driver or the car? And who wins the title?"""
import pandas as pd
import streamlit as st

from f1platform import (
    badges,
    diary_page,
    driver_car,
    forecast_page,
    look,
    simulator_page,
    title_page,
)
from f1platform.flags import with_flag
from f1platform.page_parts import KEEP, open_ratings, section, show_names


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
                              format_func=driver_car.driver_name, key=f"driver_{title}_{season}", **KEEP)
        team = st.selectbox("Car", teams, index=teams.index(car),
                            format_func=badges.with_badge, key=f"car_{title}_{season}", **KEEP)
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
    kind = one.radio("What do you want to see?", driver_car.KINDS, horizontal=True, key="kind", **KEEP)
    data = ratings[kind]
    seasons = sorted(data.cars.table["season"].unique(), reverse=True)
    season = two.selectbox("Season", seasons, key="rating_season", **KEEP)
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
    how = boxes[0].selectbox("What do you want to change?", title_page.CHANGES, key="title_change", **KEEP)
    if how == "No sprints":
        return title_page.change(points, how)
    event = "Grand Prix"
    races = title_page.race_labels(points)
    last = max(races)
    race_box = boxes[1].container()              # the race goes above "Which one?"
    if how != "Cancel the weekend" and sprints:
        event = boxes[1].radio("Which one?", list(title_page.EVENTS), key="title_event",
                               horizontal=True, **KEEP)
        races = sprints if event == "Sprint" else races
    round_ = race_box.selectbox("Race", list(races), format_func=lambda one: with_flag(races[one]),
                                index=list(races).index(last) if last in races else 0,
                                key=f"title_race_{season}_{event}", **KEEP)
    if how == "Cancel the weekend":
        return title_page.change(points, how, round_)
    event = title_page.EVENTS[event]
    order = title_page.in_order(points, round_, event)
    drivers = sorted(order, key=nice)
    names = f"{season}_{round_}_{event}"
    one = boxes[2].selectbox("Driver", drivers, index=drivers.index(order[0]), format_func=nice,
                             key=f"title_one_{names}", **KEEP)
    two = None
    if how == "Swap two drivers":
        two = boxes[3].selectbox("Trades places with", drivers, index=drivers.index(order[1]),
                                 format_func=nice, key=f"title_two_{names}", **KEEP)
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
    who = left.radio("Whose title?", ["Drivers", "Teams"], horizontal=True, key="title_who", **KEEP).lower()
    seasons = sorted(every_point["season"].unique().tolist(), reverse=True)
    season = right.selectbox("Season", seasons, key="title_season", **KEEP)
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
                            key=f"title_lines_{who}_{season}", **KEEP)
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
    who = left.radio("Whose title?", ["Drivers", "Teams"], horizontal=True, key="sim_who", **KEEP).lower()
    seasons = sorted(tables["sim_rules"]["season"].tolist(), reverse=True)
    season = middle.selectbox("Season", seasons, key="sim_season", **KEEP)
    points = tables["championship"]
    points = points[points["season"] == season]
    last = int(points["round"].max())
    races = title_page.race_labels(points)
    after = right.select_slider("We stand after round", range(3, last), value=(last + 1) // 2,
                                format_func=races.get, key=f"sim_after_{season}", **KEEP)

    st.markdown("**What if a team brings an upgrade now?**")
    left, right = st.columns([1, 2])
    now = tables["sim_results"].query("season == @season and round == @after")
    teams = sorted(now["constructor_id"].unique(), key=driver_car.team_name)
    team = left.selectbox("Team", teams, format_func=badges.with_badge,
                          key=f"sim_team_{season}", **KEEP)
    words = right.select_slider("Their car is from now on", list(simulator_page.UPGRADES),
                                value="No change", key=f"sim_upgrade_{season}", **KEEP)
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
    if st.toggle("Show what really happened", key="sim_real", **KEEP):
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
                                key=f"sim_lines_{who}_{season}", **KEEP)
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
    who = st.radio("Whose title?", ["Drivers", "Teams"], horizontal=True, key="next_who", **KEEP).lower()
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
    what_if = st.toggle("What if only the second half of 2026 counts?", key="next_half", **KEEP)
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
                                index=list(drivers).index(top_driver), key="next_driver", **KEEP)
        team = right.selectbox("Teams' champion", list(teams), format_func=badges.with_badge,
                               index=list(teams).index(top_team), key="next_team", **KEEP)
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
                                  format_func=lambda one: diary_page.page_name(pages[one - 1]), **KEEP)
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


driver_tab, title_tab, simulator_tab, next_tab, diary_tab = st.tabs(
    [":material/sports_motorsports: Driver or car?", ":material/leaderboard: Title fight",
     ":material/memory: Simulator", ":material/query_stats: 2027 forecast",
     ":material/menu_book: Prediction diary"])
with driver_tab:
    show_driver_or_car()
with title_tab:
    show_title_fight()
with simulator_tab:
    show_simulator()
with next_tab:
    show_forecast()
with diary_tab:
    show_diary()

st.divider()
st.caption("\"Driver or car?\" and \"Title fight\" use 2021 to 2026, and \"Simulator\" plays 2022 to "
           "2026. \"2027 forecast\" learns from 2010 to 2026.")
