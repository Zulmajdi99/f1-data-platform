"""Race strategy: choose a Grand Prix, and find out when to stop and on which tyre."""
from dataclasses import replace

import pandas as pd
import streamlit as st

from f1platform import engineer, look, tracks
from f1platform.duels import chance_curve, compare_moves, find_pairs, learn_duels
from f1platform.flags import flag, with_flag
from f1platform.laps import DRY, read_laps
from f1platform.luck import learn_luck, play, summary
from f1platform.page_parts import (
    FIRST_LOCKED_SEASON,
    KEEP,
    choose_plan,
    open_tracks,
    race_names,
    section,
)
from f1platform.pit_wall import (
    NEW_RACES,
    against_the_computer,
    check_plan,
    draw_stints,
    draw_wins,
    radio_call,
    stints,
    track_name,
)
from f1platform.strategy import all_strategies, learn


@st.cache_resource(show_spinner="Learning from the earlier races...")
def learn_once():
    """This takes a few seconds, so we do it only once and keep the answer."""
    laps = read_laps()
    laps = laps[laps["season"] < FIRST_LOCKED_SEASON]
    known = learn(laps)
    return known, learn_luck(laps), learn_duels(known, find_pairs(laps))


def show_plan(circuit, table, best, best_tyres) -> None:
    """The five fastest strategies."""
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


def show_tyres(circuit, known, names, here) -> None:
    """How fast every tyre is, and which tracks eat the most tyres."""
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


def show_undercut(circuit, duels) -> None:
    """Stop before the rival, or after them?"""
    st.write("You are stuck behind a rival. Both cars are equally fast and still have to stop. "
             "Do you stop **first** (undercut) or **later** (overcut)?")
    one, two = st.columns(2)
    gap = one.slider("Gap to the car in front (seconds)", 0.0, 6.0, 1.5, 0.1, key="gap", **KEEP)
    between = two.slider("Laps between the two stops", 1, 6, 2, key="between", **KEEP)
    age = one.slider("Age of the old tyres (laps)", 5, 35, 20, key="age", **KEEP)
    old_tyre = two.selectbox("Tyres now", DRY, index=1, key="old_tyre", **KEEP)
    new_tyre = two.selectbox("New tyres", DRY, index=2, key="new_tyre", **KEEP)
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
    watch = st.radio("Watch", ["undercut", "overcut"], horizontal=True, key="watch", **KEEP)
    st.iframe(look.duel_picture(watch, moves.loc[watch, "gap_after"], between), height="content")
    st.caption("The drawing shows the idea and the most likely end. The distances are not to scale.")
    st.altair_chart(look.draw_chances(
        chance_curve(circuit, duels, old_tyre, age, new_tyre, between), gap), width="stretch")
    st.caption("How to read it: higher = a better chance to be in front after both stops. Learned "
               "from more than 9,000 real pairs of cars. Traffic is only in here as luck: we do "
               "not know where you come out of the pits.")


def show_safety_car(circuit, luck, best, best_tyres, here) -> None:
    """What the engineer says on the radio."""
    st.write(f"Your plan is **{best['tyres']}**, and you are still on your first tyres "
             f"({best_tyres[0]}). The plan says: stop on lap {best['stop_laps'][0]}.")
    lap = st.slider("Lap now", 1, circuit.race_laps - 1, max(best["stop_laps"][0] - 4, 1),
                    key=f"lap_{here}_{circuit.race_laps}", **KEEP)
    safety_car = st.toggle("A safety car is out", key="safety_car", **KEEP)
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


def show_risk(known, luck, here, team_circuit) -> None:
    """Play the race 2,000 times, with luck."""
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


def show_game(circuit, table) -> None:
    """Your own plan against the computer."""
    st.write("Make your own plan. Can you get as close as possible to the computer?")
    tyres, stop_laps = choose_plan(circuit.race_laps, "mine")
    problem = check_plan(circuit, tyres, stop_laps)
    if problem:
        st.warning(problem)
    else:
        slower = against_the_computer(circuit, tyres, stop_laps)
        mine = pd.DataFrame({"name": ["You"], "tyres": [" - ".join(tyres)],
                             "stop_laps": [stop_laps]})
        if st.toggle("Show the plan of the computer", key="show_computer", **KEEP):
            mine = pd.concat([mine, table.head(1).assign(name="Computer")])
        st.altair_chart(draw_stints(stints(mine, circuit.race_laps), circuit.race_laps),
                        width="stretch")
        if slower < 0.05:
            st.success("Perfect! You are as fast as the computer. :material/trophy:")
        elif slower < 2:
            st.success(f"Very good! Only {slower:.1f} seconds slower than the computer.")
        else:
            st.info(f"You are {slower:.1f} seconds slower than the computer. Try again!")


def show_page() -> None:
    try:
        names = race_names()
        known, luck, duels = learn_once()
    except FileNotFoundError:
        st.error("The lap table is missing. Run this first: python -m f1platform features")
        return
    boxes = st.columns([1.3, 1, 1, 1, 1])
    ids = list(names)
    here = boxes[0].selectbox("Grand Prix", ids, key="circuit",
                              format_func=lambda one: with_flag(names[one]),
                              index=ids.index("monza") if "monza" in ids else 0, **KEEP)
    new_track = known.laps[known.laps["circuit_id"] == here].empty
    real = known.circuit(here, NEW_RACES[here][1] if new_track else None)
    usual = {f"cost_{here}": round(real.stop_cost, 1), f"wear_{here}": 100,
             f"laps_{here}": real.race_laps, f"start_{here}": "Any tyre"}
    for key, value in usual.items():
        st.session_state.setdefault(key, value)     # only the first time
    stop_cost = boxes[1].slider("A stop costs (seconds)", 10.0, 40.0, step=0.1, key=f"cost_{here}", **KEEP)
    wear = boxes[2].slider("Tyre wear (100% = usual)", 50, 200, step=10, format="%d%%",
                           key=f"wear_{here}", **KEEP)
    race_laps = boxes[3].slider("Laps in the race", 20, 90, key=f"laps_{here}", **KEEP)
    start_tyre = boxes[4].selectbox("Start on", ["Any tyre", *DRY], key=f"start_{here}", **KEEP)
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
        st.warning("No sensible strategy for this race. Change one of the boxes.")
        return
    best = table.iloc[0]
    best_tyres = best["tyres"].split(" - ")

    tabs = st.tabs([":material/view_timeline: Best plan", ":material/tire_repair: Tyres",
                    ":material/route: Track", ":material/swap_vert: Undercut",
                    ":material/car_crash: Safety car", ":material/bar_chart: Strategy risk",
                    ":material/computer: Beat the computer"])
    with tabs[0]:
        show_plan(circuit, table, best, best_tyres)
    with tabs[1]:
        show_tyres(circuit, known, names, here)
    with tabs[2]:
        show_track(here, names)
    with tabs[3]:
        show_undercut(circuit, duels)
    with tabs[4]:
        show_safety_car(circuit, luck, best, best_tyres, here)
    with tabs[5]:
        show_risk(known, luck, here, team_circuit)
    with tabs[6]:
        show_game(circuit, table)


show_page()
st.divider()
st.caption("The strategies are learned from the dry races of 2021 to 2025, without rain and traffic.")
