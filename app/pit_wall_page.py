"""The pit wall: your first page in the browser. Start it from the project folder with

    python -m streamlit run app/pit_wall_page.py
"""
from dataclasses import replace

import pandas as pd
import streamlit as st

from f1platform import look
from f1platform.duels import chance_curve, compare_moves, find_pairs, learn_duels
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
from f1platform.strategy import all_strategies, learn

FIRST_LOCKED_SEASON = 2026      # the final exam of part 2 is still closed

st.set_page_config(page_title="F1 pit wall", page_icon="🏁", layout="wide")


@st.cache_resource(show_spinner="Learning from the earlier races...")
def learn_once():
    """This takes a few seconds, so we do it only once and keep the answer."""
    laps = read_laps()
    laps = laps[laps["season"] < FIRST_LOCKED_SEASON]
    known = learn(laps)
    return circuit_names(laps), known, learn_luck(laps), learn_duels(known, find_pairs(laps))


st.html(look.STYLE)
st.title("The :red[pit wall]")
try:
    names, known, luck, duels = learn_once()
except FileNotFoundError:
    st.error("The lap table is missing. Run this first: python -m f1platform features")
    st.stop()

# ---------- Left: choose a race, and play with "what if" ----------

with st.sidebar:
    st.header("The race")
    ids = list(names)
    here = st.selectbox("Grand Prix", ids, format_func=names.get, key="circuit",
                        index=ids.index("monza") if "monza" in ids else 0)
    real = known.circuit(here)
    st.header("What if...")
    usual = {f"cost_{here}": round(real.stop_cost, 1), f"wear_{here}": 100}
    for key, value in usual.items():
        st.session_state.setdefault(key, value)     # only the first time
    stop_cost = st.slider("A pit stop costs (seconds)", 10.0, 40.0, step=0.1, key=f"cost_{here}")
    wear = st.slider("The tyres wear (100% = as usual)", 50, 200, step=10, format="%d%%",
                     key=f"wear_{here}")
    st.button("↺ Back to the real values", on_click=st.session_state.update, args=[usual],
              disabled=(stop_cost, wear) == tuple(usual.values()), key="reset", width="stretch")

circuit = replace(real, stop_cost=stop_cost, wear=real.wear * wear / 100)
table = all_strategies(circuit)
if table.empty:
    st.warning("No sensible strategy for this race.")
    st.stop()
best = table.iloc[0]
best_tyres = best["tyres"].split(" - ")

plan_tab, duel_tab, game_tab, radio_tab, luck_tab = st.tabs(
    ["📋 The best plan", "⚔️ Undercut or overcut", "🎮 Beat the computer", "🚨 Safety car!",
     "🎲 2,000 races"])

# ---------- 1. The best plan ----------

with plan_tab:
    left, middle, right = st.columns(3)
    left.metric("Pit stops", int(best["stops"]))
    middle.metric("Stop on lap", " and ".join(map(str, best["stop_laps"])))
    right.metric("Race", f"{circuit.race_laps} laps")
    top = table.head(5).copy()
    top["name"] = [f"{place}. +{slower:.1f} s" for place, slower in
                   enumerate(top["slower_by"], start=1)]
    st.altair_chart(draw_stints(stints(top, circuit.race_laps), circuit.race_laps), width="stretch")
    st.caption("How to read it: every row is one strategy, the fastest on top. S, M and H are the "
               "tyres, and the number is how many laps they drive. +7.1 s = 7.1 seconds slower "
               "than the best plan, in a race without safety cars.")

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
    st.iframe(look.duel_picture(watch, moves.loc[watch, "gap_after"], between), height=210)
    st.caption("The drawing shows the idea and the most likely end. The distances are not to scale.")
    st.altair_chart(look.draw_chances(
        chance_curve(circuit, duels, old_tyre, age, new_tyre, between), gap), width="stretch")
    st.caption("How to read it: higher = a better chance to be in front after both stops. Learned "
               "from more than 9,000 real pairs of cars. Traffic is only in here as luck: we do "
               "not know where you come out of the pits.")

# ---------- 3. Beat the computer ----------

with game_tab:
    st.write("Make your own plan. Can you get as close as possible to the computer?")
    stops = st.radio("Pit stops", [1, 2, 3], horizontal=True, key="stops")
    columns = st.columns(stops + 1)
    tyres, stop_laps = [], []
    for number, column in enumerate(columns):
        with column:
            tyres.append(st.selectbox(f"Tyre {number + 1}", DRY,
                                      index=min(number + 1, 2), key=f"tyre_{number}"))
            if number < stops:
                start = max(circuit.race_laps * (number + 1) // (stops + 1) - 6, number + 1)
                stop_laps.append(st.number_input(f"Stop {number + 1} on lap", 1,
                                                 circuit.race_laps - 1, start,
                                                 key=f"stop_{here}_{stops}_{number}"))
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
                    key=f"lap_{here}")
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

# ---------- 5. Luck ----------

with luck_tab:
    result = summary(play(known, luck, here, races=2000, circuit=circuit))
    st.altair_chart(draw_wins(result["wins"].head(6)), width="stretch")
    st.caption("How to read it: we drive the race 2,000 times, with safety cars, tyre wear and pit "
               "stops drawn from real earlier races. A longer bar = wins more often. The chances "
               "are a bit too sure of themselves, so use them to compare, not to bet.")
    shown = result.head(6).rename(columns={
        "wins": "Wins (%)", "usually_behind": "Average seconds behind the winner",
        "bad_day": "Seconds behind on a bad day (worst 1 in 10)"})
    st.dataframe(shown.round(1), width="stretch")

st.divider()
st.caption("Learned from the dry races of 2021 to 2025. Not included: rain and traffic.")
