"""Beat the teams: choose an old race, make your own strategy, and see if you beat the real teams."""
import random

import pandas as pd
import streamlit as st

from f1platform import look
from f1platform.features import read_pre_race
from f1platform.flags import with_flag
from f1platform.laps import read_laps
from f1platform.luck import learn_luck
from f1platform.page_parts import KEEP, choose_plan, section
from f1platform.pit_wall import check_plan, draw_stints, stints, track_name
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
from f1platform.strategy import learn

NOT_PLAYABLE = "  ·  not playable"            # behind the name of such an old race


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


def show_page() -> None:
    try:
        old_laps, old_plans, races = open_old_races()
        labels = races.index.tolist()
        playable = races.index[races["reason"] == ""].tolist()
    except FileNotFoundError:
        playable = []
    if not playable:
        st.info("There are no old races to replay yet.")
        return
    st.write("Go back in time! Choose an old race and make your strategy, **before** you know "
             "what happened. Then see if you beat the real teams.")
    one, two = st.columns([3, 1], vertical_alignment="bottom")
    st.session_state.setdefault("old_race", playable[0])
    label = one.selectbox("Old race", labels, key="old_race", format_func=lambda name:
                          with_flag(name) + (NOT_PLAYABLE if races["reason"][name] else ""), **KEEP)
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


show_page()
st.divider()
st.caption("For every old race, the computer learned only from the dry races of the seasons before it, "
           "without rain and traffic.")
