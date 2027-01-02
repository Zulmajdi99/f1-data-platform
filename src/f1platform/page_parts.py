"""The parts that more than one page of the pit wall uses. Every page is a file in app/views."""
import pandas as pd
import streamlit as st

from f1platform import driver_car, laps, pit_wall, tracks

# A box forgets its choice when you go to another page. With **KEEP it remembers it, until you
# refresh the browser. Use it like this: st.slider("Laps", 1, 70, key="laps", **KEEP)
KEEP = {"persist_state": "session"}
FIRST_LOCKED_SEASON = 2026      # "Race strategy" learned from 2021 to 2025, as in the exam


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


@st.cache_resource(show_spinner=False)
def race_names() -> dict[str, str]:
    """The id and the name of every Grand Prix, such as "monza"."""
    table = laps.read_laps()
    table = table[table["season"] < FIRST_LOCKED_SEASON]
    return pit_wall.add_new_races(pit_wall.circuit_names(table))


@st.cache_resource(show_spinner=False)
def open_tracks(names: dict):
    return tracks.read_tracks(names)


@st.cache_resource(show_spinner="Comparing teammates...")
def open_ratings():
    return driver_car.read_ratings()


def choose_plan(race_laps: int, name: str) -> tuple[list[str], list[int]]:
    """The boxes to make your own strategy. name keeps the boxes of two tabs apart."""
    stops = st.radio("Pit stops", [1, 2, 3], horizontal=True, key=f"{name}_stops", **KEEP)
    tyres, stop_laps = [], []
    for number, column in enumerate(st.columns(stops + 1)):
        with column:
            tyres.append(st.selectbox(f"Tyre {number + 1}", laps.DRY, index=min(number + 1, 2),
                                      key=f"{name}_tyre_{number}", **KEEP))
            if number < stops:
                start = max(race_laps * (number + 1) // (stops + 1) - 6, number + 1)
                stop_laps.append(st.number_input(
                    f"Stop {number + 1} on lap", 1, race_laps - 1, start,
                    key=f"{name}_stop_{race_laps}_{stops}_{number}", **KEEP))
    return tyres, stop_laps
