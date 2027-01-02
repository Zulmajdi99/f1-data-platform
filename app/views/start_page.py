"""The start page: the big title, and one card for every other page."""
from pathlib import Path

import pandas as pd
import streamlit as st

from f1platform import look, seasons_page

HERE = Path(__file__).resolve().parent


@st.cache_data(show_spinner=False)
def count_races() -> int:
    """All Grands Prix since 1950 in our table of podiums."""
    podiums = pd.read_parquet(seasons_page.FOLDER / "podiums.parquet", columns=["season", "round"])
    return len(podiums.drop_duplicates())


def door(name: str, icon: str, title: str, what: str) -> None:
    """A card that opens another page. name = the file of that page, without .py."""
    with st.container(key=f"door_{name}"):
        st.page_link(HERE / f"{name}.py", label=title, icon=f":material/{icon}:", width="stretch")
        st.caption(what)


st.html(look.behind_the_title(look.chequered_flag()))
with st.container(key="top"):
    st.title("The :red[pit wall]")
    st.html('<div class="fan">Race strategy, predictions and results since 1950, '
            'built from real race data</div>')

try:
    races = f"All {count_races():,} races"
except FileNotFoundError:       # the tables are not there yet
    races = "All races"
st.html('<div class="above">What happened</div>')
door("results_history", "history", "Results & history",
     f"{races} since 1950: results, standings, drivers, teams, tracks and champions")

st.html('<div class="above">What we calculated</div>')
one, two, three = st.columns(3)
with one:
    door("race_strategy", "sports_score", "Race strategy", "When to stop, and on which tyre")
with two:
    door("beat_the_teams", "headset_mic", "Beat the teams", "Play an old race and beat the real teams")
with three:
    door("season_analysis", "trophy", "Season analysis", "Title fight, simulator and the 2027 forecast")
st.divider()
