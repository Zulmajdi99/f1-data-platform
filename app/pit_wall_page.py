"""The pit wall: your page in the browser. Start it from the project folder with

    python -m streamlit run app/pit_wall_page.py

This file is only the front door: the look, the menu on top and the footer. Every page is its own
file in app/views, and only the page that you open runs.
"""
from pathlib import Path

import streamlit as st

from f1platform import look
from f1platform.flags import style as flags_style

VIEWS = Path(__file__).resolve().parent / "views"

start = st.Page(VIEWS / "start_page.py", title="Start", default=True)
facts = [st.Page(VIEWS / "results_history.py", title="Results & history")]
calculated = [st.Page(VIEWS / "race_strategy.py", title="Race strategy"),
              st.Page(VIEWS / "beat_the_teams.py", title="Beat the teams"),
              st.Page(VIEWS / "season_analysis.py", title="Season analysis")]


def show_menu(open_page) -> None:
    """Our own menu. The open page is white, and the others are grey."""
    def link(page, label: str) -> None:
        kind = "open" if page == open_page else "closed"
        with st.container(key=f"menu_{kind}_{page.url_path or 'start'}", width="content"):
            st.page_link(page, label=label)

    with st.container(key="menu", horizontal=True, vertical_alignment="center"):
        link(start, "The :red[pit wall]")
        for page in facts:
            link(page, page.title)
        st.html('<div class="line"></div>', width="content")     # facts | what we calculated
        for page in calculated:
            link(page, page.title)


def show_footer() -> None:
    """Formula 1 asks for these words in the footer of an unofficial website. Do not change them:
    https://www.formula1.com/en/toolbar/guidelines.html"""
    st.caption("This website is unofficial and is not associated in any way with the Formula 1 "
               "companies. F1, FORMULA ONE, FORMULA 1, FIA FORMULA ONE WORLD CHAMPIONSHIP, GRAND "
               "PRIX and related marks are trade marks of Formula One Licensing B.V.")


page = st.navigation([start, *facts, *calculated], position="hidden")     # which page is open?
st.set_page_config(page_title="The pit wall" if page == start else f"{page.title} · The pit wall",
                   page_icon=":material/sports_score:", layout="wide")
st.html(look.STYLE)
st.html(flags_style())
show_menu(page)
page.run()
show_footer()
