"""The front door of the online page. On your laptop, keep using app/pit_wall_page.py.

The online computer only has what is on GitHub. So before the page starts, we tell it where the
code is (src) and where the small copy of the tables is (online/tables).
"""
import os
import sys
from pathlib import Path

import streamlit as st

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
os.environ["F1_DATA_DIR"] = str(HERE / "tables")
if str(PROJECT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT / "src"))

st.navigation([st.Page(PROJECT / "app" / "pit_wall_page.py", title="F1 pit wall")],
              position="hidden").run()
st.caption(
    "Data: [OpenF1](https://openf1.org) and [Jolpica-F1](https://github.com/jolpica/jolpica-f1), "
    "changed and combined for this project, under "
    "[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The seasons 2021 and "
    "2022 were loaded with [FastF1](https://github.com/theOehrly/Fast-F1). A learning project, "
    "not for sale. Unofficial: not connected to Formula 1 or any team.")
