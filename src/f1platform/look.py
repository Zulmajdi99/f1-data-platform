"""The look of the pit wall page: black, red lines, glowing cards and two moving cars.

Everything here only makes pictures and HTML. All numbers come in from outside.
"""
import math
from html import escape
from urllib.parse import quote

import altair as alt
import pandas as pd

RED, SILVER, GREEN = "#ff2d3d", "#c9d1db", "#35d07f"

# The title has its own racing font from Google Fonts (free to use, open font licence).
STYLE = """<style>
@import url('https://fonts.googleapis.com/css2?family=Racing+Sans+One&display=swap');
.stApp { background: radial-gradient(1200px 500px at 75% -10%, #34151b 0%, #17191e 60%); }
.stAppHeader { background: transparent !important; }
.stApp h1 .stMarkdownColoredText { color: #ff2d3d !important;
                                   text-shadow: 0 0 28px rgba(255,45,61,.45); }
.stApp h1 { text-transform: uppercase; letter-spacing: .02em; font-weight: 400; line-height: 1.1;
            font-family: 'Racing Sans One', 'Chakra Petch', sans-serif;
            font-size: clamp(2.9rem, 8vw, 6.6rem); padding-bottom: .2rem; }
.stTabs [role="tablist"] { gap: 10px; flex-wrap: wrap; border: none; box-shadow: none;
                           padding: 4px 2px; overflow: visible; }
.stTabs [role="tablist"]::after, .stTabs .react-aria-SelectionIndicator { display: none; }
.stTabs [data-testid="stTab"] { height: auto; padding: 9px 18px; border-radius: 999px;
                                background: #2b2e36; transition: background .15s; }
.stTabs [data-testid="stTab"] p { color: #fafafa; font-weight: 700; }
.stTabs [data-testid="stTab"]:hover { background: #343742; }
.stTabs [data-testid="stTab"][aria-selected="true"] { background: #e3182a; }
.stMainBlockContainer { padding-top: 3.2rem; }
.st-key-menu { gap: .4rem 1.9rem; border-bottom: 1px solid #3a3f4a; padding-bottom: .7rem; }
.st-key-menu a, .st-key-menu a:hover { background: none; padding: 4px 0; }
.st-key-menu a p { color: #a5acb8; font-size: 1.05rem; font-weight: 600; }
.st-key-menu a:hover p, .st-key-menu [class*="st-key-menu_open"] a p { color: #fafafa; }
.st-key-menu [class*="_start"] a p { color: #fafafa; font-size: 1.5rem; font-weight: 400;
    font-family: 'Racing Sans One', 'Chakra Petch', sans-serif; text-transform: uppercase; }
.st-key-menu [class*="_start"] .stMarkdownColoredText { color: #ff2d3d !important; }
.st-key-menu .stHtml, .st-key-menu .stElementContainer:has(.line) { width: 1px !important; min-width: 0; }
.st-key-menu .line { width: 1px; height: 24px; margin: 0; background: #4a505c; }
@media (max-width: 800px) { .st-key-menu .line { display: none; } }
.above { color: #a5acb8; font-weight: 700; text-transform: uppercase; margin-top: 14px; }
[class*="st-key-door_"] { position: relative; background: #1f2228; border: 1px solid #3a3f4a;
    border-radius: 12px; padding: 20px 48px 20px 82px; gap: 0; min-height: 126px; justify-content: center; transition: border-color .2s, box-shadow .2s; }
[class*="st-key-door_"]:hover { border-color: #ff2d3d; box-shadow: 0 0 22px rgba(255,45,61,.28); }
[class*="st-key-door_"]::after { content: "\\203A"; position: absolute; right: 24px; top: 50%;
    transform: translateY(-50%); color: #a5acb8; font-size: 1.6rem; }
[class*="st-key-door_"] * { position: static; }      /* so that the link can grow to the whole card */
[class*="st-key-door_"] a { background: none !important; padding: 0; gap: 0; }
[class*="st-key-door_"] a > span:first-child { width: 0; min-width: 0; margin: 0; }     /* the icon stands apart */
[class*="st-key-door_"] a::after { content: ""; position: absolute; inset: 0; z-index: 1; }   /* click anywhere */
[class*="st-key-door_"] a p { font-family: 'Chakra Petch', sans-serif; font-size: 1.45rem; font-weight: 700; }
[class*="st-key-door_"] a [data-testid="stIconMaterial"] { position: absolute; left: 28px; top: 50%;
    transform: translateY(-50%); color: #ff2d3d; font-size: 2.2rem; }
.cards { display: flex; gap: 18px; flex-wrap: wrap; }
.card { flex: 1 1 300px; background: #1f2228; border: 1px solid #3a3f4a; border-radius: 12px;
        padding: 18px 22px; }
.card.red { border-color: #ff2d3d; box-shadow: 0 0 22px rgba(255,45,61,.28); }
.card.silver { border-color: #8b93a0; }
.card .name { font-size: 1.35rem; font-weight: 700; letter-spacing: .08em;
              text-transform: uppercase; }
.card.red .name { color: #ff5a67; }
.card .what { color: #a5acb8; margin-bottom: 10px; }
.card .row { display: flex; justify-content: space-between; align-items: baseline; gap: 12px;
             border-top: 1px solid #31353e; padding: 8px 0; }
.card .row span { color: #a5acb8; }
.card .row b { font-size: 1.25rem; }
.card .say { font-size: 1.1rem; padding: 6px 0 6px 12px; border-left: 3px solid #ff2d3d;
             margin: 8px 0; }
.meter { height: 8px; border-radius: 4px; background: #31353e; overflow: hidden; }
.meter div { height: 100%; border-radius: 4px; }
.card .who { display: flex; align-items: center; gap: 10px; }
.fan { color: #a5acb8; font-size: .9rem; }
.bet { display: flex; align-items: center; gap: 14px; border-top: 1px solid #31353e;
       padding: 10px 0; }
.bet span { color: #a5acb8; flex: 1; }
.bet small { display: block; color: #7d8593; }
.bet b { font-size: 1.15rem; text-align: right; }
.seal { display: flex; gap: 18px; align-items: center; background: #1f2228;
        border: 1px solid #3a3f4a; border-left: 4px solid #35d07f; border-radius: 12px;
        padding: 14px 20px; }
.seal.broken { border-left-color: #ff2d3d; }
.seal .big { font-size: 2rem; }
.icon { font-family: 'Material Symbols Rounded'; font-weight: 400; font-style: normal;
        letter-spacing: normal; text-transform: none; white-space: nowrap;
        font-feature-settings: 'liga'; vertical-align: -.15em; line-height: 1; }
.seal .icon { color: #35d07f; }
.seal.broken .icon { color: #ff2d3d; }
.icon.good { color: #35d07f; }
.icon.bad { color: #ff5a67; }
.stApp h3 span[role="img"] { color: #ff2d3d; }
.stTabs [data-testid="stTab"] span[role="img"] { font-size: 1.2em; }
.seal small { color: #a5acb8; }
.bar { display: flex; align-items: center; gap: 12px; margin: 7px 0; }
.bar .of { width: 130px; }
.bar .line { flex: 1; height: 14px; background: #2b2f37; border-radius: 7px; overflow: hidden; }
.bar .line div { height: 100%; border-radius: 7px; }
.bar b { width: 48px; text-align: right; }
.group { flex: 1 1 560px; }
.group .head { display: flex; align-items: center; gap: 10px; font-weight: 700; font-size: 1.15rem;
  margin: 8px 0 10px; }
.group .cards { display: grid; grid-template-columns: repeat(auto-fill, minmax(max(270px, 40%), 1fr)); }
.group .small { max-width: none; }
@media (min-width: 1100px) { .group { max-width: calc(50% - 9px); }
  .group.wide { flex-basis: 100%; max-width: none; }
  .group.wide .cards { grid-template-columns: repeat(4, 1fr); } }
.small { flex: 1 1 270px; max-width: 420px; background: #1f2228; border: 1px solid #3a3f4a;
         border-radius: 12px; padding: 14px 18px; }
.small { border-color: var(--team); transition: box-shadow .2s;
  box-shadow: 0 0 14px color-mix(in srgb, var(--team) 30%, transparent); }
.small:hover { box-shadow: 0 0 26px color-mix(in srgb, var(--team) 60%, transparent); }
.small .who { display: flex; align-items: center; gap: 10px; font-weight: 700; font-size: 1.08rem; }
.small .what { color: #a5acb8; font-size: .9rem; margin: 4px 0 10px; }
.small[data-go] { cursor: pointer; }
.small[data-go] .who::after { content: "\\203A"; color: #7d8593; margin-left: auto; font-size: 1.3em;
  line-height: 1; }
.small[data-go]:hover .who::after, .small[data-go]:focus-visible .who { color: #ff5a67; }
.small .what .number { font-family: 'Racing Sans One', 'Chakra Petch', sans-serif; color: #fafafa;
  font-size: 2rem; line-height: 1.1; margin-right: 12px; vertical-align: middle; }
.small .what .one { display: flex; margin: 3px 0; }
.small .also { min-height: 1.5em; font-size: .82rem; color: #7d8593; white-space: nowrap;
  overflow: hidden; text-overflow: ellipsis; }
.cards.even { display: grid; grid-template-columns: repeat(auto-fill, minmax(270px, 1fr)); }
.cards.even .small { max-width: none; }
.small .four { display: flex; justify-content: space-between; }
.small .four span { color: #a5acb8; font-size: .8rem; }
.small .four b { display: block; color: #fafafa; font-size: 1.2rem; }
.scroll { overflow-x: auto; }
.list { width: 100%; border-collapse: collapse; font-size: .98rem; }
.list th { color: #a5acb8; font-weight: 600; text-align: left; padding: 8px 12px;
           border-bottom: 1px solid #4a505c; white-space: nowrap; }
.list td { padding: 8px 12px; border-bottom: 1px solid #2b2f37; white-space: nowrap; }
.list tr:last-child td { border-bottom: none; }
.list tbody tr:hover { background: #23262d; }
.list .right { text-align: right; font-variant-numeric: tabular-nums; }
.list tr.best td { background: rgba(255,45,61,.09); }
.list tr.soft td { color: #7d8593; }
.list .up { color: #35d07f; }
.list .down { color: #ff5a67; }
.list small { color: #a5acb8; }
.list .several { display: flex; flex-wrap: wrap; gap: 4px 20px; }
.list .go { background: none; border: none; padding: 0; margin: 0; color: inherit; font: inherit;
  cursor: pointer; display: inline-flex; align-items: center; vertical-align: middle; }
.list .go::after { content: "\\203A"; color: #7d8593; margin-left: 8px; font-size: 1.25em;
  line-height: 1; }
.list .go:hover, .list .go:focus-visible, .list .go:hover::after { color: #ff5a67; }
.one { display: inline-flex; align-items: center; gap: 9px; vertical-align: middle; }
.pill { display: inline-block; padding: 1px 10px; border-radius: 999px; background: #3a1016;
        box-shadow: inset 0 0 0 1px #ff2d3d; font-size: .8rem; }
.st-key-track_facts [data-testid="stMetricValue"] { font-size: 1.5rem; }   /* five in a row */
</style>"""


def chequered_flag(columns: int = 16, rows: int = 5, size: int = 44) -> str:
    """A waving chequered flag. It fades away to the left, so the title stays easy to read."""
    def wave(column: int) -> float:
        return 16 * math.sin(column * 0.75) + 24

    squares = []
    for column in range(columns):
        left, right = column * size, (column + 1) * size
        for row in range(rows):
            one, two = wave(column) + row * size, wave(column + 1) + row * size
            colour = SILVER if (column + row) % 2 == 0 else "#2b2f37"
            squares.append(f'<path d="M{left} {one:.0f} L{right} {two:.0f} V{two + size:.0f} '
                           f'L{left} {one + size:.0f} Z" fill="{colour}" '
                           f'opacity="{0.5 * ((column + 1) / columns) ** 1.5:.2f}"/>')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {columns * size} '
            f'{rows * size + 48}">{"".join(squares)}</svg>')


def behind_the_title(drawing: str) -> str:
    """Put a drawing behind the box with the key "top". On a phone it gets smaller and softer."""
    source = f'url("data:image/svg+xml,{quote(drawing)}")'
    return f"""<style>
.st-key-top {{ position: relative; min-height: 190px; justify-content: center; gap: .2rem; }}
.st-key-top::before {{ content: ""; position: absolute; inset: 0;
                       background: {source} no-repeat right center / contain; }}
.st-key-top > * {{ position: relative; }}
@media (max-width: 800px) {{ .st-key-top::before {{ opacity: .45; }} }}
</style>"""


def icon(name: str, kind: str = "") -> str:
    """A one-colour icon in our own HTML. In normal Streamlit text, write :material/name: instead.
    The names: fonts.google.com/icons. The font comes with Streamlit."""
    return f'<span class="icon {kind}" aria-hidden="true">{name}</span>'


def card(name: str, what: str, rows: dict[str, str], colour: str, meter: float | None = None,
         badges: str = "") -> str:
    """One glowing card. meter = a chance from 0 to 1, drawn as a small bar.
    badges = ready-made HTML from badges.py."""
    lines = "".join(f'<div class="row"><span>{escape(label)}</span><b>{escape(value)}</b></div>'
                    for label, value in rows.items())
    bar = ""
    if meter is not None:
        fill = RED if colour == "red" else SILVER
        bar = (f'<div class="meter"><div style="width:{100 * meter:.0f}%;background:{fill}">'
               "</div></div>")
    return (f'<div class="card {colour}"><div class="who">{badges}'
            f'<div class="name">{escape(name)}</div></div>'
            f'<div class="what">{escape(what)}</div>{bar}{lines}</div>')


def small_card(name: str, what: str, numbers: dict[str, str], colour: str, badges: str, go: str = ""
               ) -> str:
    """A card for a long list: a name and a few numbers, with a border that glows in the team colour.

    what = ready-made HTML. go = where a click on the card goes, see go_button."""
    parts = "".join(f"<span>{escape(label)}<b>{escape(value)}</b></span>"
                    for label, value in numbers.items())
    click = f' role="button" tabindex="0" data-go="{escape(go)}"' if go else ""
    return (f'<div class="small" style="--team:{colour}"{click}><div class="who">{badges}'
            f'<span>{escape(name)}</span></div><div class="what">{what}</div>'
            f'<div class="four">{parts}</div></div>')


def car_number(number) -> str:
    """The number of a driver, big and in the racing font of the page title."""
    return f'<span class="number" title="Car number">{escape(str(number))}</span>'


def group(badge: str, name: str, cards: list[str], wide: bool = False) -> str:
    """Cards that belong together, such as two teammates, under one name. wide = the whole page."""
    return (f'<div class="group{" wide" if wide else ""}"><div class="head">{badge}<span>{escape(name)}</span></div>'
            f'<div class="cards">{"".join(cards)}</div></div>')


def radio(says: list[str]) -> str:
    """The messages of the engineer, like the team radio on television."""
    lines = "".join(f'<div class="say">“{escape(text)}”</div>' for text in says)
    return ('<div class="card silver"><div class="name">' + icon("radio") + ' Team radio</div>'
            f'<div class="what">Your engineer (simulated)</div>{lines}</div>')


def cards(*parts: str, even: bool = False) -> str:
    """even = every card gets the same width, also in the last row."""
    return f'<div class="cards{" even" if even else ""}">{"".join(parts)}</div>'


def one(picture: str, name: str, small: str = "") -> str:
    """A small picture with a name next to it. picture = ready-made HTML."""
    more = f" <small>{escape(small)}</small>" if small else ""
    return f'<span class="one">{picture}<span>{escape(name)}{more}</span></span>'


def table(heads: list[str], rows: list[list[str]], right: tuple[str, ...] = (),
          kinds: list[str] | None = None) -> str:
    """A table in our own HTML, because a normal table cannot show flags or badges next to a name.

    The cells are ready-made HTML, so escape every name first. right = the columns with numbers.
    kinds = one word per row: "best" is a red row, "soft" a grey one, "" a normal one."""
    side = [' class="right"' if head in right else "" for head in heads]
    top = "".join(f"<th{css}>{escape(head)}</th>" for head, css in zip(heads, side, strict=True))
    lines = []
    for row, kind in zip(rows, kinds or [""] * len(rows), strict=True):
        cells = "".join(f"<td{css}>{cell}</td>" for cell, css in zip(row, side, strict=True))
        lines.append(f'<tr class="{kind}">{cells}</tr>')
    return (f'<div class="scroll"><table class="list"><thead><tr>{top}</tr></thead>'
            f'<tbody>{"".join(lines)}</tbody></table></div>')


# Our own HTML with things to click. Streamlit's HTML cannot tell Python what was clicked; this can.
# Every button says where to go, such as "drivers:hamilton". The browser opens the right tab and
# scrolls there, and the page gets the words and fills in the boxes.
CLICKS = """
const PLACES = {
  race: ["Results", ".st-key-results_season"],
  drivers: ["Drivers", ".st-key-profile_drivers"],
  teams: ["Teams", ".st-key-profile_teams"],
  track: ["Track history", ".st-key-history_track"],
};
export default function({ data, parentElement, setTriggerValue }) {
  const box = parentElement.querySelector(".clicks");
  if (box.innerHTML !== data.html) box.innerHTML = data.html;
  const go = (event) => {
    const button = event.target.closest("[data-go]");
    if (!button) return;
    event.preventDefault();
    const [tab, place] = PLACES[button.dataset.go.split(":")[0]];
    const tabs = [...document.querySelectorAll('[role="tab"]')];
    const wanted = tabs.filter((one) => one.textContent.trim().endsWith(tab)).pop();
    if (wanted && wanted.getAttribute("aria-selected") !== "true") wanted.click();
    setTriggerValue("go", button.dataset.go);
    setTimeout(() => document.querySelector(place)?.scrollIntoView({ block: "center" }), 150);
  };
  box.onclick = go;
  box.onkeydown = (event) => {
    if (event.key === "Enter" || event.key === " ") go(event);
  };
}
"""


def go_button(where: str, cell: str) -> str:
    """A cell that you can click. where = "race:2026:5", "drivers:hamilton", "teams:haas" or "track:spa"."""
    return f'<button class="go" data-go="{escape(where)}">{cell}</button>'


def car(colour: str, name: str, path: str, move: str) -> str:
    """A small car from above that drives along a path. move = the name of its animation."""
    drive = f"offset-path:path('{path}');animation:{move} 12s linear infinite"
    return f"""<g style="{drive}">
      <rect x="-17" y="-8" width="5" height="16" rx="1" fill="{colour}"/>
      <rect x="-14" y="-3.5" width="32" height="7" rx="3" fill="{colour}"/>
      <rect x="15" y="-8" width="4" height="16" rx="1" fill="{colour}"/>
      <rect x="-12" y="-9" width="8" height="4" rx="1" fill="#111"/>
      <rect x="-12" y="5" width="8" height="4" rx="1" fill="#111"/>
      <rect x="6" y="-8.5" width="7" height="4" rx="1" fill="#111"/>
      <rect x="6" y="4.5" width="7" height="4" rx="1" fill="#111"/>
      <circle cx="1" cy="0" r="3" fill="#111"/>
      <text x="0" y="-15" text-anchor="middle" fill="{colour}" font-size="13"
            font-weight="700">{escape(name)}</text></g>"""


def frames(name: str, places: list[tuple[int, float]]) -> str:
    """An animation: at this percent of the time, the car is at this percent of its path.
    Before the first and after the last moment the car is invisible."""
    begin, end = places[0][0], places[-1][0]
    steps = "".join(f"{time}% {{ offset-distance: {place}%; opacity: 1; }}"
                    for time, place in places)
    hidden = "opacity: 0;"
    before = f"0%, {begin - 0.1}% {{ {hidden} }}" if begin > 0 else ""
    after = f"{end + 0.1}%, 100% {{ {hidden} }}" if end < 100 else ""
    return f"@keyframes {name} {{ {before}{steps}{after} }}"


def duel_picture(move: str, gap_after: float, laps_between: int) -> str:
    """Two moments on the same piece of track. First one car stops and the other drives on.
    Some laps later the other car stops. The end shows who is most likely in front."""
    track = "M 0 150 C 250 150 300 105 500 105 S 780 150 1000 150"
    pits = ("M 0 150 C 90 150 130 150 190 148 C 250 146 255 52 330 50 L 640 50 "
            "C 720 50 730 125 800 135 C 860 145 920 150 1000 150")
    you, rival = (RED, "YOU"), (SILVER, "RIVAL")
    first, second = (you, rival) if move == "undercut" else (rival, you)
    # in the first moment the rival is always the car in front
    ahead, behind = 9, 1
    begin_first, begin_second = (behind, ahead) if move == "undercut" else (ahead, behind)
    first_in_front = (gap_after < 0) == (move == "undercut")
    end_first, end_second = (98, 90) if first_in_front else (88, 97)
    later = "1 LAP LATER" if laps_between == 1 else f"{laps_between} LAPS LATER"
    says = {"YOU": "YOU STOP", "RIVAL": "THE RIVAL STOPS"}
    drives = [
        frames("pit1", [(0, begin_first), (15, 48), (23, 48), (42, 100)]),
        frames("road1", [(0, begin_second), (24, 100)]),
        frames("pit2", [(48, 0), (62, 48), (70, 48), (86, end_second), (100, end_second + 1)]),
        frames("road2", [(64, 0), (86, end_first), (100, end_first + 1)]),
        "@keyframes text1 { 0%, 44% { opacity: 1; } 46%, 100% { opacity: 0; } }",
        "@keyframes text2 { 0%, 46% { opacity: 0; } 48%, 100% { opacity: 1; } }"]
    words = 'x="20" y="28" fill="#fafafa" font-size="17" font-weight="700"'
    # The drawing has its own small page, so it must load the font of our headings itself.
    # overflow: hidden = never a scroll bar next to the drawing.
    return f"""<style>
    @import url('https://fonts.googleapis.com/css2?family=Chakra+Petch:wght@600;700&display=swap');
    html, body {{ margin: 0; overflow: hidden; background: transparent;
                  font-family: 'Chakra Petch', sans-serif; font-weight: 600; }}
    {"".join(drives)}</style>
    <svg viewBox="0 0 1000 200" width="100%" role="img"
         aria-label="Two cars: {escape(move)}" style="display:block">
      <path d="{track}" fill="none" stroke="#2b2f37" stroke-width="54"/>
      <path d="{track}" fill="none" stroke="{SILVER}" stroke-width="2" opacity=".5"
            stroke-dasharray="14 12"/>
      <path d="{pits}" fill="none" stroke="#2b2f37" stroke-width="30"/>
      <path d="{pits}" fill="none" stroke="{RED}" stroke-width="3"
            style="filter:drop-shadow(0 0 6px {RED})"/>
      <rect x="395" y="34" width="180" height="32" rx="4" fill="none" stroke="{RED}"/>
      <text x="395" y="24" fill="#a5acb8" font-size="13">PIT BOX</text>
      <text {words} style="animation:text1 12s linear infinite">{says[first[1]]} FIRST</text>
      <text {words} style="animation:text2 12s linear infinite">{later}: {says[second[1]]}</text>
      {car(*first, pits, "pit1")}{car(*second, track, "road1")}
      {car(*second, pits, "pit2")}{car(*first, track, "road2")}
    </svg>"""


def name_axis(table: pd.DataFrame, order: list[str]) -> alt.Y:
    """The names on the left of a chart. With a column badge there is room for a small picture."""
    room = alt.Undefined if "badge" not in table else 30
    return alt.Y("name:N", sort=order, title=None,
                 axis=alt.Axis(labelLimit=200, labelPadding=room))


def name_badges(table: pd.DataFrame, names: alt.Y) -> list[alt.Chart]:
    """One layer with the badges between the names and the chart (none without a column badge)."""
    if "badge" not in table:
        return []
    return [alt.Chart(table).mark_image(width=20, height=20).encode(
        x=alt.value(-16), y=names, url="badge:N", tooltip=alt.value(None))]


def draw_chances(curve: pd.DataFrame, gap: float) -> alt.LayerChart:
    """The chance of both moves for every gap, with a line at the gap of now."""
    table = curve.assign(percent=curve["chance"] * 100)
    colour = alt.Color("move:N", title=None, legend=alt.Legend(orient="top"),
                       scale=alt.Scale(domain=["undercut", "overcut"], range=[RED, SILVER]))
    lines = alt.Chart(table).mark_line(strokeWidth=3).encode(
        x=alt.X("gap:Q", title="Gap to the car in front (seconds)"),
        y=alt.Y("percent:Q", title="Chance to be in front (%)",
                scale=alt.Scale(domain=[0, 100])),
        color=colour, tooltip=["move", "gap", alt.Tooltip("percent:Q", format=".0f")])
    now = alt.Chart(pd.DataFrame({"gap": [gap], "text": ["your gap"]})).encode(x="gap:Q")
    rule = now.mark_rule(color="#fafafa", strokeDash=[4, 4])
    text = now.mark_text(color="#fafafa", align="left", dx=6, y=10).encode(text="text:N")
    return (lines + rule + text).properties(height=300)
