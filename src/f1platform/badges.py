"""Our own badges: a round one for a driver and a shield for a team.

No official logos and no photos. Every badge is a tiny picture (SVG) that we draw with code: three
letters and a colour that reminds you of the team. So the page can be public.
"""
from html import escape
from urllib.parse import quote

import pandas as pd

from f1platform.driver_car import driver_name, team_name

# id -> (letters, colour). Our own colours, not the official ones.
TEAMS = {
    "mercedes": ("MER", "#27d0b8"), "ferrari": ("FER", "#e0202f"), "mclaren": ("MCL", "#ff8a1f"),
    "red_bull": ("RBR", "#3b62c9"), "rb": ("RB", "#8aa4ff"), "alpine": ("ALP", "#ff6fb5"),
    "audi": ("AUD", "#8d95a1"), "haas": ("HAA", "#e4e7ec"), "williams": ("WIL", "#2aa4f4"),
    "aston_martin": ("AST", "#1f8f6d"), "cadillac": ("CAD", "#d8b45a"),
    "alfa": ("ALF", "#a51d36"), "sauber": ("SAU", "#45d645"), "alphatauri": ("ALT", "#5a7fa8"),
    # teams of the past, for the history of a track
    "renault": ("REN", "#f5d02a"), "brawn": ("BRA", "#c6e84a"), "jordan": ("JOR", "#e9c21d"),
    "benetton": ("BEN", "#3fa7c9"), "team_lotus": ("LOT", "#b08d3c"), "lotus_f1": ("LOT", "#b08d3c"),
    "toro_rosso": ("STR", "#3a55a5"), "force_india": ("FOR", "#f39a4a"),
    "racing_point": ("RAC", "#f0a3c8"), "bmw_sauber": ("BMW", "#5b87c5"), "toyota": ("TOY", "#d8434e"),
    "hrt": ("HRT", "#b9a98a"), "virgin": ("VIR", "#c43c46"), "marussia": ("MAR", "#d0553c"),
    "manor": ("MAN", "#4b7fd1"), "caterham": ("CAT", "#2f9a55"), "lotus_racing": ("LOT", "#4c8f4a"),
    "honda": ("HON", "#d9dde3"), "brabham": ("BRB", "#5f9e86"), "tyrrell": ("TYR", "#4a63b8"),
    "ligier": ("LIG", "#4f86e0"), "maserati": ("MAS", "#a8324a"), "brm": ("BRM", "#5d7f5f"),
    # teams of 1950 to 2009. A team with the engine in its name gets the badge of the first part
    "lotus": ("LOT", "#3d8a58"), "cooper": ("COO", "#3f7f5e"), "vanwall": ("VAN", "#2f6b4f"),
    "minardi": ("MIN", "#c9ccd2"), "arrows": ("ARR", "#f08a2c"), "march": ("MCH", "#e2603f"),
    "surtees": ("SUR", "#5f8fd6"), "larrousse": ("LAR", "#4f6fd0"), "bar": ("BAR", "#d8d2c4"),
    "shadow": ("SHA", "#6f7480"), "footwork": ("FOO", "#dfe3e8"), "osella": ("OSE", "#5a78c8"),
    "jaguar": ("JAG", "#1f7a55"), "prost": ("PRO", "#3a5fd0"), "lola": ("LOL", "#c94f5d"),
    "dallara": ("DAL", "#d23b3b"), "ats": ("ATS", "#d9b43a"), "fittipaldi": ("FIT", "#e6c62e"),
    "ensign": ("ENS", "#b9483f"), "gordini": ("GOR", "#4d84d8"), "stewart": ("STE", "#e8ebf0"),
    "toleman": ("TOL", "#7a9be0"), "zakspeed": ("ZAK", "#d4483a"), "lago": ("TAL", "#6fa0e0"),
    "porsche": ("POR", "#c3c7ce"), "hesketh": ("HES", "#eceff3"), "wolf": ("WOL", "#b99a4a"),
    "matra": ("MAT", "#3f74d6"), "kurtis_kraft": ("KUR", "#b87a4a"), "eagle": ("EAG", "#3c63a8"),
    "leyton": ("LEY", "#58c9c0"), "penske": ("PEN", "#d65a4f"), "super_aguri": ("AGU", "#d94a4a"),
    "spyker": ("SPY", "#f07a2a"), "spyker_mf1": ("SPY", "#f07a2a"), "mf1": ("MF1", "#b8bcc4")}
NO_TEAM = "#8b93a0"
FIRST_CHAR = 0xF0000            # a letter that no language uses: the first badge in fonts/team_badges.woff
LETTERS = {"de_vries": "DEV", "mick_schumacher": "MSC"}     # the others: first 3 of the last name


def letters(driver_id: str) -> str:
    return LETTERS.get(driver_id, driver_id.split("_")[-1][:3].upper())


def known(team: str | None) -> str:
    """The id that has a badge: "cooper-climax" (chassis-engine) uses the badge of "cooper"."""
    team = team or ""
    return team if team in TEAMS else team.split("-")[0]


def colour(team: str | None) -> str:
    return TEAMS.get(known(team), ("", NO_TEAM))[1]


def ink(background: str) -> str:
    """Black letters on a light colour, white letters on a dark one."""
    red, green, blue = (int(background[start:start + 2], 16) for start in (1, 3, 5))
    return "#0a0b0e" if 0.299 * red + 0.587 * green + 0.114 * blue > 130 else "#ffffff"


def picture(shape: str, text: str, fill: str) -> str:
    """A small SVG as one line of text, so it works in HTML and inside a table."""
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" width="64" height="64">'
           f'{shape}<text x="32" y="38.5" text-anchor="middle" font-family="Arial, sans-serif" '
           f'font-size="18" font-weight="700" fill="{fill}">{escape(text)}</text></svg>')
    return "data:image/svg+xml," + quote(svg)


def driver_badge(driver_id: str, team: str | None = None) -> str:
    """A round badge: dark inside, and a ring in the colour of the team."""
    ring = (f'<circle cx="32" cy="32" r="28" fill="#17191f" stroke="{colour(team)}" '
            'stroke-width="6"/>')
    return picture(ring, letters(driver_id), "#ffffff")


def team_badge(constructor_id: str) -> str:
    """A shield in the colour of the team."""
    text, background = TEAMS.get(known(constructor_id), (constructor_id[:3].upper(), NO_TEAM))
    shield = (f'<path d="M6 7 H58 V35 C58 48 46 56 32 61 C18 56 6 48 6 35 Z" '
              f'fill="{background}"/>')
    return picture(shield, text, ink(background))


def with_badge(team: str) -> str:
    """The name of a team with its badge, for a select box. A select box only shows text, so the badge
    is a letter of our own small font, in the order of TEAMS. A new team needs a new font."""
    if known(team) not in TEAMS:
        return team_name(team)
    return f"{chr(FIRST_CHAR + list(TEAMS).index(known(team)))} {team_name(team)}"


def badge(name: str, who: str, teams: dict[str, str] | None = None) -> str:
    """The badge of a driver or of a team. teams = the team of every driver."""
    return driver_badge(name, (teams or {}).get(name)) if who == "drivers" else team_badge(name)


def teams_of(points: pd.DataFrame) -> dict[str, str]:
    """The newest team of every driver. points = a table of ONE season."""
    return points.sort_values("round").set_index("driver_id")["constructor_id"].to_dict()


def put_first(shown: pd.DataFrame, names, who: str, teams: dict[str, str] | None = None
              ) -> pd.DataFrame:
    """A table with the badges in the first column. names = the id of every row."""
    shown.insert(0, "Badge", [badge(name, who, teams) for name in names])
    return shown


def mark(right: bool) -> str:
    """A green circle with a tick, or a red one with a cross, for a table."""
    fill, line = ("#35d07f", "M20 33 L29 42 L45 24") if right else (
        "#ff5a67", "M22 22 L42 42 M42 22 L22 42")
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" width="64" height="64">'
           f'<circle cx="32" cy="32" r="26" fill="none" stroke="{fill}" stroke-width="5"/>'
           f'<path d="{line}" fill="none" stroke="{fill}" stroke-width="6" '
           'stroke-linecap="round" stroke-linejoin="round"/></svg>')
    return "data:image/svg+xml," + quote(svg)


def image(source: str, name: str, size: int = 44) -> str:
    """One badge as HTML."""
    return (f'<img src="{source}" alt="{escape(name)}" title="{escape(name)}" '
            f'width="{size}" height="{size}">')


def driver_image(driver_id: str, team: str | None = None, size: int = 44) -> str:
    return image(driver_badge(driver_id, team), driver_name(driver_id), size)


def team_image(constructor_id: str, size: int = 44) -> str:
    return image(team_badge(constructor_id), team_name(constructor_id), size)
