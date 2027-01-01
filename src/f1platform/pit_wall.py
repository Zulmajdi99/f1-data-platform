"""The thinking behind the browser page. The page itself is app/pit_wall_page.py and only draws.

Keeping the two apart means that we can test the thinking without a browser.
"""
import altair as alt
import numpy as np
import pandas as pd

from f1platform.laps import DRY
from f1platform.luck import Luck, make_plan
from f1platform.strategy import HIDDEN_WEAR, Circuit, all_strategies, stint_seconds

TYRE_COLOURS = {"SOFT": "#e5484d", "MEDIUM": "#f2c230", "HARD": "#d9d9d9"}
BLUE = "#4c9be8"


# The id of a track -> its proper name, short. A new track gets its id with capital letters.
TRACKS = {
    "albert_park": "Albert Park", "americas": "Circuit of the Americas",
    "bahrain": "Sakhir", "baku": "Baku City Circuit", "catalunya": "Barcelona-Catalunya",
    "hungaroring": "Hungaroring", "imola": "Imola", "interlagos": "Interlagos",
    "istanbul": "Istanbul Park", "jeddah": "Jeddah Corniche", "losail": "Lusail",
    "madring": "Madring", "marina_bay": "Marina Bay", "miami": "Miami Autodrome",
    "monaco": "Circuit de Monaco", "monza": "Monza", "portimao": "Portimão",
    "red_bull_ring": "Red Bull Ring", "ricard": "Paul Ricard",
    "rodriguez": "Hermanos Rodríguez", "sepang": "Sepang", "shanghai": "Shanghai",
    "silverstone": "Silverstone", "sochi": "Sochi Autodrom", "spa": "Spa-Francorchamps",
    "suzuka": "Suzuka", "vegas": "Las Vegas Strip", "villeneuve": "Gilles Villeneuve",
    "yas_marina": "Yas Marina", "zandvoort": "Zandvoort"}


# New tracks of 2026. The strategy tabs learn from 2021 to 2025, so they do not know them.
# The id -> the name, and the laps in the race.
NEW_RACES = {"madring": ("Spanish Grand Prix", 57),
             "sepang": ("Bahrain Grand Prix in Malaysia", 56)}


def track_name(circuit_id: str) -> str:
    return TRACKS.get(circuit_id, circuit_id.replace("_", " ").title())


def circuit_names(laps: pd.DataFrame) -> dict[str, str]:
    """{"monza": "Italian Grand Prix (Monza)"}, sorted by name, with the newest name."""
    newest = laps.sort_values(["season", "round"]).groupby("circuit_id")["race_name"].last()
    return {circuit: f"{name} ({track_name(circuit)})" for circuit, name in newest.sort_values().items()}


def add_new_races(names: dict[str, str]) -> dict[str, str]:
    """The same list with the new tracks, still sorted by name."""
    new = {circuit: f"{name} ({track_name(circuit)})" for circuit, (name, _) in NEW_RACES.items()}
    return dict(sorted((new | names).items(), key=lambda one: one[1]))


def check_plan(circuit: Circuit, tyres: list[str], stop_laps: list[int]) -> str | None:
    """Is this plan allowed? Returns the problem in words, or None when all is fine."""
    if len(set(tyres)) < 2:
        return "The rules ask for at least two different tyres in a dry race."
    laps = [0, *stop_laps, circuit.race_laps]
    lengths = np.diff(laps)
    if (lengths < 1).any():
        return "Every stop must come after the one before."
    for tyre, length in zip(tyres, lengths, strict=True):
        longest = int(circuit.tyres.loc[tyre, "longest"] * circuit.race_laps)
        if length > longest:
            return f"{length} laps on {tyre} is too long. Teams almost never drive more than {longest}."
    return None


def plan_seconds(circuit: Circuit, tyres: list[str], stop_laps: list[int]) -> float:
    """The seconds that this plan loses in a calm race: tyres and stops together."""
    everything = Circuit(circuit.race_laps, circuit.stop_cost, circuit.wear, circuit.tyres, DRY)
    lost = stint_seconds(everything, HIDDEN_WEAR)
    lengths = np.diff([0, *stop_laps, circuit.race_laps])
    return float(sum(lost[tyre][length] for tyre, length in zip(tyres, lengths, strict=True))
                 + len(stop_laps) * circuit.stop_cost)


def against_the_computer(circuit: Circuit, tyres: list[str], stop_laps: list[int]) -> float:
    """How many seconds slower is this plan than the best plan of the computer?"""
    best = all_strategies(circuit).iloc[0]
    return (plan_seconds(circuit, tyres, stop_laps)
            - plan_seconds(circuit, best["tyres"].split(" - "), best["stop_laps"]))


def radio_call(circuit: Circuit, luck: Luck, tyres: list[str], lap: int, safety_car: bool
               ) -> tuple[str, float]:
    """You are still on your first tyres. Returns the call and the seconds that you win by
    stopping now: "box", "stay out", or "too early" when the next tyres cannot reach the finish."""
    plan = make_plan(circuit, tyres)
    now, wait = plan.now[0][0, lap], plan.wait[0][0, lap]
    if not np.isfinite(now):
        return ("too early" if np.isfinite(wait) else "too late"), 0.0
    if not np.isfinite(wait):
        return "last chance", 0.0
    win = float(wait - now + (luck.saved if safety_car else 0.0))
    return ("box" if win >= 0 else "stay out"), win


# ---------- Pictures ----------


def stints(plans: pd.DataFrame, race_laps: int) -> pd.DataFrame:
    """One row per stint, ready to draw. Needs the columns name, tyres and stop_laps."""
    rows = []
    for plan in plans.itertuples():
        edges = [0, *plan.stop_laps, race_laps]
        for number, tyre in enumerate(plan.tyres.split(" - ")):
            first, last = edges[number], edges[number + 1]
            rows.append({"name": plan.name, "stint": number + 1, "tyre": tyre, "from": first,
                         "to": last, "laps": last - first, "text": f"{tyre[0]} {last - first}",
                         "middle": (first + last) / 2})
    return pd.DataFrame(rows)


def draw_stints(table: pd.DataFrame, race_laps: int) -> alt.LayerChart:
    """Coloured bars, as on television. The letter and the number of laps are on every bar."""
    order = list(dict.fromkeys(table["name"]))
    base = alt.Chart(table).encode(
        y=alt.Y("name:N", sort=order, title=None, axis=alt.Axis(labelLimit=260)))
    bars = base.mark_bar(size=24, cornerRadius=4, stroke="#0e1117", strokeWidth=2).encode(
        x=alt.X("from:Q", title="Lap", scale=alt.Scale(domain=[0, race_laps], nice=False)),
        x2="to:Q",
        color=alt.Color("tyre:N", title="Tyre", legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=DRY, range=list(TYRE_COLOURS.values()))),
        tooltip=["tyre", "from", "to", "laps"])
    text = base.mark_text(color="#111111", fontWeight="bold").encode(x="middle:Q", text="text:N")
    return (bars + text).properties(height=36 * len(order) + 130)


def draw_wins(wins: pd.Series) -> alt.LayerChart:
    """How many of 100 races does every strategy win?"""
    table = wins.rename("wins").rename_axis("strategy").reset_index()
    table["text"] = table["wins"].map("{:.0f}%".format)
    base = alt.Chart(table).encode(
        y=alt.Y("strategy:N", sort=None, title=None, axis=alt.Axis(labelLimit=260)),
        x=alt.X("wins:Q", title="Wins in 100 races", scale=alt.Scale(domain=[0, 100])),
        tooltip=["strategy", alt.Tooltip("wins:Q", format=".1f")])
    return (base.mark_bar(size=20, color=BLUE, cornerRadiusEnd=4)
            + base.mark_text(align="left", dx=6, color="#fafafa").encode(text="text:N")
            ).properties(height=38 * len(table) + 50)
