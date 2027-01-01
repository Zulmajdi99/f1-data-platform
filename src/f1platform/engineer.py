"""The engineer's corner of the page: pit windows, tyre charts, tracks that eat tyres and radio."""
from dataclasses import replace

import altair as alt
import numpy as np
import pandas as pd

from f1platform.laps import DRY
from f1platform.look import RED, SILVER
from f1platform.luck import Luck
from f1platform.pit_wall import TYRE_COLOURS, check_plan, plan_seconds, radio_call
from f1platform.replay import old_races, real_plans
from f1platform.strategy import Circuit, Knowledge, all_strategies, learn
from f1platform.tyre_wear import blend

WINDOW = 2.0            # seconds: a stop that costs less than this is still a good stop

# ---------- The pit window ----------


def pit_windows(circuit: Circuit, tyres: list[str], stop_laps: list[int]) -> list[tuple[int, int]]:
    """For every stop: the first and the last lap that lose less than 2 seconds.
    We move one stop at a time, and keep the other stops where they are."""
    best = plan_seconds(circuit, tyres, stop_laps)
    windows = []
    for number, planned in enumerate(stop_laps):
        good = []
        for lap in range(1, circuit.race_laps):
            moved = [*stop_laps[:number], lap, *stop_laps[number + 1:]]
            if (check_plan(circuit, tyres, moved) is None
                    and plan_seconds(circuit, tyres, moved) - best < WINDOW):
                good.append(lap)
        windows.append((min(good), max(good)) if good else (planned, planned))
    return windows


def check_windows(laps: pd.DataFrame, seasons=(2022, 2023, 2024, 2025)) -> pd.DataFrame:
    """Did the real drivers stop inside our window? Only drivers with one stop and the tyres of
    our best one-stop plan. by_luck = the chance to hit the window with a random lap."""
    plans = real_plans(laps)
    races = old_races(laps, plans)
    rows = []
    for season in seasons:
        known = learn(laps[laps["season"] < season])
        for race in races[races["season"] == season].itertuples():
            circuit = known.circuit(race.circuit_id, race.race_laps)
            table = all_strategies(circuit)
            one = table[table["stops"] == 1]
            if one.empty:
                continue
            tyres = one.iloc[0]["tyres"].split(" - ")
            first, last = pit_windows(circuit, tyres, one.iloc[0]["stop_laps"])[0]
            here = plans[(plans["season"] == season) & (plans["round"] == race.round)]
            for plan in here.itertuples():
                if plan.tyres == tyres:
                    rows.append({"season": season, "round": race.round,
                                 "race_name": race.race_name, "driver_id": plan.driver_id,
                                 "first": first, "last": last, "stop": plan.stop_laps[0],
                                 "by_luck": (last - first + 1) / (race.race_laps - 1)})
    table = pd.DataFrame(rows)
    table["inside"] = table["stop"].between(table["first"], table["last"])
    table["laps_early"] = (table["first"] - table["stop"]).clip(lower=0)
    table["laps_late"] = (table["stop"] - table["last"]).clip(lower=0)
    return table


# ---------- What if ----------


def other_length(circuit: Circuit, race_laps: int) -> Circuit:
    """The same track with more or fewer laps. The tyres still last the same number of laps."""
    tyres = circuit.tyres.assign(
        longest=(circuit.tyres["longest"] * circuit.race_laps / race_laps).clip(upper=1))
    return replace(circuit, race_laps=race_laps, tyres=tyres)


def start_on(table: pd.DataFrame, race_laps: int, tyre: str) -> pd.DataFrame:
    """Only the strategies with this tyre, and now it is the first one. Every tyre keeps its
    number of laps, so in a calm race the strategy stays as fast as it was."""
    rows = []
    for plan in table.itertuples():
        tyres = plan.tyres.split(" - ")
        if tyre not in tyres:
            continue
        lengths = np.diff([0, *plan.stop_laps, race_laps]).tolist()
        first = tyres.index(tyre)
        order = [first, *(number for number in range(len(tyres)) if number != first)]
        rows.append({"tyres": " - ".join(tyres[number] for number in order), "stops": plan.stops,
                     "stop_laps": np.cumsum([lengths[number] for number in order])[:-1].tolist(),
                     "slower_by": plan.slower_by})
    return pd.DataFrame(rows, columns=["tyres", "stops", "stop_laps", "slower_by"])


# ---------- Tyres and tracks ----------


def tyre_curves(circuit: Circuit) -> pd.DataFrame:
    """Seconds per lap slower than a new MEDIUM, for every age that teams really drive."""
    parts = []
    for tyre in DRY:
        start, wear, longest = circuit.tyres.loc[tyre, ["start", "wear", "longest"]]
        age = np.arange(int(longest * circuit.race_laps) + 1)
        parts.append(pd.DataFrame({"tyre": tyre, "age": age,
                                   "slower": start + circuit.wear * wear * age}))
    return pd.concat(parts, ignore_index=True)


def faster_until(circuit: Circuit, soft: str, hard: str) -> int | None:
    """Until which age is the softer tyre faster than the harder one of the same age?"""
    tyres = circuit.tyres
    faster_new = tyres.loc[hard, "start"] - tyres.loc[soft, "start"]
    wears_more = circuit.wear * (tyres.loc[soft, "wear"] - tyres.loc[hard, "wear"])
    return int(faster_new / wears_more) if faster_new > 0 and wears_more > 0 else None


def hungry_tracks(known: Knowledge, names: dict[str, str]) -> pd.DataFrame:
    """Every track with the wear that we expect, the hungriest first.
    races = 0: there was no dry race that we could measure. The other tabs then use the average,
    but that is a guess, so the track gets no place in the ranking: it stands at the bottom."""
    races = known.wear.groupby("circuit_id").size()
    tracks = races.reindex(races.index.union(list(names)), fill_value=0
                           ).rename_axis("circuit_id").rename("races").reset_index()
    tracks["wear"] = blend(known.wear, tracks).to_numpy()
    tracks["track"] = tracks["circuit_id"].map(names)
    tracks["measured"] = tracks["races"] > 0
    return tracks.sort_values(["measured", "wear", "track"], ascending=[False, False, True],
                              ignore_index=True)


# ---------- Radio ----------


def radio_messages(circuit: Circuit, luck: Luck, tyres: list[str], stop_laps: list[int], lap: int,
                   safety_car: bool) -> list[str]:
    """What the engineer says on this lap. Simple rules on top of the simulator."""
    call, win = radio_call(circuit, luck, tyres, lap, safety_car)
    first, last = pit_windows(circuit, tyres, stop_laps)[0]
    slower = circuit.wear * circuit.tyres.loc[tyres[0], "wear"] * lap
    longest = int(circuit.tyres.loc[tyres[0], "longest"] * circuit.race_laps)
    says = []
    if safety_car:
        says.append("Safety car, safety car! Slow down and keep your distance.")
    if call in ("box", "last chance"):
        says.append(f"Box this lap, box, box! We fit the {tyres[1]} tyres.")
    elif call == "too late":
        says.append("These tyres are finished. Bring the car home to the pits!")
    elif call == "too early":
        says.append("Stay out. It is too early, the next tyres will not reach the finish.")
    elif lap >= first:
        says.append(f"The pit window is open until lap {last}. Stay out for now, push!")
    else:
        away = first - lap
        says.append(f"Stay out. The pit window opens in {away} lap{'s' if away > 1 else ''}, "
                    f"on lap {first}.")
    says.append(f"Your tyres cost you about {slower:.1f} seconds per lap now.")
    if call == "stay out" and longest - lap <= 3:
        says.append(f"Careful, these tyres last only {longest - lap} more laps.")
    if safety_car and call == "stay out":
        says.append(f"A stop now is cheaper, but it still loses {-win:.1f} seconds.")
    return says


# ---------- Pictures ----------


def draw_tyres(curves: pd.DataFrame) -> alt.Chart:
    return alt.Chart(curves).mark_line(strokeWidth=3).encode(
        x=alt.X("age:Q", title="Age of the tyres (laps)"),
        y=alt.Y("slower:Q", title="Seconds per lap (higher = slower)"),
        color=alt.Color("tyre:N", title="Tyre", legend=alt.Legend(orient="top"), sort=DRY,
                        scale=alt.Scale(domain=DRY, range=list(TYRE_COLOURS.values()))),
        tooltip=["tyre", "age", alt.Tooltip("slower:Q", format="+.2f")]).properties(height=340)


def draw_tracks(tracks: pd.DataFrame, here: str) -> alt.LayerChart:
    """A bar for every track that we measured, and only words for the others."""
    table = tracks.assign(chosen=tracks["circuit_id"] == here,
                          wear=tracks["wear"].where(tracks["measured"], 0),
                          text=tracks["wear"].map("{:.2f}".format))
    table["text"] = table["text"].where(table["measured"], "not measured yet")
    table["colour"] = np.select([table["measured"], table["chosen"]], ["#fafafa", "#ff6b61"], "#9aa1ac")
    base = alt.Chart(table).encode(
        y=alt.Y("track:N", sort=None, title=None, axis=alt.Axis(labelLimit=300)),
        x=alt.X("wear:Q", title="Seconds per lap slower after 10 laps (longer = eats more tyres)"),
        tooltip=["track", "races", alt.Tooltip("text:N", title="wear")])
    bars = base.mark_bar(size=14, cornerRadiusEnd=4).encode(
        color=alt.condition("datum.chosen", alt.value(RED), alt.value("#59606c")))
    text = base.mark_text(align="left", dx=5).encode(
        text="text:N", color=alt.Color("colour:N", scale=None))
    return (bars + text).properties(height=22 * len(table) + 50)


def risk_table(played: pd.DataFrame) -> pd.DataFrame:
    """Per strategy: seconds behind the winner on a good, a usual and a bad day."""
    behind = played.sub(played.min(axis=1), axis=0)
    table = pd.DataFrame({"good_day": behind.quantile(0.1), "usual_day": behind.median(),
                          "bad_day": behind.quantile(0.9)}).rename_axis("strategy")
    return table.loc[behind.mean().sort_values().index].reset_index()


def draw_risk(table: pd.DataFrame) -> alt.LayerChart:
    """A line from the good day to the bad day, with a dot on the usual day."""
    base = alt.Chart(table).encode(
        y=alt.Y("strategy:N", sort=None, title=None, axis=alt.Axis(labelLimit=300)),
        tooltip=["strategy", *(alt.Tooltip(f"{day}:Q", format=".1f")
                               for day in ["good_day", "usual_day", "bad_day"])])
    line = base.mark_bar(size=8, cornerRadius=4, color=SILVER, opacity=0.45).encode(
        x=alt.X("good_day:Q", title="Seconds behind the winner (more to the left = better)"),
        x2="bad_day:Q")
    dot = base.mark_circle(size=170, color=RED, opacity=1).encode(x="usual_day:Q")
    return (line + dot).properties(height=38 * len(table) + 50)
