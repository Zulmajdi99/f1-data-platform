"""Fill gaps in the timing data with laps and pit stops from Jolpica.

OpenF1 misses a few pieces. Jolpica has them, with fewer details: no sector times, no speeds.
The silver tables of OpenF1 stay exactly as they are. The borrowed rows get their own silver
folder ("gaps"), and read_timing() puts both together for the warehouse.
"""
import pandas as pd

from f1platform.bronze import write_bronze
from f1platform.checks import check_not_empty, check_not_null, check_unique, raise_if_failed
from f1platform.extractors.jolpica import fetch_races
from f1platform.http_client import HttpClient
from f1platform.silver import lap_time_to_seconds, read_silver, silver_path, write_silver
from f1platform.silver_openf1 import laps_to_frame, pit_to_frame
from f1platform.sources import timing_source

# (table, season, round). Found with the yellow cards of strange.py.
KNOWN_GAPS = [
    ("laps", 2025, 6),                                    # Miami: laps 2-24
    *[("pit", 2023, round_) for round_ in range(1, 7)],   # Bahrain to Monaco: every pit stop
]

ENDPOINTS = {"laps": "laps", "pit": "pitstops"}           # our table -> Jolpica's name
SECONDS = {"laps": "lap_seconds", "pit": "pit_lane_seconds"}
ROW = ["driver_number", "lap_number"]                     # together they name one lap or pit stop


# ---------- Jolpica -> the same columns as OpenF1 ----------

def borrowed_rows(table: str, race: dict, cars: dict[str, int], session_key: int) -> pd.DataFrame:
    """Every lap (or pit stop) of one race, in the shape of our OpenF1 table.
    cars: {"norris": 4, ...}, because Jolpica uses names and OpenF1 uses car numbers."""
    if table == "laps":
        rows = [(timing["driverId"], lap["number"], timing["time"])
                for lap in race["Laps"] for timing in lap["Timings"]]
    else:
        rows = [(stop["driverId"], stop["lap"], stop["duration"]) for stop in race["PitStops"]]

    to_frame, time = {"laps": (laps_to_frame, "lap_duration"),
                      "pit": (pit_to_frame, "lane_duration")}[table]
    return to_frame([
        {"session_key": session_key, "driver_number": cars.get(driver), "lap_number": lap,
         time: lap_time_to_seconds(text)}
        for driver, lap, text in rows])


def check_same_times(ours: pd.DataFrame, theirs: pd.DataFrame, seconds: str) -> list[str]:
    """Where both sources have a row, the times must agree. Lap 1 is skipped: the sources
    start the clock at different moments."""
    both = ours.merge(theirs, on=ROW, suffixes=("_ours", "_theirs"))
    both = both[both["lap_number"] > 1]
    apart = (both[f"{seconds}_ours"] - both[f"{seconds}_theirs"]).abs()
    bad = both[apart > 0.01]
    if len(bad):
        return [f"{len(bad)} of {len(both)} times differ, e.g. {bad[ROW].head(3).to_dict('records')}"]
    return []


# ---------- Filling one gap ----------

def fill_gap(client: HttpClient, table: str, season: int, round_: int,
             bronze_root=None, silver_root=None) -> int:
    """API -> bronze -> checks -> silver for one gap. Returns the number of borrowed rows."""
    endpoint = ENDPOINTS[table]
    races = fetch_races(client, f"{season}/{round_}/{endpoint}.json")
    extra = {"root": bronze_root} if bronze_root is not None else {}
    write_bronze(races, "jolpica", endpoint, {"season": season, "round": round_}, **extra)
    if not races:
        raise FileNotFoundError(f"Jolpica has no {endpoint} for {season} round {round_}")

    results = read_silver("jolpica", "results", {"season": season}, silver_root)
    results = results[results["round"] == round_]
    cars = dict(zip(results["driver_id"], results["car_number"], strict=True))
    crosswalk = read_silver("crosswalk", "races", {"season": season}, silver_root)
    session_key = int(crosswalk.loc[crosswalk["round"] == round_, "session_key"].iloc[0])
    partitions = {"year": season, "session_key": session_key}

    ours = read_silver(timing_source(season), table, partitions, silver_root)
    theirs = borrowed_rows(table, races[0], cars, session_key)
    raise_if_failed({
        f"gap {table}: not empty": check_not_empty(theirs),
        f"gap {table}: every driver has a car number": check_not_null(theirs, ROW),
        f"gap {table}: one row per driver per lap": check_unique(theirs, ROW),
        f"gap {table}: shared rows have the same time": check_same_times(ours, theirs, SECONDS[table]),
    }, "gaps", season, session_key)

    known = pd.MultiIndex.from_frame(ours[ROW])
    missing = theirs[~pd.MultiIndex.from_frame(theirs[ROW]).isin(known)].reset_index(drop=True)
    write_silver(missing, "gaps", table, partitions, silver_root)
    return len(missing)


# ---------- Reading ----------

def read_timing(table: str, season: int, session_key: int, silver_root=None) -> pd.DataFrame:
    """The laps or pit stops of one race, with the borrowed rows. data_source says who gave us
    each row: openf1, fastf1 or jolpica."""
    source = timing_source(season)
    partitions = {"year": season, "session_key": session_key}
    df = read_silver(source, table, partitions, silver_root).assign(data_source=source)
    if silver_path("gaps", table, partitions, silver_root).exists():
        borrowed = read_silver("gaps", table, partitions, silver_root).assign(data_source="jolpica")
        df = pd.concat([df, borrowed], ignore_index=True)
    return df
