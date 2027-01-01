"""Track families: describe every track with one fast qualifying lap, and put alike tracks together.

The fast lap comes from OpenF1 (2023 to 2025, and 2026 for a new track) or from FastF1 (2021 and
2022, for the tracks that left the calendar). About 4 readings per second: speed, throttle and
brake (car_data) and the place on the map (location).
"""
import logging
from datetime import datetime, timedelta

import altair as alt
import numpy as np
import pandas as pd
import requests
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from f1platform.bronze import write_bronze
from f1platform.http_client import HttpClient
from f1platform.laps import RACE, read_laps
from f1platform.settings import settings
from f1platform.silver import load_latest, read_silver

logger = logging.getLogger(__name__)

SEASONS = (2023, 2024, 2025)        # the families are learned from these seasons
NEW_TRACKS = {"madring": 2026, "sepang": 2026}          # from OpenF1
# No race there since 2023, so OpenF1 does not know them. FastF1 does. In Sochi it rained in
# qualifying, so there we take the second practice.
OLD_TRACKS = {"istanbul": (2021, "Turkish Grand Prix", "Qualifying"),
              "portimao": (2021, "Portuguese Grand Prix", "Qualifying"),
              "ricard": (2022, "French Grand Prix", "Qualifying"),
              "sochi": (2021, "Russian Grand Prix", "Practice 2")}
# These tracks get a map, but they do not change the families
EXTRA_TRACKS = NEW_TRACKS | {track: season for track, (season, _, _) in OLD_TRACKS.items()}
ALL_SEASONS = (*SEASONS, 2026)
TRACK_LAPS_PATH = settings.data_dir / "features" / "track_laps.parquet"
STEP = 0.25                         # seconds between two points of a lap
CLUES = ["full_throttle", "hard_braking", "slow_corners", "fast_corners"]
FAMILIES = ["Fast tracks", "Hard braking", "Slow corners"]
# The official number of turns, 2023 to 2025. Checked on 31 December 2026 with Wikipedia and, where
# sources disagree (Melbourne and Spa), with the circuit guides of formula1.com.
TURNS = {"albert_park": 14, "americas": 20, "bahrain": 15, "baku": 20, "catalunya": 14,
         "hungaroring": 14, "imola": 19, "interlagos": 15, "istanbul": 14, "jeddah": 27,
         "losail": 16, "madring": 22,
         "marina_bay": 19, "miami": 19, "monaco": 19, "monza": 11, "portimao": 15,
         "red_bull_ring": 10, "ricard": 15, "rodriguez": 17, "sepang": 15, "shanghai": 16, "silverstone": 18, "sochi": 18, "spa": 19, "suzuka": 18,
         "vegas": 17, "villeneuve": 14, "yas_marina": 16, "zandvoort": 14}
COLOURS = {"Fast tracks": "#3d9bff", "Hard braking": "#ff2d3d", "Slow corners": "#ffc52e"}

# ---------- Download: OpenF1 -> bronze ----------


def get_once(client: HttpClient, name: str, partitions: dict, endpoint: str, **filters) -> list:
    """Read it from bronze if we have it, else download it and keep it."""
    try:
        return load_latest("openf1", name, partitions)[2]
    except FileNotFoundError:
        try:
            records = client.get_json(endpoint, params=filters)
        except requests.HTTPError as error:
            if error.response is None or error.response.status_code != 404:
                raise
            records = []            # OpenF1 says 404 when it has nothing
        write_bronze(records, "openf1", name, partitions, params=filters)
        return records


def match_circuits(sessions: pd.DataFrame, races: pd.DataFrame) -> pd.DataFrame:
    """Which circuit is this qualifying? The one of the first race after it, within 3 days."""
    sessions = sessions.assign(date=pd.to_datetime(sessions["date_start"], utc=True)
                               .astype("datetime64[us, UTC]")).sort_values("date")
    races = races.assign(date=races["openf1_start_utc"].astype("datetime64[us, UTC]"))
    found = pd.merge_asof(sessions, races[["date", "circuit_id"]].sort_values("date"), on="date",
                          direction="forward", tolerance=pd.Timedelta(days=3))
    return found.dropna(subset=["circuit_id"])


def fastest_lap(records: list[dict]) -> dict | None:
    """The fastest lap of a session, if there is one with a time."""
    timed = [lap for lap in records if lap.get("lap_duration") and lap.get("date_start")]
    return min(timed, key=lambda lap: lap["lap_duration"]) if timed else None


def download_fast_laps(client: HttpClient, races: pd.DataFrame,
                       seasons=ALL_SEASONS) -> pd.DataFrame:
    """The fastest qualifying lap per circuit, one row per quarter of a second.
    races: season, circuit_id and openf1_start_utc of every race."""
    best = {}
    for season in seasons:
        sessions = pd.DataFrame(get_once(client, "qualifying_sessions", {"year": season},
                                         "sessions", year=season, session_name="Qualifying"))
        for session in match_circuits(sessions, races).itertuples():
            lap = fastest_lap(get_once(client, "qualifying_laps",
                                       {"year": season, "session_key": session.session_key},
                                       "laps", session_key=session.session_key))
            logger.info("%s %s: %s", season, session.circuit_id,
                        lap["lap_duration"] if lap else "no laps")
            old = best.get(session.circuit_id)
            if lap and (old is None or lap["lap_duration"] < old["lap_duration"]):
                best[session.circuit_id] = {**lap, "season": season}
    parts = []
    for circuit_id, lap in best.items():
        start = datetime.fromisoformat(lap["date_start"])
        end = start + timedelta(seconds=lap["lap_duration"] + 1)
        filters = {"session_key": lap["session_key"], "driver_number": lap["driver_number"],
                   "date>": (start - timedelta(seconds=1)).strftime("%Y-%m-%dT%H:%M:%S.%f"),
                   "date<": end.strftime("%Y-%m-%dT%H:%M:%S.%f")}
        where = {"year": lap["season"], "session_key": lap["session_key"],
                 "driver_number": lap["driver_number"]}
        car = get_once(client, "fast_lap_car_data", where, "car_data", **filters)
        place = get_once(client, "fast_lap_location", where, "location", **filters)
        if len(car) < 100 or len(place) < 100:
            logger.warning("%s: not enough readings, skipped", circuit_id)
            continue
        parts.append(make_track_lap(pd.DataFrame(car), pd.DataFrame(place), start,
                                    lap["lap_duration"]).assign(circuit_id=circuit_id,
                                                                season=lap["season"]))
    return pd.concat(parts, ignore_index=True)


def download_old_laps(saved: pd.DataFrame | None = None) -> pd.DataFrame:
    """The tracks of 2021 and 2022, from FastF1. A lap that we already saved is not downloaded."""
    import fastf1  # only here: the online page does not have this package
    from fastf1 import _api

    from f1platform.fastf1_sync import MIRROR

    # FastF1 asks the official server first, and that one wants a paid F1 account: in a terminal
    # the program would stop and ask for a password. The free mirror needs no account.
    _api.base_url = MIRROR
    cache = settings.data_dir / "cache" / "fastf1"
    cache.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.configure(cache_dir=str(cache))
    parts = []
    for circuit_id, (season, race, session_name) in OLD_TRACKS.items():
        if saved is not None and (saved["circuit_id"] == circuit_id).any():
            parts.append(saved[saved["circuit_id"] == circuit_id])
            continue
        logger.info("%s %s: FastF1, %s", season, circuit_id, session_name)
        session = fastf1.get_session(season, race, session_name)
        session.load(laps=True, telemetry=True, weather=False, messages=False)
        lap = session.laps.pick_fastest()
        parts.append(from_fastf1(lap.get_car_data(), lap.get_pos_data(), lap["LapStartDate"],
                                 lap["LapTime"].total_seconds()
                                 ).assign(circuit_id=circuit_id, season=season))
    return pd.concat(parts, ignore_index=True)


def from_fastf1(car: pd.DataFrame, place: pd.DataFrame, start: pd.Timestamp, seconds: float
                ) -> pd.DataFrame:
    """FastF1 uses other names than OpenF1, and True and False for the brake."""
    car = pd.DataFrame({"date": car["Date"], "speed": car["Speed"], "throttle": car["Throttle"],
                        "brake": car["Brake"].astype(int) * 100})
    place = pd.DataFrame({"date": place["Date"], "x": place["X"], "y": place["Y"]})
    return make_track_lap(car, place, start.tz_localize("UTC"), seconds)


# ---------- One lap -> points with speed and cornering ----------


def smooth(numbers: np.ndarray) -> np.ndarray:
    return pd.Series(numbers).rolling(5, center=True, min_periods=1).mean().to_numpy()


def make_track_lap(car: pd.DataFrame, place: pd.DataFrame, start: datetime, seconds: float
                   ) -> pd.DataFrame:
    """Both kinds of readings on the same clock: one row per quarter of a second.
    corner_g = how hard the car is pushed sideways. 1 g = as strong as gravity."""
    car = car[car["throttle"].between(0, 100) & car["brake"].isin([0, 100])]    # no glitches
    clock = np.arange(0, seconds, STEP)

    def on_clock(table, column):
        times = pd.to_datetime(table["date"], format="ISO8601", utc=True)
        return np.interp(clock, (times - pd.Timestamp(start)).dt.total_seconds(), table[column])

    x, y = smooth(on_clock(place, "x")), smooth(on_clock(place, "y"))
    speed = on_clock(car, "speed")
    direction = np.unwrap(np.arctan2(np.gradient(y), np.gradient(x)))
    turning = np.abs(np.gradient(direction)) / STEP
    return pd.DataFrame({"seconds": clock, "x": x, "y": y, "speed_kph": speed,
                         "throttle_pct": on_clock(car, "throttle"),
                         "braking": on_clock(car, "brake") > 50,
                         "corner_g": smooth(speed / 3.6 * turning / 9.81)})


# ---------- Points -> four clues per track ----------


def hard_brakings(lap: pd.DataFrame, drop: float = 100) -> int:
    """How often does the driver brake away more than 100 km/h?"""
    braking = lap["braking"].to_numpy().astype(int)
    speed = lap["speed_kph"].to_numpy()
    starts = np.flatnonzero(np.diff(np.r_[0, braking]) == 1)
    ends = np.flatnonzero(np.diff(np.r_[braking, 0]) == -1)
    return sum(speed[max(start - 2, 0)] - speed[start:end + 4].min() > drop
               for start, end in zip(starts, ends, strict=True))


def describe(track_laps: pd.DataFrame) -> pd.DataFrame:
    """One row per track. The shares are percent of the lap time."""
    rows = {}
    for circuit_id, lap in track_laps.groupby("circuit_id"):
        corner = lap["corner_g"] > 1.5
        rows[circuit_id] = {
            "lap_seconds": len(lap) * STEP,
            "top_speed": lap["speed_kph"].max(),
            "full_throttle": (lap["throttle_pct"] >= 98).mean() * 100,
            "hard_braking": hard_brakings(lap),
            "slow_corners": (corner & (lap["speed_kph"] <= 130)).mean() * 100,
            "fast_corners": (corner & (lap["speed_kph"] > 200)).mean() * 100}
    return pd.DataFrame(rows).T.rename_axis("circuit_id")


# ---------- Families ----------


def same_scale(tracks: pd.DataFrame) -> np.ndarray:
    """Percent and counts cannot be compared. So: how unusual is this number for a track?"""
    return StandardScaler().fit(old_tracks(tracks)[CLUES]).transform(tracks[CLUES])


def old_tracks(tracks: pd.DataFrame) -> pd.DataFrame:
    """The tracks that the families are learned from."""
    return tracks[~tracks.index.isin(EXTRA_TRACKS)]


def make_families(tracks: pd.DataFrame) -> pd.Series:
    """K-means makes three groups of tracks that are alike. We only choose the names.
    A new track joins the closest group."""
    old = old_tracks(tracks)
    model = KMeans(3, n_init=50, random_state=0).fit(same_scale(old))
    groups = model.predict(same_scale(tracks))
    middle = old[CLUES].groupby(model.labels_).mean()
    fast = middle["fast_corners"].idxmax()
    hard = middle["hard_braking"].drop(fast).idxmax()
    slow = next(group for group in middle.index if group not in (fast, hard))
    names = dict(zip([fast, hard, slow], FAMILIES, strict=True))
    return pd.Series(groups, index=tracks.index).map(names)


def look_alikes(tracks: pd.DataFrame, circuit_id: str, how_many: int = 3) -> list[str]:
    """The tracks that are most like this one, the closest first."""
    points = pd.DataFrame(same_scale(tracks), index=tracks.index)
    far = ((points - points.loc[circuit_id]) ** 2).sum(axis=1) ** 0.5
    return far.drop(circuit_id).nsmallest(how_many).index.tolist()


# ---------- Why do some tracks eat more tyres? ----------


def links_with_wear(tracks: pd.DataFrame, wear: pd.Series, shuffles: int = 2000) -> pd.DataFrame:
    """link: 1 = more of this always means more wear, -1 = always less wear, 0 = no link.
    by_luck: we shuffle the wear and look how often one of the clues has a link this strong."""
    wear = wear.reindex(tracks.index).dropna()
    clues = tracks.loc[wear.index, CLUES].rank()
    link = clues.corrwith(wear.rank())
    rng = np.random.default_rng(0)
    luck = [clues.corrwith(pd.Series(rng.permutation(wear.rank()), wear.index)).abs().max()
            for _ in range(shuffles)]
    return pd.DataFrame({"link": link, "by_luck": [np.mean(np.array(luck) >= abs(one))
                                                   for one in link]})


def guess_new_track(families: pd.Series, wear: pd.Series) -> pd.DataFrame:
    """Hide one track, and guess its wear from the other tracks: from all, or from its family."""
    rows = []
    for circuit_id, real in wear.reindex(families.index).dropna().items():
        others = wear.drop(circuit_id).reindex(families.index).dropna()
        family = others[families[others.index] == families[circuit_id]]
        rows.append({"circuit_id": circuit_id, "wear": real, "all_tracks": others.mean(),
                     "family": family.mean()})
    return pd.DataFrame(rows).set_index("circuit_id")


# ---------- Pictures ----------


def draw_map(lap: pd.DataFrame) -> alt.Chart:
    """The track from above. The colour is the speed."""
    middle_x, middle_y = (lap["x"].max() + lap["x"].min()) / 2, (lap["y"].max() + lap["y"].min()) / 2
    half = max(lap["x"].max() - lap["x"].min(), lap["y"].max() - lap["y"].min()) / 2 * 1.08
    after = pd.concat([lap.iloc[1:], lap.iloc[:1]])
    lines = lap.assign(x2=after["x"].to_numpy(), y2=after["y"].to_numpy())
    return alt.Chart(lines).mark_rule(strokeWidth=6, strokeCap="round").encode(
        x=alt.X("x:Q", axis=None, scale=alt.Scale(domain=[middle_x - half, middle_x + half])),
        y=alt.Y("y:Q", axis=None, scale=alt.Scale(domain=[middle_y - half, middle_y + half])),
        x2="x2:Q", y2="y2:Q",
        color=alt.Color("speed_kph:Q", title="Speed (km/h)",
                        scale=alt.Scale(domain=[60, 340], range=["#ffc52e", "#ff2d3d", "#3d9bff"],
                                        interpolate="rgb")),
        tooltip=[alt.Tooltip("speed_kph:Q", title="km/h", format=".0f"),
                 alt.Tooltip("corner_g:Q", title="g sideways", format=".1f")],
    ).properties(width=420, height=420).configure_view(stroke=None)


def draw_families(tracks: pd.DataFrame, here: str | None = None, right: str = "fast_corners",
                  title: str = "Fast corners (% of the lap)") -> alt.LayerChart:
    """Every track is a dot: hard braking up, and to the right what you choose (fast corners or
    turns). A ring = your track."""
    table = tracks.dropna(subset=[right]).reset_index()
    base = alt.Chart(table).encode(
        x=alt.X(f"{right}:Q", title=title,
                scale=alt.Scale(zero=False, padding=20)),
        y=alt.Y("hard_braking:Q", title="Hard brakings per lap",
                scale=alt.Scale(zero=False, padding=20), axis=alt.Axis(tickMinStep=1)))
    dots = base.mark_circle(size=130, opacity=1).encode(
        color=alt.Color("family:N", title="Family", legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=FAMILIES, range=list(COLOURS.values()))),
        tooltip=["track", "family", *(alt.Tooltip(f"{clue}:Q", format=".0f")
                                      for clue in dict.fromkeys([*CLUES, right]))])
    ring = base.transform_filter(alt.datum.circuit_id == (here or "")).mark_point(
        size=420, strokeWidth=3, color="#fafafa")
    return (dots + ring).properties(height=380)


# ---------- Save and read ----------


def read_races() -> pd.DataFrame:
    """Season, circuit_id and start time of every race that OpenF1 knows and we may use."""
    circuits = read_laps()[[*RACE, "circuit_id"]].drop_duplicates()
    links = pd.concat([read_silver("crosswalk", "races", {"season": season})
                       for season in ALL_SEASONS], ignore_index=True)
    races = links.merge(circuits, on=RACE)
    season_of_new = races["circuit_id"].map(NEW_TRACKS)
    return races[races["season"].isin(SEASONS) | (races["season"] == season_of_new)]


def save_track_laps(track_laps: pd.DataFrame):
    TRACK_LAPS_PATH.parent.mkdir(parents=True, exist_ok=True)
    track_laps.to_parquet(TRACK_LAPS_PATH, index=False)
    return TRACK_LAPS_PATH


def read_tracks(names: dict[str, str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The table with clues and family per track, and the points of every fast lap."""
    track_laps = pd.read_parquet(TRACK_LAPS_PATH)
    tracks = describe(track_laps)
    tracks["family"] = make_families(tracks)
    tracks["turns"] = pd.Series(TURNS).reindex(tracks.index)
    tracks["track"] = [(names or {}).get(circuit_id, circuit_id) for circuit_id in tracks.index]
    return tracks, track_laps
