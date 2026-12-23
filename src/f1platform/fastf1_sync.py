"""FastF1 -> bronze: save the raw timing files of old races (2021 and 2022).

The official F1 server needs a paid account, so we use the free mirror of the FastF1 project.
FastF1 tells us where every race lives. We download the files ourselves and keep them exactly
as received, so silver can always be rebuilt, even if the mirror disappears.
"""
import hashlib
import logging
import time
from pathlib import Path

import fastf1
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from f1platform import bronze
from f1platform.settings import settings

logger = logging.getLogger(__name__)

MIRROR = "https://livetiming-mirror.fastf1.dev"
SOURCE = "fastf1"
PAUSE_SECONDS = 0.25        # be polite: at most 4 files per second

# endpoint name in bronze -> file name on the server
TIMING_FILES = {
    "session_info": "SessionInfo.jsonStream",
    "session_status": "SessionStatus.jsonStream",
    "session_data": "SessionData.json",
    "driver_list": "DriverList.jsonStream",
    "timing_data": "TimingData.jsonStream",             # lap times, sectors, pit in and out
    "timing_app_data": "TimingAppData.jsonStream",      # tyres
    "lap_count": "LapCount.jsonStream",
    "track_status": "TrackStatus.jsonStream",           # yellow flags, safety car
    "race_control": "RaceControlMessages.jsonStream",
    "weather": "WeatherData.jsonStream",
}
# Much larger, so only downloaded when asked for
TELEMETRY_FILES = {
    "car_data": "CarData.z.jsonStream",                 # speed, throttle, brake, gear
    "position": "Position.z.jsonStream",                # where the car is on the track
}


def race_calendar(season: int) -> list[dict]:
    """Round, name and server folder of every race in a season (from FastF1's schedule)."""
    cache = settings.data_dir / "cache" / "fastf1"
    cache.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.configure(cache_dir=str(cache))
    events = fastf1.get_event_schedule(season, include_testing=False)
    return [{"season": season, "round": int(event["RoundNumber"]), "name": event["EventName"],
             "path": event.get_session("Race").api_path}
            for _, event in events.iterrows()]


def landed_files(manifest: list[dict], root: Path) -> set[tuple]:
    """What we already have: {(season, round, endpoint)}. The file must really be on the disk."""
    return {(entry["partitions"]["season"], entry["partitions"]["round"], entry["endpoint"])
            for entry in manifest
            if entry["source"] == SOURCE and (root / entry["file"]).exists()}


def make_session() -> requests.Session:
    """A connection that tries again by itself after a short network or server problem."""
    session = requests.Session()
    retry = Retry(total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504],
                  raise_on_status=False)
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def download(session, race: dict, file_name: str) -> bytes:
    """One raw file. Raises an error if the server does not have it or sends something else."""
    response = session.get(MIRROR + race["path"] + file_name, timeout=(5, 60))
    response.raise_for_status()
    content = response.content
    # Every real file starts with { or with a time like 00:00:01.123. An error page does not.
    start = content.removeprefix(b"\xef\xbb\xbf").lstrip()[:1]
    if not (start == b"{" or start.isdigit()):
        raise requests.RequestException(f"{file_name} is empty or not a timing file")
    return content


def write_raw(content: bytes, race: dict, endpoint: str, file_name: str, root: Path) -> Path:
    """Save the bytes unchanged, then add a line to the logbook."""
    extracted_at = bronze.utc_now()
    partitions = {"season": race["season"], "round": race["round"]}
    path = bronze.build_bronze_path(SOURCE, endpoint, partitions, extracted_at, root)
    path = path.with_suffix(Path(file_name).suffix)     # .jsonStream or .json
    if path.exists():
        raise FileExistsError(f"Bronze file already exists: {path}")

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    tmp_path.write_bytes(content)
    tmp_path.replace(path)

    bronze.append_manifest({
        "file": path.relative_to(root).as_posix(),
        "source": SOURCE,
        "endpoint": endpoint,
        "partitions": partitions,
        "params": {"url": MIRROR + race["path"] + file_name},
        "extracted_at": extracted_at.isoformat(),
        "record_count": len(content.splitlines()),
        "bytes": len(content),
        "data_sha256": hashlib.sha256(content).hexdigest(),
    }, root)
    return path


def sync_fastf1_races(season: int, limit: int | None = None, dry_run: bool = False,
                      telemetry: bool = False, root: Path | None = None,
                      session=None) -> dict[str, list]:
    """Land the missing files of every race in a season. Safe to run again at any time.

    Returns {"missing": races with work to do, "landed": complete races,
             "failed": [(race, reason)], "bytes": [size of every new file]}.
    """
    root = Path(root) if root is not None else bronze.BRONZE_ROOT
    files = TIMING_FILES | (TELEMETRY_FILES if telemetry else {})
    have = landed_files(bronze.read_manifest(root), root)

    missing = []
    for race in race_calendar(season):
        todo = [name for name in files if (season, race["round"], name) not in have]
        if todo:
            missing.append({**race, "todo": todo})
    result = {"missing": missing, "landed": [], "failed": [], "bytes": []}
    if dry_run:
        return result

    session = session or make_session()
    chosen = missing if limit is None else missing[:limit]
    for number, race in enumerate(chosen, start=1):
        logger.info("Race %d of %d: %s", number, len(chosen), race["name"])
        problems = []
        for endpoint in race["todo"]:
            try:
                content = download(session, race, files[endpoint])
                write_raw(content, race, endpoint, files[endpoint], root)
                result["bytes"].append(len(content))
            except requests.RequestException as error:
                # One bad file must not stop the rest. It stays missing, so a new run retries it.
                logger.error("%s, %s: %s", race["name"], endpoint, error)
                problems.append(endpoint)
            time.sleep(PAUSE_SECONDS)
        if problems:
            result["failed"].append((race, ", ".join(problems)))
        else:
            result["landed"].append(race)
    return result
