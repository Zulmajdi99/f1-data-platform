"""Incremental loading: work out which races are missing from bronze and land only those."""
import logging
from datetime import datetime

import requests

from f1platform.bronze import read_manifest, utc_now, write_bronze
from f1platform.extractors.openf1 import get_sessions
from f1platform.http_client import HttpClient
from f1platform.landing import OPENF1_SESSION_ENDPOINTS, land_openf1_session
from f1platform.silver import load_latest

logger = logging.getLogger(__name__)

# A finished race always has these. An empty answer means "try again next time".
# (pit and race_control may really be empty, so they are not listed here.)
MUST_HAVE_ROWS = {"drivers", "laps", "session_result"}


def landed_endpoints(manifest: list[dict]) -> dict[int, set[str]]:
    """The fridge: {session_key: endpoints we already have in bronze}."""
    landed = {}
    for entry in manifest:
        partitions = entry["partitions"]
        if entry["source"] != "openf1" or "session_key" not in partitions:
            continue
        if entry["endpoint"] in MUST_HAVE_ROWS and entry["record_count"] == 0:
            continue
        landed.setdefault(partitions["session_key"], set()).add(entry["endpoint"])
    return landed


def find_missing_races(calendar: list[dict], manifest: list[dict], now: datetime) -> list[dict]:
    """The shopping list: finished races without all endpoints in bronze, oldest first."""
    needed = set(OPENF1_SESSION_ENDPOINTS)
    landed = landed_endpoints(manifest)
    missing = [
        race for race in calendar
        if not race.get("is_cancelled")
        and datetime.fromisoformat(race["date_end"]) < now
        and not landed.get(race["session_key"], set()) >= needed
    ]
    return sorted(missing, key=lambda race: race["date_start"])


def season_has_started(year: int, now: datetime | None = None, bronze_root=None) -> bool:
    """False only if the newest calendar in bronze has no finished race yet.
    Without a calendar we cannot know, so the answer is True and the normal errors will speak."""
    try:
        _, _, calendar = load_latest("openf1", "sessions", {"year": year}, bronze_root)
    except FileNotFoundError:
        return True
    now = now or utc_now()
    return any(not race.get("is_cancelled") and datetime.fromisoformat(race["date_end"]) < now
               for race in calendar)


def sync_openf1_races(client: HttpClient, year: int, limit: int | None = None,
                      dry_run: bool = False) -> dict[str, list[dict]]:
    """Land every missing race of one year. Safe to run again at any time.

    limit: land at most this many races. dry_run: only make the list.
    Returns {"missing": [...], "landed": [...], "failed": [...]}.
    """
    calendar = get_sessions(client, year, session_name="Race")
    missing = find_missing_races(calendar, read_manifest(), utc_now())
    result = {"missing": missing, "landed": [], "failed": []}
    if dry_run:
        return result

    # Keep the calendar too: later it links session_key to the Jolpica round.
    write_bronze(calendar, "openf1", "sessions", {"year": year},
                 params={"year": year, "session_name": "Race"})

    todo = missing if limit is None else missing[:limit]
    for number, race in enumerate(todo, start=1):
        logger.info("Race %d of %d: %s", number, len(todo), race["location"])
        try:
            land_openf1_session(client, year, race["session_key"])
            result["landed"].append(race)
        except requests.RequestException as error:
            # One bad race must not stop the others. It stays missing, so the next run retries it.
            logger.error("Race %s failed: %s", race["location"], error)
            result["failed"].append(race)
    return result
