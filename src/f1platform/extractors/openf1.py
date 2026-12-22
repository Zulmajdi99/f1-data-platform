"""Extractors for the OpenF1 API (historical data, 2023 onwards)."""
import logging

import requests

from f1platform.http_client import HttpClient

logger = logging.getLogger(__name__)

# OpenF1 answers an unknown endpoint with the same 404 as "no results",
# so we check endpoint names ourselves.
KNOWN_ENDPOINTS = {
    "meetings", "sessions", "drivers", "laps", "stints",
    "pit", "weather", "race_control", "session_result", "car_data",
}


def fetch(client: HttpClient, endpoint: str, **filters) -> list[dict]:
    """Call one OpenF1 endpoint with filters and return its rows ([] if nothing matches)."""
    if endpoint not in KNOWN_ENDPOINTS:
        raise ValueError(f"Unknown OpenF1 endpoint {endpoint!r}. Known: {sorted(KNOWN_ENDPOINTS)}")
    try:
        rows = client.get_json(endpoint, params=filters)
    except requests.HTTPError as exc:
        if exc.response is not None and exc.response.status_code == 404:
            logger.info("%s %s -> no results", endpoint, filters)
            return []
        raise
    logger.debug("%s %s -> %d rows", endpoint, filters, len(rows))
    return rows


def get_meetings(client: HttpClient, year: int) -> list[dict]:
    """Race weekends (and testing) in one year."""
    return fetch(client, "meetings", year=year)


def get_sessions(client: HttpClient, year: int, session_name: str | None = None) -> list[dict]:
    """Sessions in one year, optionally only one kind, e.g. 'Race' or 'Sprint'."""
    return fetch(client, "sessions", year=year, session_name=session_name)


def get_drivers(client: HttpClient, session_key: int) -> list[dict]:
    """Drivers in one session."""
    return fetch(client, "drivers", session_key=session_key)


def get_laps(client: HttpClient, session_key: int, driver_number: int | None = None) -> list[dict]:
    """Laps in one session, optionally for one driver only."""
    return fetch(client, "laps", session_key=session_key, driver_number=driver_number)


def get_stints(client: HttpClient, session_key: int) -> list[dict]:
    """Tyre stints (compound, start/end lap) in one session."""
    return fetch(client, "stints", session_key=session_key)


def get_pit_stops(client: HttpClient, session_key: int) -> list[dict]:
    """Pit stops in one session."""
    return fetch(client, "pit", session_key=session_key)


def get_weather(client: HttpClient, session_key: int) -> list[dict]:
    """Weather readings (about one per minute) in one session."""
    return fetch(client, "weather", session_key=session_key)


def get_race_control(client: HttpClient, session_key: int) -> list[dict]:
    """Race control messages: flags, safety car, penalties."""
    return fetch(client, "race_control", session_key=session_key)


def get_session_result(client: HttpClient, session_key: int) -> list[dict]:
    """Final classification of one session."""
    return fetch(client, "session_result", session_key=session_key)


def get_car_data(client: HttpClient, session_key: int, driver_number: int) -> list[dict]:
    """Telemetry of one car for a whole session (about 32,000 readings)."""
    return fetch(client, "car_data", session_key=session_key, driver_number=driver_number)
