"""Extractors for the OpenF1 API (historical data, 2023 onwards)."""
import logging

from f1platform.http_client import HttpClient

logger = logging.getLogger(__name__)


def fetch(client: HttpClient, endpoint: str, **filters) -> list[dict]:
    """Call one OpenF1 endpoint with filters and return its list of rows."""
    rows = client.get_json(endpoint, params=filters)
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