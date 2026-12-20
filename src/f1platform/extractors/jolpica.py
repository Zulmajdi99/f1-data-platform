"""Extractors for the Jolpica-F1 API (Ergast-compatible)."""
import logging

from f1platform.http_client import HttpClient

logger = logging.getLogger(__name__)

PAGE_SIZE = 100  # Jolpica's maximum rows per call


def fetch_all_pages(client: HttpClient, path: str, page_size: int = PAGE_SIZE) -> list[dict]:
    """Call a Jolpica endpoint page by page and return the MRData of every page."""
    pages = []
    offset = 0
    while True:
        data = client.get_json(path, params={"limit": page_size, "offset": offset})
        mr = data["MRData"]
        pages.append(mr)

        total = int(mr["total"])
        step = int(mr["limit"])  # use the limit the API actually applied
        offset += step
        logger.debug("%s: got offset %s, total %s", path, offset, total)

        if offset >= total or step <= 0:
            break
    return pages


def fetch_races(client: HttpClient, path: str, page_size: int = PAGE_SIZE) -> list[dict]:
    """Return every race from a race-based endpoint, merging races split across pages."""
    races_by_key = {}
    for page in fetch_all_pages(client, path, page_size):
        for race in page["RaceTable"]["Races"]:
            key = (race["season"], race["round"])
            if key not in races_by_key:
                races_by_key[key] = race
            else:
                stored = races_by_key[key]
                for field, value in race.items():
                    if isinstance(value, list):
                        stored.setdefault(field, []).extend(value)
    return list(races_by_key.values())


def get_schedule(client: HttpClient, season: int) -> list[dict]:
    """Race calendar for one season (no results)."""
    return fetch_races(client, f"{season}/races.json")


def get_results(client: HttpClient, season: int) -> list[dict]:
    """Race results for one season."""
    return fetch_races(client, f"{season}/results.json")


def get_qualifying(client: HttpClient, season: int) -> list[dict]:
    """Qualifying results for one season."""
    return fetch_races(client, f"{season}/qualifying.json")


def get_sprint(client: HttpClient, season: int) -> list[dict]:
    """Sprint results for one season."""
    return fetch_races(client, f"{season}/sprint.json")