"""Land whole chunks of data in bronze: one Jolpica season, one OpenF1 session."""
import logging
from pathlib import Path

from f1platform.bronze import write_bronze
from f1platform.extractors import jolpica, openf1
from f1platform.http_client import HttpClient

logger = logging.getLogger(__name__)

# endpoint name in bronze -> extractor function
JOLPICA_SEASON_ENDPOINTS = {
    "races": jolpica.get_schedule,
    "results": jolpica.get_results,
    "qualifying": jolpica.get_qualifying,
    "sprint": jolpica.get_sprint,
    "drivers": jolpica.get_drivers,
    "constructors": jolpica.get_constructors,
    "circuits": jolpica.get_circuits,
}

OPENF1_SESSION_ENDPOINTS = {
    "drivers": openf1.get_drivers,
    "laps": openf1.get_laps,
    "stints": openf1.get_stints,
    "pit": openf1.get_pit_stops,
    "weather": openf1.get_weather,
    "race_control": openf1.get_race_control,
    "session_result": openf1.get_session_result,
}


def land_jolpica_season(client: HttpClient, season: int, root: Path | None = None) -> list[Path]:
    """Save every Jolpica endpoint for one season to bronze. Returns the new file paths.

    root = another bronze folder, for example for the old seasons."""
    paths = []
    folder = {} if root is None else {"root": root}
    for endpoint, extract in JOLPICA_SEASON_ENDPOINTS.items():
        records = extract(client, season)
        path = write_bronze(records, "jolpica", endpoint, {"season": season},
                            params={"season": season}, **folder)
        logger.info("Landed jolpica %s %s: %d records", endpoint, season, len(records))
        paths.append(path)
    return paths


def land_openf1_session(client: HttpClient, year: int, session_key: int) -> list[Path]:
    """Save every OpenF1 endpoint for one session to bronze. Returns the new file paths."""
    paths = []
    for endpoint, extract in OPENF1_SESSION_ENDPOINTS.items():
        records = extract(client, session_key)
        path = write_bronze(records, "openf1", endpoint,
                            {"year": year, "session_key": session_key},
                            params={"session_key": session_key})
        logger.info("Landed openf1 %s %s: %d records", endpoint, session_key, len(records))
        paths.append(path)
    return paths