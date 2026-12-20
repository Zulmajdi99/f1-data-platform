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