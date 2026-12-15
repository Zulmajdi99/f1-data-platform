"""Shared HTTP client used by all extractors (OpenF1, Jolpica, ...)."""

import requests

from f1platform import __version__

# (connect timeout, read timeout) in seconds
DEFAULT_TIMEOUT = (5, 30)
USER_AGENT = f"f1-data-platform/{__version__} (personal learning project)"


class HttpClient:
    """A small wrapper around requests.Session for one API."""

    def __init__(self, base_url: str, timeout: tuple[float, float] = DEFAULT_TIMEOUT):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": USER_AGENT,
            "Accept": "application/json",
        })

    def get_json(self, path: str, params: dict | None = None):
        """GET base_url/path and return the parsed JSON."""
        url = f"{self.base_url}/{path.lstrip('/')}"
        response = self.session.get(url, params=params, timeout=self.timeout)
        response.raise_for_status()
        return response.json()

    def close(self) -> None:
        self.session.close()