"""Shared HTTP client used by all extractors (OpenF1, Jolpica, ...)."""

import logging  # NEW
import random
import time

import requests

from f1platform import __version__
from f1platform.rate_limit import RateLimiter

logger = logging.getLogger(__name__)  # NEW

# (connect timeout, read timeout) in seconds
DEFAULT_TIMEOUT = (5, 30)
USER_AGENT = f"f1-data-platform/{__version__} (personal learning project)"

# Temporary problems worth retrying. Any other 4xx fails immediately.
RETRY_STATUS_CODES = {429, 500, 502, 503, 504}


class HttpClient:
    """A small wrapper around requests.Session for one API."""

    def __init__(
        self,
        base_url: str,
        timeout: tuple[float, float] = DEFAULT_TIMEOUT,
        max_retries: int = 3,
        backoff_seconds: float = 1.0,
        rate_limiter: RateLimiter | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff_seconds = backoff_seconds
        self.rate_limiter = rate_limiter
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": USER_AGENT,
            "Accept": "application/json",
        })

    def get_json(self, path: str, params: dict | None = None):
        """GET base_url/path and return the parsed JSON, retrying temporary failures."""
        url = f"{self.base_url}/{path.lstrip('/')}"

        for attempt in range(self.max_retries + 1):
            if self.rate_limiter is not None:  # every attempt counts, retries too
                self.rate_limiter.wait()
            started = time.monotonic()  # NEW
            try:
                response = self.session.get(url, params=params, timeout=self.timeout)
            except (requests.ConnectionError, requests.Timeout) as exc:  # NEW: "as exc"
                if attempt == self.max_retries:
                    logger.error("GET %s failed after %d attempts: %s", url, attempt + 1, exc)  # NEW
                    raise  # out of retries: give up
                self._wait_before_retry(attempt, response=None, reason=type(exc).__name__)
                continue

            elapsed = time.monotonic() - started  # NEW
            logger.info("GET %s -> %d (%.2fs)", response.url, response.status_code, elapsed)  # NEW

            if response.status_code in RETRY_STATUS_CODES and attempt < self.max_retries:
                self._wait_before_retry(attempt, response, reason=f"HTTP {response.status_code}")
                continue

            # Success returns the JSON. Any other error (or the last failed retry) raises.
            response.raise_for_status()
            return response.json()

    def _wait_before_retry(self, attempt: int, response, reason: str) -> None:  # NEW: reason
        """Exponential backoff: 1s, 2s, 4s, ... plus jitter; respect Retry-After."""
        wait = self.backoff_seconds * (2 ** attempt)
        if response is not None:
            retry_after = response.headers.get("Retry-After", "")
            if retry_after.isdigit():
                wait = max(wait, int(retry_after))
        wait += random.uniform(0, 0.5)
        logger.warning("%s, retry %d/%d in %.1fs", reason, attempt + 1, self.max_retries, wait)  # NEW
        time.sleep(wait)

    def close(self) -> None:
        self.session.close()