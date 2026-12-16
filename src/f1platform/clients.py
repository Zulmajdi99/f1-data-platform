"""Ready-made HTTP clients for each data source. Create ONE per API and reuse it."""

from f1platform.http_client import HttpClient
from f1platform.rate_limit import JOLPICA_LIMITS, OPENF1_LIMITS, RateLimiter

JOLPICA_BASE_URL = "https://api.jolpi.ca/ergast/f1"
OPENF1_BASE_URL = "https://api.openf1.org/v1"


def make_jolpica_client() -> HttpClient:
    """Jolpica-F1 (1950+): max 4 requests/second and 500/hour."""
    return HttpClient(JOLPICA_BASE_URL, rate_limiter=RateLimiter(JOLPICA_LIMITS))


def make_openf1_client() -> HttpClient:
    """OpenF1 (2023+), free tier: max 3 requests/second and 30/minute."""
    return HttpClient(OPENF1_BASE_URL, rate_limiter=RateLimiter(OPENF1_LIMITS))