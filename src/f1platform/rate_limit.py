"""Client-side rate limiting: never send more requests than an API allows."""

import logging  # NEW
import time
from collections import deque

logger = logging.getLogger(__name__)  # NEW

# (max calls, window in seconds). All limits in a list must be respected together.
JOLPICA_LIMITS = [(4, 1.0), (500, 3600.0)]
OPENF1_LIMITS = [(3, 1.0), (30, 60.0)]


class RateLimiter:
    """Sliding-window limiter that can enforce several limits at once.

    Example: RateLimiter([(4, 1.0), (500, 3600.0)]) = max 4 per second AND max 500 per hour.
    """

    def __init__(self, limits: list[tuple[int, float]]):
        self.limits = limits
        self._longest_window = max(window for _, window in limits)
        self._calls: deque[float] = deque()  # times of recent calls, oldest first

    def wait(self) -> float:
        """Sleep until a call is allowed, record it, and return how long we slept."""
        slept = 0.0
        while True:
            now = time.monotonic()
            # Forget calls that are too old to matter for any limit.
            while self._calls and now - self._calls[0] >= self._longest_window:
                self._calls.popleft()

            sleep_for = 0.0
            for max_calls, window in self.limits:
                recent = [t for t in self._calls if now - t < window]
                if len(recent) >= max_calls:
                    # Wait until enough old calls leave this window.
                    sleep_for = max(sleep_for, recent[-max_calls] + window - now)

            if sleep_for <= 0:
                self._calls.append(now)
                return slept
            logger.debug("Rate limit reached, sleeping %.2fs", sleep_for)  # NEW
            time.sleep(sleep_for)
            slept += sleep_for