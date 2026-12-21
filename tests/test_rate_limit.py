"""Tests for the sliding-window rate limiter, using a fake clock (no real waiting)."""
import pytest

from f1platform import rate_limit
from f1platform.rate_limit import RateLimiter


@pytest.fixture
def clock(fake_clock, monkeypatch):
    # Inside rate_limit.py, "time" now means our fake clock.
    monkeypatch.setattr(rate_limit, "time", fake_clock)
    return fake_clock


def test_calls_under_the_limit_do_not_wait(clock):
    limiter = RateLimiter([(3, 1.0)])
    waits = [limiter.wait() for _ in range(3)]
    assert waits == [0.0, 0.0, 0.0]
    assert clock.sleeps == []


def test_one_call_too_many_waits_for_the_window(clock):
    limiter = RateLimiter([(3, 1.0)])
    for _ in range(3):
        limiter.wait()
    assert limiter.wait() == pytest.approx(1.0)  # 4th call waits 1 second


def test_old_calls_are_forgotten(clock):
    limiter = RateLimiter([(3, 1.0)])
    for _ in range(3):
        limiter.wait()
    clock.now += 5  # five seconds pass
    assert limiter.wait() == 0.0


def test_slowest_limit_wins_when_there_are_two(clock):
    limiter = RateLimiter([(2, 1.0), (3, 10.0)])  # 2 per second AND 3 per 10 seconds
    assert limiter.wait() == 0.0                    # t=0
    assert limiter.wait() == 0.0                    # t=0
    assert limiter.wait() == pytest.approx(1.0)     # per-second limit -> t=1
    assert limiter.wait() == pytest.approx(9.0)     # 10-second limit -> t=10


@pytest.mark.parametrize("limits", [rate_limit.JOLPICA_LIMITS, rate_limit.OPENF1_LIMITS])
def test_burst_limit_is_respected_for_real_api_limits(clock, limits):
    max_per_second = limits[0][0]
    limiter = RateLimiter(limits)
    for _ in range(max_per_second):
        assert limiter.wait() == 0.0
    assert limiter.wait() > 0  # one more in the same second must wait