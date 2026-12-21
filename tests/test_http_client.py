"""Tests for HttpClient: retries, backoff and errors, with a fake internet and fake clock."""
import pytest
import requests

from f1platform import http_client
from f1platform.http_client import USER_AGENT, HttpClient
from fakes import FakeResponse, FakeSession


@pytest.fixture
def clock(fake_clock, monkeypatch):
    monkeypatch.setattr(http_client, "time", fake_clock)
    # No random jitter in tests, so waits are exact: 1s, 2s, 4s.
    monkeypatch.setattr(http_client.random, "uniform", lambda a, b: 0.0)
    return fake_clock


def make_client(answers):
    """An HttpClient whose session is a FakeSession playing back `answers`."""
    client = HttpClient("https://fake.test/api/")
    client.session = FakeSession(answers)
    return client


def test_success_returns_json_and_builds_the_url(clock):
    client = make_client([FakeResponse(200, {"ok": True})])
    assert client.get_json("/seasons.json", params={"limit": 5}) == {"ok": True}
    call = client.session.calls[0]
    assert call["url"] == "https://fake.test/api/seasons.json"
    assert call["params"] == {"limit": 5}
    assert call["timeout"] == (5, 30)
    assert clock.sleeps == []


def test_user_agent_is_set():
    client = HttpClient("https://fake.test")
    assert client.session.headers["User-Agent"] == USER_AGENT


def test_server_error_then_success_retries_once(clock):
    client = make_client([FakeResponse(503), FakeResponse(200, [1, 2])])
    assert client.get_json("x") == [1, 2]
    assert len(client.session.calls) == 2
    assert clock.sleeps == [1.0]


def test_backoff_doubles_then_gives_up(clock):
    client = make_client([FakeResponse(500)] * 4)  # 1 try + 3 retries, all fail
    with pytest.raises(requests.HTTPError):
        client.get_json("x")
    assert len(client.session.calls) == 4
    assert clock.sleeps == [1.0, 2.0, 4.0]


def test_retry_after_header_is_respected(clock):
    client = make_client([FakeResponse(429, headers={"Retry-After": "60"}),
                          FakeResponse(200, {})])
    client.get_json("x")
    assert clock.sleeps == [60.0]


@pytest.mark.parametrize("status", [400, 401, 404])
def test_client_errors_are_not_retried(clock, status):
    client = make_client([FakeResponse(status)])
    with pytest.raises(requests.HTTPError):
        client.get_json("x")
    assert len(client.session.calls) == 1
    assert clock.sleeps == []


def test_connection_error_is_retried(clock):
    client = make_client([requests.ConnectionError("wifi down"), FakeResponse(200, "ok")])
    assert client.get_json("x") == "ok"
    assert clock.sleeps == [1.0]


def test_timeout_every_time_raises_after_all_retries(clock):
    client = make_client([requests.Timeout("too slow")] * 4)
    with pytest.raises(requests.Timeout):
        client.get_json("x")
    assert len(client.session.calls) == 4


def test_rate_limiter_is_asked_before_every_attempt(clock):
    class CountingLimiter:
        calls = 0

        def wait(self):
            self.calls += 1
            return 0.0

    limiter = CountingLimiter()
    client = make_client([FakeResponse(502), FakeResponse(502), FakeResponse(200, {})])
    client.rate_limiter = limiter
    client.get_json("x")
    assert limiter.calls == 3  # retries count against the limit too


def test_no_internet_safety_net_works():
    client = HttpClient("https://example.com")  # real session, no fake
    with pytest.raises(RuntimeError, match="internet"):
        client.get_json("anything")