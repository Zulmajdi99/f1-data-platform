"""Fake stand-ins for the clock and the internet, used by the tests."""
import requests


class FakeClock:
    """A pretend clock. sleep() moves time forward instantly instead of waiting."""

    def __init__(self):
        self.now = 1000.0
        self.sleeps = []  # every sleep we were asked to do, in order

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds




class FakeResponse:
    """Looks enough like a requests.Response for our code."""

    def __init__(self, status_code=200, json_data=None, headers=None, url="https://fake.test/x"):
        self.status_code = status_code
        self._json_data = json_data
        self.headers = headers or {}
        self.url = url

    def json(self):
        return self._json_data

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} Error", response=self)


class FakeSession:
    """Plays back a script of answers, one per .get() call, and records every call."""

    def __init__(self, answers):
        self.answers = list(answers)  # FakeResponse objects or exceptions to raise
        self.calls = []

    def get(self, url, params=None, timeout=None):
        self.calls.append({"url": url, "params": params, "timeout": timeout})
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer




class FakeApiClient:
    """Stands in for HttpClient in extractor tests: answers get_json() from a function."""

    def __init__(self, answer):
        self.answer = answer  # function(path, params) -> JSON data
        self.calls = []

    def get_json(self, path, params=None):
        self.calls.append((path, params))
        return self.answer(path, params)