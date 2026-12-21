"""Shared test helpers. pytest loads this file automatically before any test."""
import pytest
import requests

from fakes import FakeClock


@pytest.fixture(autouse=True)
def no_internet(monkeypatch):
    """Safety net: if any test tries to use the real internet, fail loudly."""
    def refuse(*args, **kwargs):
        raise RuntimeError("A test tried to use the internet! Use a fake instead.")
    monkeypatch.setattr(requests.Session, "send", refuse)


@pytest.fixture
def fake_clock():
    return FakeClock()