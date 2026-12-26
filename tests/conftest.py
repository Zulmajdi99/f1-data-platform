"""Shared test helpers. pytest loads this file automatically before any test."""
import smtplib

import pytest
import requests

from f1platform import logbook
from f1platform.database import DatabaseNotConfiguredError
from fakes import FakeClock


@pytest.fixture(autouse=True)
def no_internet(monkeypatch):
    """Safety net: if any test tries to use the real internet, fail loudly."""
    def refuse(*args, **kwargs):
        raise RuntimeError("A test tried to use the internet! Use a fake instead.")
    monkeypatch.setattr(requests.Session, "send", refuse)
    monkeypatch.setattr(smtplib, "SMTP_SSL", refuse)          # and no real emails


@pytest.fixture
def fake_clock():
    return FakeClock()


@pytest.fixture(autouse=True)
def no_logbook(monkeypatch):
    """Tests must never write in the real logbook. This acts as if there is no database password."""
    def refuse():
        raise DatabaseNotConfiguredError("switched off in the tests")
    monkeypatch.setattr(logbook, "make_engine", refuse)
