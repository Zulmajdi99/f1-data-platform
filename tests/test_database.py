"""Tests for the database address. They never connect to a real database."""
import pytest

from f1platform.database import DatabaseNotConfiguredError, database_url
from f1platform.settings import Settings


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    for name in ("HOST", "PORT", "NAME", "USER", "PASSWORD"):
        monkeypatch.delenv(f"F1_DB_{name}", raising=False)


def test_address_is_built_from_the_settings():
    url = database_url(Settings(_env_file=None, db_password="secret"))
    assert (url.host, url.port, url.database, url.username) == ("localhost", 5432, "f1", "f1_user")
    assert url.password == "secret"


def test_missing_password_gives_a_clear_message():
    with pytest.raises(DatabaseNotConfiguredError, match="F1_DB_PASSWORD"):
        database_url(Settings(_env_file=None))


def test_empty_password_counts_as_missing():
    with pytest.raises(DatabaseNotConfiguredError):
        database_url(Settings(_env_file=None, db_password=""))


def test_password_is_hidden_when_printed():
    config = Settings(_env_file=None, db_password="secret")
    assert "secret" not in repr(config)
    assert "secret" not in str(database_url(config))
