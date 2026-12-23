"""Tests for the `warehouse` command. The database and the load are replaced by fakes."""
import pytest
from sqlalchemy.exc import OperationalError, ProgrammingError

from f1platform import cli
from f1platform.database import DatabaseNotConfiguredError


@pytest.fixture
def fake_load(monkeypatch):
    """A load that always works, for seasons 2023 and 2024. Remembers which seasons were asked."""
    asked = []

    def load(engine, seasons):
        asked.extend(seasons)
        return {"dim_team": 1}, {season: {"fact_lap": 100} for season in seasons}

    monkeypatch.setattr(cli, "make_engine", lambda: "engine")
    monkeypatch.setattr(cli, "seasons_in_silver", lambda: [2023, 2024])
    monkeypatch.setattr(cli, "load_warehouse", load)
    monkeypatch.setattr(cli, "check_warehouse", lambda engine, seasons: {"laps match": []})
    return asked


def test_without_a_season_everything_is_loaded(fake_load, capsys):
    assert cli.main(["warehouse"]) == 0
    assert fake_load == [2023, 2024]
    assert "PASS  laps match" in capsys.readouterr().out


def test_one_season(fake_load):
    assert cli.main(["warehouse", "--season", "2024"]) == 0
    assert fake_load == [2024]


def test_a_difference_with_silver_returns_1(fake_load, monkeypatch, capsys):
    monkeypatch.setattr(cli, "check_warehouse", lambda engine, seasons: {"laps match": ["99 rows"]})
    assert cli.main(["warehouse"]) == 1
    assert "FAIL  laps match" in capsys.readouterr().out


@pytest.mark.parametrize(("error", "advice"), [
    (DatabaseNotConfiguredError("Add F1_DB_PASSWORD"), "F1_DB_PASSWORD"),
    (OperationalError("SELECT 1", {}, Exception("refused")), "Is it running"),
    (ProgrammingError("SELECT 1", {}, Exception("no such table")), "alembic upgrade head"),
    (FileNotFoundError("results/season=2024"), "missing in silver"),
])
def test_every_problem_gives_advice(fake_load, monkeypatch, capsys, error, advice):
    def fail(engine, seasons):
        raise error

    monkeypatch.setattr(cli, "load_warehouse", fail)
    assert cli.main(["warehouse"]) == 1
    assert advice in capsys.readouterr().out
