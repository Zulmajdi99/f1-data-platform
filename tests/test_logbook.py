"""Tests for the logbook. They use a tiny SQLite database in memory, so PostgreSQL is not needed."""
import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.exc import OperationalError
from sqlalchemy.pool import StaticPool

from f1platform import cli, logbook
from f1platform.checks import DataQualityError, raise_if_failed
from f1platform.tables import log_check, log_run, metadata


@pytest.fixture
def engine(monkeypatch):
    """An empty logbook that exists only during one test."""
    engine = create_engine("sqlite://", poolclass=StaticPool)
    metadata.create_all(engine, tables=[log_run, log_check])
    monkeypatch.setattr(logbook, "make_engine", lambda: engine)
    monkeypatch.delenv("AIRFLOW_CTX_DAG_RUN_ID", raising=False)
    return engine


def rows(engine, table):
    with engine.connect() as connection:
        return connection.execute(select(table)).all()


def test_a_good_run_with_its_checks(engine):
    def work():
        assert rows(engine, log_run)[0].status == "running"      # signed in before the work starts
        raise_if_failed({"one winner": [], "points": []}, "jolpica", 2024)
        return 0

    assert logbook.run_logged("silver", 2024, work) == 0
    [run] = rows(engine, log_run)
    assert (run.command, run.season, run.status, run.message) == ("silver", 2024, "success", None)
    assert run.finished_at >= run.started_at
    assert run.airflow_run_id is None
    checks = rows(engine, log_check)
    assert [(c.run_key, c.rule, c.result) for c in checks] == [
        (run.run_key, "one winner", "pass"), (run.run_key, "points", "pass")]


def test_a_failed_check_is_written_down_too(engine, monkeypatch):
    def build(season):
        raise_if_failed({"one winner": [], "points": ["points: 1 value is 99"]}, "jolpica", season)

    monkeypatch.setattr(cli, "build_jolpica_season", build)
    assert cli.main(["silver", "--season", "2024"]) == 1
    [run] = rows(engine, log_run)
    assert run.status == "failed"
    assert "Quality gate FAILED" in run.message
    good, bad = rows(engine, log_check)
    assert (good.result, bad.result, bad.problems) == ("pass", "fail", "points: 1 value is 99")


@pytest.mark.parametrize("error", [ValueError("strange data"), KeyboardInterrupt()])
def test_a_crash_is_written_down_and_still_crashes(engine, error):
    def work():
        raise error

    with pytest.raises(type(error)):
        logbook.run_logged("jolpica", 2024, work)
    [run] = rows(engine, log_run)
    assert run.status == "failed"
    assert type(error).__name__ in run.message


def test_the_next_run_starts_with_an_empty_tray(engine):
    def bad_work():
        logbook.report_problem("oops")
        raise_if_failed({"points": ["too high"]}, "jolpica", 2024)

    with pytest.raises(DataQualityError):
        logbook.run_logged("silver", 2024, bad_work)
    logbook.run_logged("jolpica", 2024, lambda: 0)
    first, second = rows(engine, log_run)
    assert second.message is None
    assert [check.run_key for check in rows(engine, log_check)] == [first.run_key]


def test_a_run_by_airflow_can_be_recognised(engine, monkeypatch):
    monkeypatch.setenv("AIRFLOW_CTX_DAG_RUN_ID", "manual__2026-12-26")
    logbook.run_logged("silver", 2024, lambda: 0)
    assert rows(engine, log_run)[0].airflow_run_id == "manual__2026-12-26"


def test_the_work_goes_on_when_postgresql_is_off(monkeypatch, caplog):
    def refuse():
        raise OperationalError("SELECT 1", {}, Exception("refused"))

    monkeypatch.setattr(logbook, "make_engine", refuse)
    assert logbook.run_logged("silver", 2024, lambda: 0) == 0
    assert "not in the logbook" in caplog.text


def test_looking_is_not_logged(engine, monkeypatch):
    monkeypatch.setattr(cli, "read_manifest", lambda: [])
    assert cli.main(["manifest"]) == 0
    assert rows(engine, log_run) == []


def test_nothing_to_do_is_not_a_failure(engine):
    assert logbook.run_logged("crosswalk", 2027, lambda: logbook.SKIPPED) == 99
    assert rows(engine, log_run)[0].status == "success"
