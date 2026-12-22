"""Tests for the `silver-openf1` command. The real build is replaced by fakes."""
from f1platform import cli
from f1platform.checks import DataQualityError

COMMAND = ["silver-openf1", "--year", "2024", "--session-key", "9472"]


def test_success_returns_0(monkeypatch, capsys):
    built = {}

    def fake_build(year, session_key):
        built.update(year=year, session_key=session_key)
        return {"laps": cli.SILVER_ROOT / "openf1" / "laps" / "part.parquet"}

    monkeypatch.setattr(cli, "build_openf1_race", fake_build)
    assert cli.main(COMMAND) == 0
    assert built == {"year": 2024, "session_key": 9472}
    out = capsys.readouterr().out
    assert "Done: 1 silver tables written for OpenF1 session 9472" in out
    assert "openf1/laps/part.parquet" in out


def test_missing_bronze_returns_1_and_says_what_to_run(monkeypatch, capsys):
    def fake_build(year, session_key):
        raise FileNotFoundError("No bronze files in somewhere")

    monkeypatch.setattr(cli, "build_openf1_race", fake_build)
    assert cli.main(COMMAND) == 1
    assert "python -m f1platform openf1 --year 2024 --session-key 9472" in capsys.readouterr().out


def test_quality_failure_returns_1(monkeypatch, capsys):
    def fake_build(year, session_key):
        raise DataQualityError("1 check(s) failed: ['laps -> drivers']")

    monkeypatch.setattr(cli, "build_openf1_race", fake_build)
    assert cli.main(COMMAND) == 1
    assert "Quality gate FAILED" in capsys.readouterr().out


def test_whole_year_reports_failures(monkeypatch, capsys):
    monkeypatch.setattr(cli, "build_openf1_year", lambda year: ([9472], {9480: "1 check(s) failed"}))
    assert cli.main(["silver-openf1", "--year", "2024"]) == 1
    out = capsys.readouterr().out
    assert "1 races built | 1 stopped by the quality gate" in out
    assert "9480: 1 check(s) failed" in out


def test_whole_year_without_bronze_says_what_to_run(monkeypatch, capsys):
    monkeypatch.setattr(cli, "build_openf1_year", lambda year: ([], {}))
    assert cli.main(["silver-openf1", "--year", "2030"]) == 1
    assert "openf1-sync --year 2030" in capsys.readouterr().out
