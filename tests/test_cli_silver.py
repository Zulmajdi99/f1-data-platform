"""Tests for the `silver` command. The real silver build is replaced by fakes."""
import pytest

from f1platform import cli
from f1platform.checks import DataQualityError


def test_parser_reads_silver_season_as_a_number():
    args = cli.build_parser().parse_args(["silver", "--season", "2024"])
    assert (args.command, args.season) == ("silver", 2024)


def test_silver_without_season_is_a_usage_error():
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["silver"])
    assert exit_info.value.code == 2


def test_silver_success_returns_0(monkeypatch, capsys):
    built = {}

    def fake_build(season):
        built["season"] = season
        return {"results": cli.SILVER_ROOT / "jolpica" / "results" / "season=2024" / "part.parquet"}

    monkeypatch.setattr(cli, "build_jolpica_season", fake_build)
    assert cli.main(["silver", "--season", "2024"]) == 0
    assert built == {"season": 2024}
    out = capsys.readouterr().out
    assert "Done: 1 silver tables written for Jolpica season 2024" in out
    assert "jolpica/results/season=2024/part.parquet" in out


def test_silver_without_bronze_returns_1(monkeypatch, capsys):
    def fake_build(season):
        raise FileNotFoundError("No bronze files in somewhere")

    monkeypatch.setattr(cli, "build_jolpica_season", fake_build)
    assert cli.main(["silver", "--season", "1800"]) == 1
    assert "python -m f1platform jolpica --season 1800" in capsys.readouterr().out


def test_silver_quality_failure_returns_1(monkeypatch, capsys):
    def fake_build(season):
        raise DataQualityError("1 check(s) failed: ['results -> drivers']")

    monkeypatch.setattr(cli, "build_jolpica_season", fake_build)
    assert cli.main(["silver", "--season", "2024"]) == 1
    assert "Quality gate FAILED" in capsys.readouterr().out
