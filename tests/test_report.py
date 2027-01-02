"""Tests for the health report. They use small made-up tables, so PostgreSQL is not needed."""
import pandas as pd
import pytest
from sqlalchemy import create_engine, insert
from sqlalchemy.exc import OperationalError
from sqlalchemy.pool import StaticPool

from f1platform import cli, report
from f1platform.silver import write_silver
from f1platform.tables import dim_circuit, dim_race, log_check, log_run, metadata

NOW = pd.Timestamp("2026-12-27 12:00", tz="UTC")
RACE = {"season": 2024, "round": 16, "race_name": "Italian Grand Prix",
        "race_start_utc": pd.Timestamp("2024-09-01 13:00", tz="UTC"),
        "drivers": 20.0, "race_laps": 53.0, "usual_laps": 53.0, "pct_laps_found": 100.0,
        "pct_no_time": 0.0, "pct_no_tyre": 0.0, "stops_per_driver": 1.5,
        "middle_stop_seconds": 24.0}
SIZES = pd.DataFrame({"results": [20], "laps": [1050], "pit stops": [30]}, index=[2024])


def read(*runs):
    """Put runs in a small logbook and read them back. A run = (command, season, status)."""
    engine = create_engine("sqlite://", poolclass=StaticPool)
    metadata.create_all(engine, tables=[log_run, log_check])
    with engine.begin() as connection:
        for command, season, status, *message in runs:
            started = (NOW - pd.Timedelta(hours=5)).to_pydatetime()
            connection.execute(insert(log_run).values(
                command=command, season=season, status=status, started_at=started,
                finished_at=None if status == "running" else started,
                message=message[0] if message else None))
    return report.read_runs(engine)


@pytest.mark.parametrize(("runs", "still_open"), [
    ([("silver", 2024, "failed")], 1),
    ([("silver", 2024, "failed"), ("silver", 2024, "failed")], 1),          # counted once
    ([("silver", 2024, "failed"), ("silver", 2024, "success")], 0),         # repaired
    ([("silver", 2024, "success"), ("silver", 2024, "failed")], 1),         # broke again
    ([("silver", 2024, "failed"), ("silver", 2025, "success")], 1),         # another season
    ([("silver", 2024, "failed"), ("jolpica", 2024, "success")], 1),        # another command
    ([("warehouse", 2024, "failed"), ("warehouse", None, "success")], 0),   # all seasons
    ([("warehouse", None, "failed"), ("warehouse", 2024, "success")], 1),   # only one season
    ([("silver", 1999, "failed")], 0),                                      # practice
    ([("silver", 2024, "running")], 1),                                     # 5 hours: cut off
    ([], 0),
])
def test_only_unrepaired_failures_are_open(runs, still_open):
    found = report.open_problems(read(*runs), NOW)
    assert found["run_key"].size == still_open


def test_a_run_that_just_started_is_not_a_problem():
    runs = read(("silver", 2024, "running"))
    assert report.open_problems(runs, NOW - pd.Timedelta(hours=4)).empty


def page(*runs, **changes):
    races = pd.DataFrame([{**RACE, **changes}])
    return report.build_page(read(*runs), {1: ["points: 99 is too high"]}, races, SIZES, NOW)


def test_a_green_page():
    verdict, html = page(("warehouse", None, "success"))
    assert verdict == "Everything runs and no race looks strange"
    assert "1,050" in html


def test_a_yellow_page_names_the_race():
    verdict, html = page(("warehouse", None, "success"), race_laps=28.0)
    assert "1 race looks strange" in verdict
    assert "28 laps, usually 53" in html


def test_a_red_page_gives_the_reason():
    verdict, html = page(("silver", 2024, "failed", "Quality gate <FAILED>"), race_laps=28.0)
    assert verdict == "1 failed and not repaired yet"            # red is more urgent than yellow
    assert "Quality gate &lt;FAILED&gt;" in html                 # shown as text, not as HTML
    assert "points: 99 is too high" in html


def old_races(**changes):
    return pd.DataFrame([{"season": 2012, "round": 2, "race_name": "Malaysian Grand Prix",
                          "drivers": 24.0, "qualified": 24.0, **changes}])


@pytest.mark.parametrize(("changes", "expected"), [
    ({}, "Everything runs and no race looks strange"),
    ({"qualified": float("nan")}, "Everything runs. 1 race looks strange"),
])
def test_an_old_race_needs_results_and_qualifying(changes, expected):
    verdict, html = report.build_page(read(("warehouse", None, "success")), {}, pd.DataFrame([RACE]),
                                      SIZES, NOW, old_races(**changes))
    assert verdict == expected
    assert "2012 round 2, Malaysian Grand Prix" in html
    assert ("no qualifying" in html) == bool(changes)


def test_old_races_are_counted_from_the_files(tmp_path):
    assert report.read_old_races(tmp_path).empty
    season = {"season": 2012}
    for name, rows in (("races", [1, 2]), ("results", [1, 1, 2]), ("qualifying", [1, 1])):
        write_silver(pd.DataFrame({"season": 2012, "round": rows, "race_name": "Somewhere"}),
                     "jolpica", name, season, tmp_path / "silver")
    found = report.read_old_races(tmp_path).set_index("round")
    assert found["drivers"].tolist() == [2, 1]
    assert found.loc[1, "qualified"] == 2 and pd.isna(found.loc[2, "qualified"])


def test_a_missing_qualifying_is_normal_before_2003(tmp_path):
    for name in ("races", "results"):
        write_silver(pd.DataFrame({"season": [1957], "round": [1], "race_name": "Somewhere"}),
                     "jolpica", name, {"season": 1957}, tmp_path / "silver")
    found = report.read_old_races(tmp_path)
    assert found["qualified"].tolist() == [0] and report.old_yellow_cards(found) == {}


def test_postgresql_is_off(monkeypatch, capsys):
    def refuse():
        raise OperationalError("SELECT 1", {}, Exception("refused"))

    monkeypatch.setattr(cli, "make_engine", refuse)
    assert cli.main(["report"]) == 1
    assert "Is it running?" in capsys.readouterr().out


def test_the_whole_report_becomes_a_file(monkeypatch, tmp_path):
    """The real tables with one race; only the PostgreSQL-only query is replaced."""
    engine = create_engine("sqlite://", poolclass=StaticPool)
    metadata.create_all(engine)
    with pytest.raises(report.EmptyWarehouseError):
        report.make_report(engine, tmp_path / "health.html")

    with engine.begin() as connection:
        connection.execute(insert(dim_circuit).values(
            circuit_key=1, circuit_id="monza", circuit_name="Monza"))
        connection.execute(insert(dim_race).values(
            race_key=1, season=2024, round=16, race_name="Italian Grand Prix", circuit_key=1,
            race_date_local=RACE["race_start_utc"].date()))
    monkeypatch.setattr(report, "race_numbers", lambda engine, season: pd.DataFrame([RACE]))
    verdict = report.make_report(engine, tmp_path / "reports" / "health.html", tmp_path)
    assert verdict == "Everything runs and no race looks strange"
    html = (tmp_path / "reports" / "health.html").read_text(encoding="utf-8")
    assert "Italian Grand Prix" in html
