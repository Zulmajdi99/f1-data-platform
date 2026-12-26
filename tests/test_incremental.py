"""Tests for incremental loading. A fake OpenF1 answers; bronze is a temporary folder."""
import functools
from datetime import UTC, datetime, timedelta

import pytest
import requests

from f1platform import bronze, cli, incremental, landing
from f1platform.landing import OPENF1_SESSION_ENDPOINTS
from fakes import FakeApiClient

NOW = datetime(2024, 6, 1, tzinfo=UTC)


def race(key, day, **extra):
    return {"session_key": key, "location": f"City{key}", "date_start": f"{day}T15:00:00+00:00",
            "date_end": f"{day}T17:00:00+00:00", **extra}


CALENDAR = [race(2, "2024-03-09"), race(1, "2024-03-02"), race(3, "2024-12-08")]   # 3 = future


def entries(key, endpoints, record_count=5):
    return [{"source": "openf1", "endpoint": e, "record_count": record_count,
             "partitions": {"year": 2024, "session_key": key}} for e in endpoints]


def missing_keys(calendar, manifest):
    return [r["session_key"] for r in incremental.find_missing_races(calendar, manifest, NOW)]


# ---------- the shopping list ----------

def test_empty_bronze_needs_every_finished_race_oldest_first():
    assert missing_keys(CALENDAR, []) == [1, 2]


def test_complete_race_is_skipped():
    assert missing_keys(CALENDAR, entries(1, OPENF1_SESSION_ENDPOINTS)) == [2]


def test_half_landed_race_stays_on_the_list():
    assert missing_keys(CALENDAR, entries(1, ["drivers", "laps"])) == [1, 2]


def test_cancelled_race_is_skipped():
    assert missing_keys([race(1, "2024-03-02", is_cancelled=True)], []) == []


@pytest.mark.parametrize("endpoint, still_missing", [("laps", True), ("pit", False)])
def test_empty_answers(endpoint, still_missing):
    others = [e for e in OPENF1_SESSION_ENDPOINTS if e != endpoint]
    manifest = entries(1, others) + entries(1, [endpoint], record_count=0)
    assert (1 in missing_keys(CALENDAR, manifest)) == still_missing


def test_other_manifest_lines_are_ignored():
    manifest = [
        {"source": "jolpica", "endpoint": "results", "record_count": 1, "partitions": {"season": 2024}},
        {"source": "openf1", "endpoint": "sessions", "record_count": 24, "partitions": {"year": 2024}}]
    assert incremental.landed_endpoints(manifest) == {}


# ---------- the whole sync ----------

@pytest.fixture
def world(tmp_path, monkeypatch):
    """A temporary bronze folder, a clock that moves 1 second per look, and a fake OpenF1."""
    ticks = iter(range(100_000))
    clock = lambda: NOW + timedelta(seconds=next(ticks))  # noqa: E731
    monkeypatch.setattr(bronze, "utc_now", clock)
    monkeypatch.setattr(incremental, "utc_now", clock)
    write = functools.partial(bronze.write_bronze, root=tmp_path)
    monkeypatch.setattr(landing, "write_bronze", write)
    monkeypatch.setattr(incremental, "write_bronze", write)
    monkeypatch.setattr(incremental, "read_manifest", functools.partial(bronze.read_manifest, tmp_path))

    broken = set()   # session keys for which the fake API fails

    def answer(path, params):
        if path == "sessions":
            return CALENDAR
        if params["session_key"] in broken:
            raise requests.ConnectionError("internet went away")
        return [{"session_key": params["session_key"]}]

    client = FakeApiClient(answer)
    client.broken = broken
    return client


def keys(races):
    return [r["session_key"] for r in races]


def test_second_run_downloads_no_race_again(world):
    assert keys(incremental.sync_openf1_races(world, 2024)["landed"]) == [1, 2]
    world.calls.clear()
    assert incremental.sync_openf1_races(world, 2024)["missing"] == []
    assert [path for path, _ in world.calls] == ["sessions"]


def test_dry_run_and_limit(world):
    assert keys(incremental.sync_openf1_races(world, 2024, dry_run=True)["missing"]) == [1, 2]
    assert [path for path, _ in world.calls] == ["sessions"]
    assert keys(incremental.sync_openf1_races(world, 2024, limit=1)["landed"]) == [1]
    assert keys(incremental.sync_openf1_races(world, 2024, dry_run=True)["missing"]) == [2]


def test_one_failed_race_does_not_stop_the_others(world):
    world.broken.add(1)
    result = incremental.sync_openf1_races(world, 2024)
    assert (keys(result["landed"]), keys(result["failed"])) == ([2], [1])
    world.broken.clear()   # internet is back: only the failed race is fetched
    assert keys(incremental.sync_openf1_races(world, 2024)["landed"]) == [1]


def test_command_exit_codes(world, monkeypatch, capsys):
    monkeypatch.setattr(cli, "make_openf1_client", lambda: world)
    world.broken.add(2)
    assert cli.main(["openf1-sync", "--year", "2024"]) == 1
    assert "FAILED 2 City2" in capsys.readouterr().out
    world.broken.clear()
    assert cli.main(["openf1-sync", "--year", "2024"]) == 0
    assert "still missing: 0" in capsys.readouterr().out


# ---------- has the season started? ----------

@pytest.mark.parametrize(("calendar", "started"), [
    (CALENDAR, True),
    ([race(3, "2024-12-08")], False),                          # only a race in the future
    ([race(1, "2024-03-02", is_cancelled=True)], False),
    ([], False),
])
def test_season_has_started(tmp_path, calendar, started):
    bronze.write_bronze(calendar, "openf1", "sessions", {"year": 2024}, root=tmp_path)
    assert incremental.season_has_started(2024, NOW, tmp_path) is started


def test_without_a_calendar_the_normal_errors_speak(tmp_path):
    assert incremental.season_has_started(2024, NOW, tmp_path) is True


@pytest.mark.parametrize("command", [["silver-openf1", "--year", "2027"],
                                     ["crosswalk", "--season", "2027"],
                                     ["warehouse", "--season", "2027"]])
def test_before_the_first_race_the_command_is_skipped(monkeypatch, capsys, command):
    monkeypatch.setattr(cli, "season_has_started", lambda season: False)
    assert cli.main(command) == 99
    assert "No race has finished in 2027 yet" in capsys.readouterr().out
