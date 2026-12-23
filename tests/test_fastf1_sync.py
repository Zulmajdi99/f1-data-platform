"""Tests for the FastF1 downloader: raw bytes, retries, and a stop-anywhere restart."""
import pytest
import requests

from f1platform import fastf1_sync
from f1platform.bronze import read_manifest
from f1platform.cli import main
from f1platform.fastf1_sync import TELEMETRY_FILES, TIMING_FILES, sync_fastf1_races

RAW = b'\xef\xbb\xbf00:00:01.123{"Lap":1}\r\n00:01:30.456{"Lap":2}\r\n'


class FakeMirror:
    """Answers every address with the same raw file, except the broken ones."""

    def __init__(self, broken=(), content=RAW):
        self.broken, self.content, self.urls = broken, content, []

    def get(self, url, timeout=None):
        self.urls.append(url)
        response = requests.Response()
        response.status_code = 404 if any(text in url for text in self.broken) else 200
        response._content = self.content
        return response


@pytest.fixture(autouse=True)
def two_races(monkeypatch):
    calendar = [{"season": 2021, "round": n, "name": f"Race {n}", "path": f"/static/r{n}/"}
                for n in (1, 2)]
    monkeypatch.setattr(fastf1_sync, "race_calendar", lambda season: calendar)
    monkeypatch.setattr(fastf1_sync, "PAUSE_SECONDS", 0)


def test_files_are_saved_exactly_as_received(tmp_path):
    result = sync_fastf1_races(2021, limit=1, root=tmp_path, session=FakeMirror())
    assert len(result["landed"]) == 1
    entries = read_manifest(tmp_path)
    assert len(entries) == len(TIMING_FILES)
    assert entries[0]["partitions"] == {"season": 2021, "round": 1}
    assert entries[0]["record_count"] == 2
    assert all((tmp_path / entry["file"]).read_bytes() == RAW for entry in entries)


def test_second_run_downloads_nothing(tmp_path):
    sync_fastf1_races(2021, root=tmp_path, session=FakeMirror())
    mirror = FakeMirror()
    assert sync_fastf1_races(2021, root=tmp_path, session=mirror)["missing"] == []
    assert mirror.urls == []


def test_a_bad_file_does_not_stop_the_rest_and_is_retried_alone(tmp_path):
    result = sync_fastf1_races(2021, root=tmp_path, session=FakeMirror(broken=["r1/Weather"]))
    assert [race["round"] for race in result["landed"]] == [2]
    assert result["failed"][0][1] == "weather"
    mirror = FakeMirror()
    sync_fastf1_races(2021, root=tmp_path, session=mirror)
    assert len(mirror.urls) == 1 and mirror.urls[0].endswith("/static/r1/WeatherData.jsonStream")


@pytest.mark.parametrize("content", [b"", b"<html>Sorry</html>"])
def test_an_error_page_is_not_saved(tmp_path, content):
    result = sync_fastf1_races(2021, limit=1, root=tmp_path, session=FakeMirror(content=content))
    assert len(result["failed"]) == 1
    assert read_manifest(tmp_path) == []


def test_a_deleted_file_is_downloaded_again(tmp_path):
    sync_fastf1_races(2021, root=tmp_path, session=FakeMirror())
    (tmp_path / read_manifest(tmp_path)[0]["file"]).unlink()
    mirror = FakeMirror()
    sync_fastf1_races(2021, root=tmp_path, session=mirror)
    assert len(mirror.urls) == 1


def test_telemetry_only_when_asked(tmp_path):
    sync_fastf1_races(2021, root=tmp_path, session=FakeMirror())
    result = sync_fastf1_races(2021, dry_run=True, telemetry=True, root=tmp_path)
    assert result["missing"][0]["todo"] == list(TELEMETRY_FILES)


def test_command_dry_run(capsys, monkeypatch, tmp_path):
    monkeypatch.setattr(fastf1_sync.bronze, "BRONZE_ROOT", tmp_path)
    assert main(["fastf1-sync", "--season", "2021", "--dry-run"]) == 0
    assert "Races with missing files in 2021: 2" in capsys.readouterr().out
