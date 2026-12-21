"""Tests for the bronze writer and manifest. Everything is written to a temporary folder."""
import functools
import json
from datetime import datetime, timezone

import pytest

from f1platform import bronze, landing
from f1platform.bronze import build_bronze_path, fingerprint, read_manifest, write_bronze

FIXED_TIME = datetime(2024, 3, 2, 15, 30, 0, 123456, tzinfo=timezone.utc)


def test_build_bronze_path_layout(tmp_path):
    path = build_bronze_path("jolpica", "results", {"season": 2024}, FIXED_TIME, tmp_path)
    assert path == tmp_path / "jolpica" / "results" / "season=2024" / "20240302T153000_123456Z.json"


def test_fingerprint_ignores_key_order_but_not_values():
    assert fingerprint([{"a": 1, "b": 2}]) == fingerprint([{"b": 2, "a": 1}])
    assert fingerprint([{"a": 1}]) != fingerprint([{"a": 2}])


def test_write_bronze_saves_envelope_and_manifest_line(tmp_path):
    records = [{"driver": "VER"}, {"driver": "NOR"}]
    path = write_bronze(records, "openf1", "drivers", {"year": 2024, "session_key": 9472},
                        params={"session_key": 9472}, root=tmp_path)

    # 1. The file is in the right shelf and holds metadata + the untouched data.
    assert path.parent == tmp_path / "openf1" / "drivers" / "year=2024" / "session_key=9472"
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["data"] == records
    assert saved["metadata"]["record_count"] == 2
    assert saved["metadata"]["params"] == {"session_key": 9472}

    # 2. No half-written .tmp file is left behind.
    assert list(tmp_path.rglob("*.tmp")) == []

    # 3. Exactly one logbook line, pointing at the file.
    entries = read_manifest(tmp_path)
    assert len(entries) == 1
    assert entries[0]["file"] == path.relative_to(tmp_path).as_posix()
    assert entries[0]["data_sha256"] == fingerprint(records)
    assert entries[0]["bytes"] == path.stat().st_size


def test_writing_twice_keeps_both_files(tmp_path, monkeypatch):
    times = iter([FIXED_TIME, FIXED_TIME.replace(second=1)])  # two different moments
    monkeypatch.setattr(bronze, "utc_now", lambda: next(times))
    first = write_bronze([1], "jolpica", "races", {"season": 2024}, root=tmp_path)
    second = write_bronze([1], "jolpica", "races", {"season": 2024}, root=tmp_path)
    assert first != second and first.exists() and second.exists()
    assert len(read_manifest(tmp_path)) == 2


def test_never_overwrites_an_existing_file(tmp_path, monkeypatch):
    monkeypatch.setattr(bronze, "utc_now", lambda: FIXED_TIME)  # freeze the clock
    write_bronze([1], "jolpica", "races", {"season": 2024}, root=tmp_path)
    with pytest.raises(FileExistsError):
        write_bronze([2], "jolpica", "races", {"season": 2024}, root=tmp_path)
    assert len(read_manifest(tmp_path)) == 1  # the failed write left no logbook line


def test_read_manifest_on_empty_bronze(tmp_path):
    assert read_manifest(tmp_path) == []


def test_land_jolpica_season_writes_one_file_per_endpoint(tmp_path, monkeypatch):
    # Fake extractors instead of the real API, and the temp folder instead of data/bronze.
    fake_endpoints = {"results": lambda client, season: [{"round": "1"}],
                      "drivers": lambda client, season: []}
    monkeypatch.setattr(landing, "JOLPICA_SEASON_ENDPOINTS", fake_endpoints)
    monkeypatch.setattr(landing, "write_bronze", functools.partial(write_bronze, root=tmp_path))

    paths = landing.land_jolpica_season(client=None, season=2024)

    assert [p.parent.parent.name for p in paths] == ["results", "drivers"]
    assert [e["record_count"] for e in read_manifest(tmp_path)] == [1, 0]