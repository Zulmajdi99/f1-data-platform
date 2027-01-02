"""Tests for the online page: its small tables, and its short list of packages."""
import importlib.util
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ONLINE = Path(__file__).resolve().parents[1] / "online"


@pytest.fixture
def make_tables():
    """online/ is not a package, so we load the file by its path."""
    spec = importlib.util.spec_from_file_location("make_tables", ONLINE / "make_tables.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_only_what_the_page_needs_goes_online(make_tables, monkeypatch, tmp_path):
    laps = pd.DataFrame({"season": [2025, 2026], "round": [1, 1]})
    results = laps.assign(driver_id="a", finish_position=1, grid=5)
    laps.to_parquet(tmp_path / "tracks.parquet")
    monkeypatch.setattr(make_tables, "read_laps", lambda: laps)
    monkeypatch.setattr(make_tables, "read_pre_race", lambda: results)
    monkeypatch.setattr(make_tables, "TRACK_LAPS_PATH", tmp_path / "tracks.parquet")
    monkeypatch.setattr(make_tables, "FOLDER", tmp_path)
    for name in make_tables.WITH_2026:
        laps.to_parquet(tmp_path / f"{name}.parquet")
    sizes = make_tables.make_tables(tmp_path / "features")
    assert sorted(sizes) == ["champions.parquet", "championship.parquet", "laps.parquet", "next_both.parquet",
                             "next_chances.parquet", "next_test.parquet", "podiums.parquet",
                             "pre_race.parquet", "season_drivers.parquet",
                             "season_qualifying.parquet", "season_races.parquet",
                             "season_results.parquet", "season_standings.parquet",
                             "sim_results.parquet", "sim_rules.parquet", "sim_story.parquet",
                             "surprises.parquet", "team_pace.parquet", "teammate_gaps.parquet",
                             "track_laps.parquet"]
    for name in ("laps", "pre_race"):           # "Beat the teams" also plays 2026
        assert pd.read_parquet(tmp_path / "features" / f"{name}.parquet")["season"].max() == 2026
    assert "grid" not in pd.read_parquet(tmp_path / "features" / "pre_race.parquet")


def test_the_page_needs_no_other_packages():
    """If a new tab needs a new package, online/requirements.txt must get it too."""
    code = ("import sys\n"
            "from f1platform import driver_car, engineer, features, look, replay\n"
            "from f1platform import badges, diary_page, forecast_page, page_parts, seasons_page, title_page, tracks\n"
            "big = {'torch', 'mlflow', 'duckdb', 'psycopg', 'matplotlib', 'alembic'}\n"
            "sys.exit(', '.join(big & set(sys.modules)) or 0)\n")      # any name here = an error
    answer = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert answer.returncode == 0, answer.stderr


def test_the_online_door_opens_the_same_pages(monkeypatch):
    monkeypatch.setenv("F1_DATA_DIR", "")           # the door changes this, and pytest puts it back
    page = AppTest.from_file(str(ONLINE / "streamlit_app.py"), default_timeout=60).run()
    assert not page.exception
    assert len(page.title) == 1
    assert any("A learning project" in box.value for box in page.caption)
