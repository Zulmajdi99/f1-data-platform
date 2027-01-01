"""Tests for the track families. The laps are made up, so we can check the sums ourselves."""
import json
import subprocess
import sys
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest
import requests

from f1platform import cli, tracks
from fakes import FakeApiClient, FakeResponse

START = datetime(2024, 3, 2, 15, 0, tzinfo=UTC)


def make_readings(seconds=60, speed=180, radius=100):
    """A car that drives in a circle. 180 km/h = 50 metres per second."""
    clock = np.arange(-1, seconds + 1, 0.25)
    dates = [(START + timedelta(seconds=float(one))).isoformat() for one in clock]
    angle = speed / 3.6 * clock / radius
    car = pd.DataFrame({"date": dates, "speed": speed, "throttle": 100, "brake": 0})
    place = pd.DataFrame({"date": dates, "x": np.cos(angle) * radius * 10,
                          "y": np.sin(angle) * radius * 10})
    return car, place


def make_tracks():
    """Nine tracks: three fast ones, three with hard braking, three with slow corners."""
    rows = {}
    for number in range(3):
        rows[f"fast_{number}"] = [70 + number, 3, 5, 35 + number]
        rows[f"brake_{number}"] = [60 + number, 8, 6, 10 + number]
        rows[f"slow_{number}"] = [45 + number, 4, 18, 12 + number]
    return pd.DataFrame.from_dict(rows, orient="index", columns=tracks.CLUES).rename_axis(
        "circuit_id")


def test_the_force_in_a_corner():
    lap = tracks.make_track_lap(*make_readings(), START, 60)
    assert len(lap) == 240
    # speed x speed / radius = 50 x 50 / 100 = 25, and 25 / 9.81 = 2.55 g
    assert lap["corner_g"].iloc[10:-10].mean() == pytest.approx(2.55, abs=0.05)


def test_glitches_are_thrown_away():
    car, place = make_readings()
    car.loc[50, ["speed", "throttle"]] = [0, 104]
    assert tracks.make_track_lap(car, place, START, 60)["speed_kph"].min() == pytest.approx(180)


def test_count_the_hard_brakings():
    speed = [300] * 5 + [250, 150, 100] + [200] * 5 + [180, 160] + [250] * 5
    braking = [False] * 5 + [True] * 3 + [False] * 5 + [True] * 2 + [False] * 5
    lap = pd.DataFrame({"speed_kph": speed, "braking": braking})
    assert tracks.hard_brakings(lap) == 1           # the second one is only 40 km/h


def test_the_clues_of_a_track():
    lap = tracks.make_track_lap(*make_readings(speed=216), START, 60)      # above 200 km/h
    table = tracks.describe(lap.assign(circuit_id="circle"))
    assert table.loc["circle", "fast_corners"] > 95
    assert table.loc["circle", "slow_corners"] == 0
    assert table.loc["circle", "full_throttle"] == 100


def test_the_official_turns():
    assert len(tracks.TURNS) == 30
    assert min(tracks.TURNS, key=tracks.TURNS.get) == "red_bull_ring"
    assert max(tracks.TURNS, key=tracks.TURNS.get) == "jeddah"


def test_a_track_without_turns_is_not_in_the_picture():
    table = make_tracks().assign(turns=10.0, family="Fast tracks", track="x")
    table.loc["fast_0", "turns"] = None
    picture = tracks.draw_families(table, "fast_1", "turns", "Turns per lap").to_dict()
    (rows,) = picture["datasets"].values()
    assert len(rows) == 8


def test_fastf1_gives_the_same_lap_as_openf1():
    car, place = make_readings()
    theirs = pd.DataFrame({"Date": pd.to_datetime(car["date"], format="ISO8601", utc=True).dt.tz_localize(None),
                           "Speed": car["speed"], "Throttle": car["throttle"],
                           "Brake": car["brake"] > 50})
    where = pd.DataFrame({"Date": pd.to_datetime(place["date"], format="ISO8601", utc=True).dt.tz_localize(None),
                          "X": place["x"], "Y": place["y"]})
    ours = tracks.make_track_lap(car, place, START, 60)
    same = tracks.from_fastf1(theirs, where, pd.Timestamp(START).tz_localize(None), 60)
    pd.testing.assert_frame_equal(ours, same)


def test_an_old_track_is_downloaded_only_once(monkeypatch, tmp_path):
    monkeypatch.setattr(tracks.settings, "data_dir", tmp_path)
    saved = pd.DataFrame({"circuit_id": [*tracks.OLD_TRACKS, "monza"], "seconds": 0.0})
    assert set(tracks.download_old_laps(saved)["circuit_id"]) == set(tracks.OLD_TRACKS)


def test_the_old_tracks_never_ask_for_an_f1_account(monkeypatch):
    from fastf1 import _api
    asked = []
    monkeypatch.setattr(_api, "base_url", _api.base_url)     # back to normal after this test
    monkeypatch.setattr(_api.Cache, "requests_get",
                        lambda urls, **_: asked.extend(urls) or FakeResponse(404, {}))
    tracks.download_old_laps(pd.DataFrame({"circuit_id": list(tracks.OLD_TRACKS)}))
    _api.fetch_page("/static/2021/", "session_info")
    assert asked and all(url.startswith("https://livetiming-mirror.fastf1.dev") for url in asked)


def test_the_fastest_lap():
    laps = [{"lap_duration": None, "date_start": "a"}, {"lap_duration": 80, "date_start": None},
            {"lap_duration": 91, "date_start": "c"}, {"lap_duration": 90, "date_start": "d"}]
    assert tracks.fastest_lap(laps)["date_start"] == "d"
    assert tracks.fastest_lap([]) is None


def test_qualifying_belongs_to_the_next_race():
    sessions = pd.DataFrame({"session_key": [1, 2],
                             "date_start": ["2024-03-01T16:00:00+00:00",
                                            "2024-05-01T16:00:00+00:00"]})
    races = pd.DataFrame({"circuit_id": ["bahrain"], "openf1_start_utc": [pd.Timestamp(START)]})
    found = tracks.match_circuits(sessions, races)
    assert found[["session_key", "circuit_id"]].values.tolist() == [[1, "bahrain"]]


@pytest.fixture
def bronze(monkeypatch):
    """A bronze layer in memory."""
    shelf = {}

    def load(source, name, partitions):
        key = name + json.dumps(partitions)
        if key not in shelf:
            raise FileNotFoundError
        return None, None, shelf[key]

    def write(records, source, name, partitions, params=None):
        shelf[name + json.dumps(partitions)] = records

    monkeypatch.setattr(tracks, "load_latest", load)
    monkeypatch.setattr(tracks, "write_bronze", write)
    return shelf


def answer(path, params):
    car, place = make_readings()
    if path == "sessions":
        return [{"session_key": 7, "date_start": "2024-03-01T16:00:00+00:00"},
                {"session_key": 8, "date_start": "2024-03-08T16:00:00+00:00"}]
    if path == "laps" and params["session_key"] == 8:
        raise requests.HTTPError(response=FakeResponse(status_code=404))
    if path == "laps":
        return [{"session_key": 7, "driver_number": 1, "lap_duration": 60.0,
                 "date_start": START.isoformat()}]
    return (car if path == "car_data" else place).to_dict("records")


def test_download_only_once(bronze):
    races = pd.DataFrame({"circuit_id": ["bahrain", "jeddah"], "openf1_start_utc": [
        pd.Timestamp(START), pd.Timestamp(START) + pd.Timedelta(days=7)]})
    client = FakeApiClient(answer)
    first = tracks.download_fast_laps(client, races, seasons=(2024,))
    assert first["circuit_id"].unique().tolist() == ["bahrain"]     # jeddah has no laps
    calls = len(client.calls)
    assert calls == 5                           # sessions, 2 x laps, car_data, location
    second = tracks.download_fast_laps(client, races, seasons=(2024,))
    assert len(client.calls) == calls           # the second time everything is in bronze
    pd.testing.assert_frame_equal(first, second)


def test_a_new_track_does_not_change_the_families():
    """The families come from 2023 to 2025. Sepang (2026) only joins the closest one."""
    assert max(tracks.SEASONS) == 2025
    old = make_tracks()
    new = pd.concat([old, old.loc[["slow_1"]].rename(index={"slow_1": "sepang"}) * 3])
    families = tracks.make_families(new)
    pd.testing.assert_series_equal(families.drop("sepang"), tracks.make_families(old))
    assert tracks.look_alikes(old, "fast_0") == tracks.look_alikes(new, "fast_0")


def test_the_families_get_the_right_names():
    families = tracks.make_families(make_tracks())
    assert families[["fast_0", "fast_1", "fast_2"]].eq("Fast tracks").all()
    assert families[["brake_0", "brake_1", "brake_2"]].eq("Hard braking").all()
    assert families[["slow_0", "slow_1", "slow_2"]].eq("Slow corners").all()


def test_the_most_alike_track():
    alike = tracks.look_alikes(make_tracks(), "fast_0", how_many=2)
    assert alike == ["fast_1", "fast_2"]


def test_a_link_and_no_link():
    table = make_tracks()
    links = tracks.links_with_wear(table, table["fast_corners"] / 10, shuffles=200)
    assert links.loc["fast_corners", "link"] == pytest.approx(1)
    assert links.loc["fast_corners", "by_luck"] < 0.05
    assert links["by_luck"].between(0, 1).all()


def test_the_hidden_track_does_not_help_its_own_guess():
    families = pd.Series({"a": "x", "b": "x", "c": "y", "d": "y"})
    wear = pd.Series({"a": 9.0, "b": 1.0, "c": 2.0, "d": 3.0})
    guess = tracks.guess_new_track(families, wear)
    assert guess.loc["a", "all_tracks"] == 2
    assert guess.loc["a", "family"] == 1


def test_the_pictures_can_be_made():
    lap = tracks.make_track_lap(*make_readings(), START, 60)
    assert tracks.draw_map(lap).to_dict()["encoding"]
    table = make_tracks().assign(track="name", family="Fast tracks")
    assert tracks.draw_families(table, "fast_0").to_dict()["layer"]


def test_the_command_says_what_is_missing(monkeypatch, capsys):
    def missing():
        raise FileNotFoundError
    monkeypatch.setattr(tracks, "read_races", missing)
    assert cli.main(["tracks"]) == 1
    assert "python -m f1platform features" in capsys.readouterr().out


def test_the_other_commands_work_without_the_ml_packages():
    """Airflow runs the commands in a small image without scikit-learn, altair and friends."""
    code = ("import sys\n"
            "for name in ['sklearn', 'altair', 'streamlit', 'xgboost', 'torch', 'mlflow']:\n"
            "    sys.modules[name] = None\n"         # None = pretend it is not installed
            "import f1platform.cli\n")
    answer = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert answer.returncode == 0, answer.stderr
