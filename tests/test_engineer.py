"""Tests for the engineer's corner. The small circuit is made up, so we can check the sums."""
import numpy as np
import pandas as pd
import pytest
from test_luck import make_luck
from test_pit_stops import make_laps
from test_strategy import make_circuit

from f1platform import engineer, strategy
from f1platform.pit_wall import plan_seconds


def test_the_window_is_every_lap_that_costs_little():
    circuit = make_circuit(wear=0.1)
    best = strategy.all_strategies(circuit).set_index("tyres").loc["MEDIUM - HARD"]
    (first, last), = engineer.pit_windows(circuit, ["MEDIUM", "HARD"], best["stop_laps"])
    curve = strategy.one_stop_curve(circuit, "MEDIUM", "HARD")
    good = curve[curve < engineer.WINDOW].index
    assert (first, last) == (good.min(), good.max())


def test_two_stops_have_two_windows():
    windows = engineer.pit_windows(make_circuit(wear=0.1), ["SOFT", "MEDIUM", "HARD"], [8, 18])
    assert len(windows) == 2
    assert windows[0][1] < windows[1][1]


def test_a_longer_race_does_not_make_the_tyres_stronger():
    circuit = make_circuit()
    longer = engineer.other_length(circuit, 60)
    assert longer.race_laps == 60
    assert (longer.tyres["longest"] * 60).tolist() == pytest.approx(
        (circuit.tyres["longest"] * 30).tolist())
    assert engineer.other_length(circuit, 20).tyres["longest"].max() == 1


def test_start_on_another_tyre_keeps_the_speed():
    circuit = make_circuit(wear=0.1)
    table = strategy.all_strategies(circuit)
    hard = engineer.start_on(table, circuit.race_laps, "HARD")
    assert hard["tyres"].str.startswith("HARD").all()
    old = table[table["tyres"].str.contains("HARD")].iloc[0]
    new = hard.iloc[0]
    assert plan_seconds(circuit, new["tyres"].split(" - "), new["stop_laps"]) == pytest.approx(
        plan_seconds(circuit, old["tyres"].split(" - "), old["stop_laps"]))
    none = engineer.start_on(table[table["tyres"] == "MEDIUM - HARD"], 30, "SOFT")
    assert none.empty


def test_until_when_is_the_softer_tyre_faster():
    circuit = make_circuit(wear=0.1)        # soft: 0.3 s faster, but wears 0.03 s per lap more
    assert engineer.faster_until(circuit, "SOFT", "MEDIUM") in (9, 10)
    circuit.tyres.loc["SOFT", "start"] = 0.5
    assert engineer.faster_until(circuit, "SOFT", "MEDIUM") is None


def test_the_radio_knows_the_window():
    circuit, tyres = make_circuit(wear=0.1), ["MEDIUM", "HARD"]
    stop = strategy.one_stop_curve(circuit, *tyres).idxmin()
    first, _ = engineer.pit_windows(circuit, tyres, [stop])[0]

    def says(lap, safety_car=False):
        return " ".join(engineer.radio_messages(circuit, make_luck(), tyres, [stop], lap,
                                                safety_car))

    assert "opens in 1 lap," in says(first - 1)
    assert "window is open" in says(first)
    assert "box, box" in says(stop)
    assert "Safety car" in says(stop - 1, safety_car=True)
    assert "finished" in says(28)


def test_the_windows_are_checked_with_earlier_seasons_only(monkeypatch):
    seen = []
    real_learn = engineer.learn
    monkeypatch.setattr(engineer, "learn", lambda past: seen.append(past["season"].max())
                        or real_learn(past).__class__(**{
                            **vars(real_learn(past)), "tyres": make_circuit().tyres}))
    table = engineer.check_windows(make_laps(), seasons=(2023, 2024))
    assert seen == [2022, 2023]
    inside = table["stop"].between(table["first"], table["last"])
    assert table["inside"].equals(inside)
    assert ((table["laps_early"] > 0) | (table["laps_late"] > 0)).equals(~inside)


def test_the_risk_goes_from_good_to_bad():
    played = pd.DataFrame({"safe": np.full(100, 1.0), "gamble": np.linspace(0, 20, 100)})
    table = engineer.risk_table(played).set_index("strategy")
    assert table.index[0] == "safe"
    assert (table["good_day"] <= table["usual_day"]).all()
    assert (table["usual_day"] <= table["bad_day"]).all()


def test_a_track_without_a_dry_race_gets_the_average():
    known = strategy.learn(make_laps())
    tracks = engineer.hungry_tracks(known, {"test": "Test", "sepang": "Sepang"}).set_index("track")
    assert tracks.loc["Sepang", "races"] == 0 and tracks.loc["Test", "races"] > 0
    assert tracks.loc["Sepang", "wear"] == pytest.approx(known.wear["wear"].mean())


def test_a_guess_gets_no_place_in_the_ranking():
    known = strategy.learn(make_laps())
    known.wear.loc[0, "wear"] -= 10
    names = {"test": "Test", "sepang": "Sepang", "istanbul": "Istanbul"}
    tracks = engineer.hungry_tracks(known, names)
    assert tracks["track"].tolist() == ["Test", "Istanbul", "Sepang"]
    drawn = engineer.draw_tracks(tracks, "sepang").to_dict()
    rows = next(iter(drawn["datasets"].values()))
    assert [row["text"] for row in rows[1:]] == ["not measured yet"] * 2
    assert [row["wear"] for row in rows[1:]] == [0, 0]


def test_the_pictures_can_be_made():
    laps = make_laps()
    tracks = engineer.hungry_tracks(strategy.learn(laps), {"test": "Test Grand Prix"})
    assert tracks["track"].tolist() == ["Test Grand Prix"]
    assert engineer.draw_tracks(tracks, "test").to_dict()["layer"]
    curves = engineer.tyre_curves(make_circuit())
    assert engineer.draw_tyres(curves).to_dict()["encoding"]
    assert engineer.draw_risk(engineer.risk_table(pd.DataFrame({"a": [1.0, 2.0]}))).to_dict()
