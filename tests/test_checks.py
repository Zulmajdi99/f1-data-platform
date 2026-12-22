"""Tests for the data quality checks: each rule must pass clean data and catch bad data."""
import pandas as pd
import pytest

from f1platform import checks


def test_check_unique():
    df = pd.DataFrame({"round": [1, 1, 2], "driver_id": ["a", "b", "a"]})
    assert checks.check_unique(df, ["round", "driver_id"]) == []
    assert checks.check_unique(df, ["round"]) != []


def test_check_not_null():
    df = pd.DataFrame({"x": [1, None], "y": [1, 2]})
    assert checks.check_not_null(df, ["y"]) == []
    assert checks.check_not_null(df, ["x"]) != []


def test_check_between_ignores_empty_values():
    df = pd.DataFrame({"position": pd.array([1, 20, None], dtype="Int64")})
    assert checks.check_between(df, "position", 1, 40) == []
    assert checks.check_between(df, "position", 1, 10) != []


def test_check_group_size():
    df = pd.DataFrame({"round": [1] * 19 + [2] * 20})
    assert checks.check_group_size(df, ["round"], 10, 40) == []
    assert checks.check_group_size(df, ["round"], 20, 20) != []   # round 1 has only 19


def test_check_exists_in_finds_orphans():
    results = pd.DataFrame({"driver_id": ["a", "ghost"]})
    drivers = pd.DataFrame({"driver_id": ["a", "b"]})
    assert checks.check_exists_in(results, "driver_id", drivers, "driver_id") != []
    assert checks.check_exists_in(drivers.head(1), "driver_id", drivers, "driver_id") == []


def test_check_one_winner():
    ok = pd.DataFrame({"season": [2024] * 2, "round": [1, 1], "position": [1, 2]})
    two_winners = ok.assign(position=[1, 1])
    assert checks.check_one_winner(ok) == []
    assert checks.check_one_winner(two_winners) != []


def test_check_rounds_complete():
    assert checks.check_rounds_complete(pd.DataFrame({"season": [2024] * 3, "round": [1, 2, 3]})) == []
    assert checks.check_rounds_complete(pd.DataFrame({"season": [2024] * 2, "round": [1, 3]})) != []


def test_raise_if_failed():
    checks.raise_if_failed({"rule": []})   # all passed: no error
    with pytest.raises(checks.DataQualityError):
        checks.raise_if_failed({"rule": ["something wrong"]})
