"""Tests for the small round flags."""
from pathlib import Path

import pandas as pd
import pytest

from f1platform import badges, flags

TABLES = Path(__file__).resolve().parents[1] / "online" / "tables" / "features"
ITALY, MALAYSIA = "\U0001F1EE\U0001F1F9", "\U0001F1F2\U0001F1FE"


@pytest.mark.parametrize("text", ["Italian Grand Prix", "2026 Italian Grand Prix",
                                  "16. Italian Grand Prix", "Italian Grand Prix (Monza)"])
def test_the_flag_is_found_in_every_kind_of_text(text):
    assert flags.with_flag(text) == f"{ITALY} {text}"


def test_sepang_gets_the_flag_of_malaysia():
    assert flags.flag("2026 Bahrain Grand Prix in Malaysia") == MALAYSIA


def test_an_unknown_race_gets_no_flag():
    assert flags.with_flag("2024 Test") == "2024 Test"


def test_every_race_of_the_page_has_a_flag():
    names = pd.read_parquet(TABLES / "championship.parquet")["race_name"].unique()
    assert [name for name in names if not flags.flag(name)] == []


def test_the_font_is_in_the_style():
    assert "data:font/woff2;base64," in flags.style()


def test_every_team_has_its_own_badge_in_the_font():
    ttlib = pytest.importorskip("fontTools.ttLib")
    found = ttlib.TTFont(flags.BADGES).getBestCmap()
    assert list(found.values()) == list(badges.TEAMS)     # a new team? Make the font again
    assert badges.with_badge("ferrari").endswith(" Ferrari") and len(badges.with_badge("ferrari")) == 9
    assert badges.with_badge("nobody") == badges.team_name("nobody")
