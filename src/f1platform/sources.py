"""Which source holds the detailed timing (laps, tyres, pit stops) of a season?"""

FIRST_OPENF1_SEASON = 2023      # OpenF1 has nothing older


def timing_source(season: int) -> str:
    """The silver folder to read: "fastf1" up to 2022, "openf1" from 2023.
    Both have the same tables, the same columns and F1's own session_key."""
    return "openf1" if season >= FIRST_OPENF1_SEASON else "fastf1"
