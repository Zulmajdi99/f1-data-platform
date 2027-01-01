"""Small round flags of the countries where the races are.

A select box can only show text, no pictures. So the flags are letters: an emoji flag is really two
letters (I + T = the flag of Italy). Windows has no flag emojis and shows "IT", so we bring our own
tiny font with round flags. It is made from circle-flags (MIT licence, see the folder fonts).
"""
import base64
import re
from functools import cache
from pathlib import Path

FONT = Path(__file__).parent / "fonts" / "round_flags.woff2"

# The name of a race -> its country. A country that we do not know gets no flag.
COUNTRIES = {
    "Abu Dhabi": "AE", "Australian": "AU", "Austrian": "AT", "Azerbaijan": "AZ", "Bahrain": "BH",
    "Bahrain Grand Prix in Malaysia": "MY", "Barcelona": "ES", "Belgian": "BE", "Brazilian": "BR",
    "British": "GB", "Canadian": "CA", "Chinese": "CN", "Dutch": "NL", "Emilia Romagna": "IT",
    "French": "FR", "Hungarian": "HU", "Italian": "IT", "Japanese": "JP", "Las Vegas": "US",
    "Mexico City": "MX", "Miami": "US", "Monaco": "MC", "Portuguese": "PT", "Qatar": "QA",
    "Russian": "RU", "Saudi Arabian": "SA", "Singapore": "SG", "Spanish": "ES", "Styrian": "AT",
    "São Paulo": "BR", "Turkish": "TR", "United States": "US"}


def flag(text: str) -> str:
    """The flag for the race in this text: "2026 Italian Grand Prix" or "Italian Grand Prix (Monza)".
    An unknown race gives an empty text."""
    race_name = re.sub(r"^\d+\.? +| \(.*\)$", "", text)
    country = COUNTRIES.get(race_name) or COUNTRIES.get(race_name.removesuffix(" Grand Prix"), "")
    return "".join(chr(0x1F1E6 + ord(letter) - ord("A")) for letter in country)


def with_flag(text: str) -> str:
    return f"{flag(text)} {text}".strip()


@cache
def style() -> str:
    """The font for the page. It only has flags, so all other letters keep their own font."""
    font = base64.b64encode(FONT.read_bytes()).decode()
    return f"""<style>
@font-face {{ font-family: 'Round Flags'; src: url(data:font/woff2;base64,{font}) format('woff2');
             unicode-range: U+1F1E6-1F1FF; }}
.stApp [data-testid="stSelectbox"] *, [data-testid="stSelectboxVirtualDropdown"] *, .flag {{
    font-family: 'Round Flags', 'Source Sans', sans-serif; }}
.track {{ font-family: 'Chakra Petch', sans-serif; font-weight: 600; font-size: 2rem; }}
.track .flag {{ margin-right: .3rem; }}
</style>"""
