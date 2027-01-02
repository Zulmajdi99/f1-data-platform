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
BADGES = FONT.with_name("team_badges.woff")          # the team badges, see badges.with_badge

# The name of a race -> its country. A country that we do not know gets no flag.
COUNTRIES = {
    "Abu Dhabi": "AE", "Australian": "AU", "Austrian": "AT", "Azerbaijan": "AZ", "Bahrain": "BH",
    "Bahrain Grand Prix in Malaysia": "MY", "Barcelona": "ES", "Belgian": "BE", "Brazilian": "BR",
    "British": "GB", "Canadian": "CA", "Chinese": "CN", "Dutch": "NL", "Emilia Romagna": "IT",
    "French": "FR", "Hungarian": "HU", "Italian": "IT", "Japanese": "JP", "Las Vegas": "US",
    "Mexico City": "MX", "Miami": "US", "Monaco": "MC", "Portuguese": "PT", "Qatar": "QA",
    "Russian": "RU", "Saudi Arabian": "SA", "Singapore": "SG", "Spanish": "ES", "Styrian": "AT",
    "São Paulo": "BR", "Turkish": "TR", "United States": "US",
    # from 2010 to 2020. The European Grand Prix moved around, so it gets the flag of Europe
    "70th Anniversary": "GB", "Eifel": "DE", "European": "EU", "German": "DE", "Indian": "IN",
    "Korean": "KR", "Malaysian": "MY", "Mexican": "MX", "Sakhir": "BH", "Tuscan": "IT",
    # from 1950 to 2009. Some races had the name of another country: here the place of the track counts
    "Argentine": "AR", "Caesars Palace": "US", "Dallas": "US", "Detroit": "US",
    "Indianapolis 500": "US", "Luxembourg": "DE", "Moroccan": "MA", "Pacific": "JP", "Pescara": "IT",
    "San Marino": "IT", "South African": "ZA", "Swedish": "SE", "Swiss": "CH",
    "United States Grand Prix West": "US"}

# The country of a track, in the words of Jolpica
PLACES = {
    "Argentina": "AR", "Australia": "AU", "Austria": "AT", "Azerbaijan": "AZ", "Bahrain": "BH",
    "Belgium": "BE", "Brazil": "BR", "Canada": "CA", "China": "CN", "France": "FR", "Germany": "DE",
    "Hungary": "HU", "India": "IN", "Italy": "IT", "Japan": "JP", "Korea": "KR", "Malaysia": "MY",
    "Mexico": "MX", "Monaco": "MC", "Morocco": "MA", "Netherlands": "NL", "Portugal": "PT",
    "Qatar": "QA", "Russia": "RU", "Saudi Arabia": "SA", "Singapore": "SG", "South Africa": "ZA",
    "Spain": "ES", "Sweden": "SE", "Switzerland": "CH", "Turkey": "TR", "UAE": "AE", "UK": "GB",
    "USA": "US"}

# The nationality of a driver or a team. Rhodesia does not exist any more, so it gets no flag.
PEOPLE = {
    "American": "US", "Argentine": "AR", "Australian": "AU", "Austrian": "AT", "Belgian": "BE",
    "Brazilian": "BR", "British": "GB", "Canadian": "CA", "Chilean": "CL", "Chinese": "CN",
    "Colombian": "CO", "Czech": "CZ", "Danish": "DK", "Dutch": "NL", "East German": "DE", "Finnish": "FI",
    "French": "FR", "German": "DE", "Hungarian": "HU", "Indian": "IN", "Indonesian": "ID",
    "Irish": "IE", "Italian": "IT", "Japanese": "JP", "Liechtensteiner": "LI", "Malaysian": "MY",
    "Mexican": "MX", "Monegasque": "MC", "New Zealander": "NZ", "Polish": "PL", "Portuguese": "PT",
    "Russian": "RU", "South African": "ZA", "Spanish": "ES", "Swedish": "SE", "Swiss": "CH",
    "Thai": "TH", "Uruguayan": "UY", "Venezuelan": "VE"}


def draw(country: str) -> str:
    """The two letters of a country as a flag: "IT" is the flag of Italy."""
    return "".join(chr(0x1F1E6 + ord(letter) - ord("A")) for letter in country)


def place_flag(country: str) -> str:
    """The flag of the country of a track."""
    return draw(PLACES.get(country, ""))


def people_flag(nationality: str) -> str:
    """The flag of a driver or a team."""
    return draw(PEOPLE.get(nationality, ""))


def flag(text: str) -> str:
    """The flag for the race in this text: "2026 Italian Grand Prix" or "Italian Grand Prix (Monza)".
    An unknown race gives an empty text."""
    race_name = re.sub(r"^\d+\.? +| \(.*\)$", "", text)
    country = COUNTRIES.get(race_name) or COUNTRIES.get(race_name.removesuffix(" Grand Prix"), "")
    return draw(country)


def with_flag(text: str) -> str:
    return f"{flag(text)} {text}".strip()


@cache
def style() -> str:
    """The fonts for the page: flags and team badges. All other letters keep their own font."""
    font, badges = (base64.b64encode(path.read_bytes()).decode() for path in (FONT, BADGES))
    return f"""<style>
@font-face {{ font-family: 'Round Flags'; src: url(data:font/woff2;base64,{font}) format('woff2');
             unicode-range: U+1F1E6-1F1FF; }}
@font-face {{ font-family: 'Team Badges'; src: url(data:font/woff;base64,{badges}) format('woff');
             unicode-range: U+F0000-F00FF; }}
.stApp [data-testid="stSelectbox"] *, [data-testid="stSelectboxVirtualDropdown"] *, .flag {{
    font-family: 'Round Flags', 'Team Badges', 'Source Sans', sans-serif; }}
.track {{ font-family: 'Chakra Petch', sans-serif; font-weight: 600; font-size: 2rem; }}
.track .flag {{ margin-right: .3rem; }}
</style>"""
