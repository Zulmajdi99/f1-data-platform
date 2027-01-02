"""The group "Results & history": schedule, results, standings, drivers, teams, tracks, champions.

The command

    python -m f1platform seasons

downloads the podiums and the champions (track_history.py), adds our own results since 1950, and
saves seven small tables. The page only reads those.

The standings: since 2010 we count the points ourselves. Before that, only the best results of a
driver counted, with other rules almost every season, so there we show the official list.
"""
from datetime import date, timedelta
from html import escape
from pathlib import Path

import altair as alt
import pandas as pd

from f1platform import badges, diary, look, track_history
from f1platform.driver_car import FOLDER, team_name
from f1platform.first_seasons import FIRST_TEAM_TITLE, STANDING_COLUMNS
from f1platform.flags import flag, people_flag, place_flag
from f1platform.forecast_page import TEAM_OF
from f1platform.history import HISTORY
from f1platform.pit_wall import TRACKS, track_name
from f1platform.season_forecast import NEXT, SPRINTS
from f1platform.silver import SILVER_ROOT, read_silver, silver_path
from f1platform.title_fight import WHO, season_table

RESULT_COLUMNS = ["season", "round", "event", "driver_id", "constructor_id", "car_number", "grid",
                  "position", "place", "position_text", "status", "laps", "race_time_ms", "points"]
TABLES = ["season_races", "season_results", "season_qualifying", "season_drivers", "season_standings",
          "podiums", "champions"]
EVENTS = {"Grand Prix": "grand prix", "Sprint": "sprint"}
PARTS = ["q1_seconds", "q2_seconds", "q3_seconds"]
NO_PLACE = {"R": "Out", "W": "No start", "D": "Disqualified", "E": "Excluded", "F": "Not qualified",
            "N": "Not classified"}

# Points that the judges took away from a team, but not from its drivers. We compared all standings
# from 2010 to 2026 with the official ones, and this is the only difference.
PENALTIES = {(2020, "racing_point"): 15}         # brake ducts copied from Mercedes
OWN_COUNT = 2010                        # from this season on we count the points ourselves
THREE_PARTS, ADDED_UP = 2006, 2005      # Q1, Q2 and Q3 since 2006; two laps added up in 2005
BARRIER = "barrier"                     # the line in a select box, not a real driver or team
NOT_STARTED = ["W", "F"]                # did not start, or was too slow in qualifying
OUT_OF_THE_LIST = {"D": "Disqualified", "E": "Excluded"}

# The calendar of 2027 (formula1.com, checked on 31 December 2026): race, track, and the Sunday.
# Las Vegas races on a Saturday. The races in the Middle East may still change.
CALENDAR = [
    ("Bahrain", "bahrain", "2027-03-14"), ("Saudi Arabian", "jeddah", "2027-03-21"),
    ("Australian", "albert_park", "2027-04-04"), ("Japanese", "suzuka", "2027-04-11"),
    ("Chinese", "shanghai", "2027-04-18"), ("Miami", "miami", "2027-05-02"),
    ("Canadian", "villeneuve", "2027-05-23"), ("Monaco", "monaco", "2027-06-06"),
    ("Portuguese", "portimao", "2027-06-20"), ("British", "silverstone", "2027-07-04"),
    ("Austrian", "red_bull_ring", "2027-07-11"), ("Belgian", "spa", "2027-07-25"),
    ("Hungarian", "hungaroring", "2027-08-01"), ("Italian", "monza", "2027-09-05"),
    ("Spanish", "madring", "2027-09-12"), ("Azerbaijan", "baku", "2027-09-26"),
    ("Turkish", "istanbul", "2027-10-03"), ("Singapore", "marina_bay", "2027-10-10"),
    ("United States", "americas", "2027-10-24"), ("Mexico City", "rodriguez", "2027-10-31"),
    ("São Paulo", "interlagos", "2027-11-07"), ("Las Vegas", "vegas", "2027-11-20"),
    ("Qatar", "losail", "2027-12-05"), ("Abu Dhabi", "yas_marina", "2027-12-12")]

# ---------- The seven small tables ----------


def seasons_there(root=HISTORY, silver_root=None) -> dict[int, Path]:
    """season -> the silver folder with its results: 1950 to 2020 in data/history, and the newer ones
    in data/silver. A season that we do not have is just missing, and 2027 joins by itself."""
    found = {}
    for folder in (root / "silver", silver_root or SILVER_ROOT):
        for shelf in folder.glob("jolpica/results/season=*"):
            found[int(shelf.name.split("=")[1])] = folder
    return dict(sorted(found.items()))


def make_tables(root=HISTORY, silver_root=None) -> dict[str, pd.DataFrame]:
    """Results, standings, podiums and champions since 1950."""
    seasons = seasons_there(root, silver_root)
    if not seasons:
        raise FileNotFoundError(2, "No results yet", str(silver_root or SILVER_ROOT))

    def read(name):
        """One table of all seasons. The first seasons had no sprints, and no qualifying in Jolpica."""
        parts = [read_silver("jolpica", name, {"season": season}, folder).assign(season=season)
                 for season, folder in seasons.items()
                 if silver_path("jolpica", name, {"season": season}, folder).exists()]
        parts = [part for part in parts if len(part)]
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=STANDING_COLUMNS)
    results = pd.concat([read("results").assign(event="grand prix"),
                         read("sprint").assign(event="sprint")], ignore_index=True)
    # Jolpica also gives a retired car a position. It is only a place if position_text is a number.
    a_place = results["position_text"].str.isdigit()
    results["place"] = results["position"].where(a_place).astype("float64")
    people = read("drivers")
    drove = results[["season", "driver_id"]].drop_duplicates()     # not the Friday test drivers
    people = people.merge(drove, on=["season", "driver_id"]).sort_values("season")
    people = people.drop_duplicates("driver_id", keep="last")
    people["name"] = people["given_name"] + " " + people["family_name"]
    races = read("races")[["season", "round", "race_name", "circuit_id", "race_date_local"]]
    qualifying = read("qualifying")[["season", "round", "driver_id", "constructor_id", "position",
                                     *PARTS]]
    return {"season_races": races, "season_results": results[RESULT_COLUMNS],
            "season_qualifying": qualifying,
            "season_drivers": people[["driver_id", "name", "nationality", "date_of_birth"]],
            "season_standings": read("standings"),
            "podiums": track_history.read_podiums(root),
            "champions": track_history.read_champions(root)}


def read_tables(folder=None) -> dict[str, pd.DataFrame]:
    return {name: pd.read_parquet((folder or FOLDER) / f"{name}.parquet") for name in TABLES}


# ---------- Small helpers ----------


def day(moment) -> str:
    """8 Mar"""
    moment = pd.Timestamp(moment)
    return f"{moment.day} {moment:%b}"


def clock(milliseconds: float) -> str:
    """4986801 -> 1:23:06.801, and nothing if there is no time."""
    if pd.isna(milliseconds):
        return ""
    minutes, left = divmod(int(milliseconds), 60_000)
    return f"{minutes // 60}:{minutes % 60:02}:{left / 1000:06.3f}"


def flag_html(drawing: str) -> str:
    return f'<span class="flag">{drawing}</span>'


def lap_clock(seconds: float) -> str:
    """82.67 -> 1:22.670, and nothing if there is no time."""
    if pd.isna(seconds):
        return ""
    minutes, left = divmod(round(seconds * 1000), 60_000)
    return f"{minutes}:{left / 1000:06.3f}"


def race_cell(name: str, small: str = "") -> str:
    return look.one(flag_html(flag(name)), name.removesuffix(" Grand Prix"), small)


def driver_cell(driver_id: str, name: str, team: str | None) -> str:
    return look.one(badges.driver_image(driver_id, team, 28), name)


def driver_button(known: dict[str, str], driver_id: str, team: str | None) -> str:
    """A driver that you can click. known = names(tables); without a page of their own: no button."""
    if driver_id not in known:
        return driver_cell(driver_id, badges.driver_name(driver_id), team)
    return look.go_button(f"drivers:{driver_id}", driver_cell(driver_id, known[driver_id], team))


def driver_with_flag(tables: dict[str, pd.DataFrame], driver_id: str) -> str:
    people = tables["season_drivers"].set_index("driver_id")
    return look.one(flag_html(people_flag(people["nationality"][driver_id])), people["name"][driver_id])


def team_cell(team: str, name: str | None = None) -> str:
    return look.one(badges.team_image(team, 28), name or team_name(team))


def names(tables: dict[str, pd.DataFrame]) -> dict[str, str]:
    """driver_id -> the full name, for everybody in our results."""
    return tables["season_drivers"].set_index("driver_id")["name"].to_dict()


def one_season(table: pd.DataFrame, season: int) -> pd.DataFrame:
    return table[table["season"] == season]


def one_race(table: pd.DataFrame, season: int, round_: int) -> pd.DataFrame:
    return table[(table["season"] == season) & (table["round"] == round_)]


# ---------- Results ----------


def drivers_of_one_car(known: dict[str, str], cars: pd.DataFrame) -> str:
    """Almost always one driver. In the 1950s two drivers could share a car: then both."""
    return " / ".join(driver_cell(one.driver_id, known.get(one.driver_id, badges.driver_name(
        one.driver_id)), one.constructor_id) for one in cars.itertuples())


def race_list(tables: dict[str, pd.DataFrame], season: int) -> str:
    """All races of one season with their winner."""
    who, results = names(tables), one_season(tables["season_results"], season)
    won = results[(results["event"] == "grand prix") & (results["place"] == 1)]
    won = dict(list(won.groupby("round")))                    # two rows if two drivers shared the car
    first = one_season(tables["season_qualifying"], season).query("position == 1")
    head = "First in qualifying"
    if not set(won) <= set(first["round"]):                  # our source misses a qualifying
        first, head = results[(results["event"] == "grand prix") & (results["grid"] == 1)], "Started first"
    first = {round_: drivers_of_one_car(who, cars) for round_, cars in first.groupby("round")}
    rows = []
    for race in one_season(tables["season_races"], season).itertuples():
        name, there = race_cell(race.race_name), race.round in won
        start = [str(race.round), look.go_button(f"race:{season}:{race.round}", name) if there else name,
                 day(race.race_date_local), first.get(race.round, "")]
        if not there:
            rows.append([*start, "", "", "", ""])
            continue
        here = won[race.round]
        best = here.iloc[0]
        rows.append([*start, drivers_of_one_car(who, here),
                     team_cell(best["constructor_id"]), str(best["laps"]),
                     clock(best["race_time_ms"])])
    return look.table(["Round", "Grand Prix", "Date", head, "Winner", "Team", "Laps",
                       "Time"], rows,
                      right=("Laps", "Time"))


def has_times(tables: dict[str, pd.DataFrame], season: int, round_: int) -> bool:
    """Jolpica has the places of Miami 2025, but not one lap time."""
    here = one_season(tables["season_qualifying"], season)
    return bool(here.loc[here["round"] == round_, PARTS].notna().any(axis=None))


def qualifying_result(tables: dict[str, pd.DataFrame], season: int, round_: int) -> str:
    """Qualifying with its parts. Behind = the gap to the fastest car in the last part that
    this driver reached, because the track often gets faster from part to part.

    Before 2006 there was only one time per driver. Early in 2005 two times were added up."""
    who, here = names(tables), one_season(tables["season_qualifying"], season)
    here = here[here["round"] == round_].sort_values("position")
    parts = PARTS if season >= THREE_PARTS else [one for one in PARTS if here[one].notna().any()]
    added = season == ADDED_UP and len(parts) == 2
    here["sum"] = here[PARTS[0]] + here[PARTS[1]]
    fastest, timed, rows = here[[*PARTS, "sum"]].min(), has_times(tables, season, round_), []
    for _, row in here.iterrows():
        done = [part for part in (["sum"] if added else PARTS) if pd.notna(row[part])]
        gap = row[done[-1]] - fastest[done[-1]] if done else 0
        rows.append([str(int(row["position"])),
                     driver_button(who, row["driver_id"], row["constructor_id"]),
                     team_cell(row["constructor_id"]), *[lap_clock(row[part]) for part in parts],
                     "" if not timed else "No time" if not done else "" if row["position"] == 1 else f"+{gap:.3f}"])
    kinds = ["best" if place == 1 else "" for place in here["position"]]
    heads = ["Time"] if len(parts) == 1 else [part[:2].upper() for part in parts]
    return look.table(["Place", "Driver", "Team", *heads, "Behind"], rows,
                      right=(*heads, "Behind"), kinds=kinds)


def qualifying_rule(season: int) -> str:
    """How qualifying worked, in one or two sentences."""
    if season >= THREE_PARTS:
        return ("Everybody drives in Q1, and the slowest cars go out after Q1 and after Q2. Behind = "
                "the gap to the fastest car in the last part that a driver reached.")
    if season == ADDED_UP:
        return ("In the first six races of 2005 the times of two laps were added up. After that, one "
                "lap counted.")
    return "In this season the best lap of every driver counted." if season < 2003 else (
        "In this season every driver got one single lap.")


def behind(row, winner) -> str:
    """The time of the winner, the gap of the others, or why there is no time."""
    if pd.isna(row["place"]):
        return escape(row["status"])
    if row["place"] == 1:
        return clock(row["race_time_ms"])
    laps = int(winner["laps"] - row["laps"])
    if laps > 0:
        return f"+{laps} lap" + ("s" if laps > 1 else "")
    if pd.isna(row["race_time_ms"]) or pd.isna(winner["race_time_ms"]):
        return escape(row["status"])
    return f"+{(row['race_time_ms'] - winner['race_time_ms']) / 1000:.3f}"


def moved(row) -> str:
    """Places won (green) or lost (red) since the start."""
    if pd.isna(row["place"]) or pd.isna(row["grid"]) or row["grid"] == 0:
        return ""
    places = int(row["grid"] - row["place"])
    if places == 0:
        return "0"
    return f'<span class="{"up" if places > 0 else "down"}">{places:+d}</span>'


def start_place(row) -> str:
    """0 = from the pit lane. In the first seasons it also means: not known, or not in the race."""
    if pd.isna(row["grid"]) or (row["grid"] == 0 and row["season"] < OWN_COUNT):
        return ""
    return str(row["grid"]) if row["grid"] else "Pit lane"


def race_result(tables: dict[str, pd.DataFrame], season: int, round_: int, event: str) -> str:
    """The full result of one Grand Prix or one sprint."""
    who, here = names(tables), one_season(tables["season_results"], season)
    here = here[(here["round"] == round_) & (here["event"] == event)].sort_values("position")
    winner, rows = here.iloc[0], []
    for _, row in here.iterrows():
        place = (str(int(row["place"])) if pd.notna(row["place"])
                 else NO_PLACE.get(row["position_text"], row["position_text"]))
        grid = start_place(row)
        rows.append([place, driver_button(who, row["driver_id"], row["constructor_id"]), team_cell(row["constructor_id"]),
                     grid, moved(row), str(row["laps"]), behind(row, winner), f"{row['points']:g}"])
    kinds = ["best" if one == 1 else "soft" if pd.isna(one) else "" for one in here["place"]]
    return look.table(["Place", "Driver", "Team", "Start", "Won or lost", "Laps", "Time", "Points"],
                      rows, right=("Start", "Won or lost", "Laps", "Time", "Points"), kinds=kinds)


def old_words(tables: dict[str, pd.DataFrame], season: int, round_: int) -> str:
    """What is different in an old race, for the line under the table."""
    here = one_race(tables["season_results"], season, round_)
    words = ""
    shared = here[here["place"].notna() & (here["event"] == "grand prix")].duplicated("place")
    if shared.any():
        words += " The same place twice = two drivers shared one car" + (
            " and the points." if season < 1958 else ". Since 1958 that gave no points.")
    if one_race(tables["season_qualifying"], season, round_).empty:
        words += " Our source has no qualifying for this race, only the start places."
    return words


# ---------- Standings ----------


def points_rule(season: int, who: str) -> str:
    """One or two sentences about the points, because the rules changed so often."""
    if season >= OWN_COUNT:
        return "Points include the sprints. Wins and podiums count only Grands Prix."
    if season < FIRST_TEAM_TITLE and who == "teams":
        return ("The teams have a title since 1958, so here they have no points. The order is: most "
                "wins, then most podiums.")
    return ("This is the official list. In many old seasons only the best results counted"
            + (", and only the best car of a team" if who == "teams" and season < 1979 else "")
            + ". All points = everything that was won, if that is not the same.")


def count_places(results: pd.DataFrame, name: str) -> pd.DataFrame:
    """Starts, wins and podiums in Grands Prix (no sprints), and the best place. One car is one
    podium for its team, also if two drivers shared it."""
    races = results[results["event"] == "grand prix"]
    started = races[~races["position_text"].isin(NOT_STARTED)]
    steps = started[started["place"] <= 3].drop_duplicates(["round", "place", name])
    by = started.groupby(name)
    return pd.DataFrame({"starts": by["round"].nunique(),
                         "wins": steps[steps["place"] == 1].groupby(name).size(),
                         "podiums": steps.groupby(name).size(),
                         "best": by["place"].min()}).fillna({"wins": 0, "podiums": 0})


def standing(tables: dict[str, pd.DataFrame], season: int, who: str) -> pd.DataFrame:
    """The championship of one season. One row per driver or per team, the best first.

    earned = all points that were won. total = the points that counted."""
    results = one_season(tables["season_results"], season)
    if season < OWN_COUNT:
        return official_standing(tables, season, who)
    table = season_table(results, who, only_last=True)[["rank", WHO[who], "total", "behind"]]
    lost = table[WHO[who]].map(lambda name: PENALTIES.get((season, name), 0))
    if lost.any():
        table["total"] -= lost
        table = table.sort_values(["total", "rank"], ascending=[False, True])
        table["rank"] = range(1, len(table) + 1)
        table["behind"] = table["total"].max() - table["total"]
    table["earned"] = table["total"]
    return table.merge(count_places(results, WHO[who]), left_on=WHO[who], right_index=True,
                       how="left").rename(columns={WHO[who]: "id"}).fillna({"starts": 0, "wins": 0,
                                                                           "podiums": 0})


def official_standing(tables: dict[str, pd.DataFrame], season: int, who: str) -> pd.DataFrame:
    """The official list of an old season. Everybody without a place in it stands at the end, with an
    empty rank. Before 1958 there was no title for teams, so there nobody has points."""
    results = one_season(tables["season_results"], season)
    found = count_places(results, WHO[who])
    found["earned"] = results.groupby(WHO[who])["points"].sum()
    listed = one_season(tables["season_standings"], season)
    listed = listed[listed["who"] == who].set_index("id")[["place", "place_text", "points"]]
    table = found.join(listed, how="outer").rename(columns={"place": "rank", "points": "total"})
    table["rank"] = table["rank"].astype("float64")
    if len(listed):
        table["total"] = table["total"].fillna(0)
    table["behind"] = table["total"].max() - table["total"]
    table = table.fillna({"starts": 0, "wins": 0, "podiums": 0, "earned": 0, "place_text": "-"})
    table = table.sort_values(["rank", "total", "wins", "podiums", "starts"],
                              ascending=[True, False, False, False, False])
    return table.rename_axis("id").reset_index()


def rank_words(row) -> str:
    """The place in the championship, or why there is none."""
    return OUT_OF_THE_LIST.get(row["place_text"], "–") if pd.isna(row["rank"]) else f"{row['rank']:.0f}"


def points_words(points: float) -> str:
    return "–" if pd.isna(points) else f"{points:g}"


def standing_html(tables: dict[str, pd.DataFrame], season: int, who: str,
                  ratings: dict[str, float] | None = None) -> str:
    """The championship. ratings = how fast every driver is without the car (drivers only)."""
    table, full = standing(tables, season, who), names(tables)
    dropped = (table["earned"] - table["total"]).abs().gt(0.01).any()  # did every point count?
    teams = badges.teams_of(one_season(tables["season_results"], season))
    rows = []
    for row in table.itertuples():
        name = ([driver_button(full, row.id, teams[row.id]), team_cell(teams[row.id])]
                if who == "drivers" else [look.go_button(f"teams:{row.id}", team_cell(row.id))])
        rows.append([rank_words(row._asdict()), *name, f"<b>{points_words(row.total)}</b>",
                     *([f"{row.earned:g}"] if dropped else []),
                     f"-{row.behind:g}" if row.behind > 0 else "", str(int(row.wins)),
                     str(int(row.podiums))])
        if ratings:
            rows[-1].append(f"{ratings[row.id]:+.2f}%" if row.id in ratings else "")
    heads = ["Place", *(["Driver", "Team"] if who == "drivers" else ["Team"]), "Points",
             *(["All points"] if dropped else []), "Behind", "Wins", "Podiums", *(["Without the car"] if ratings else [])]
    return look.table(heads, rows, right=("Points", "All points", "Behind", "Wins", "Podiums", "Without the car"),
                      kinds=["best" if rank == 1 else "" for rank in table["rank"]])


# ---------- Drivers and teams ----------


def career(tables: dict[str, pd.DataFrame], who: str) -> pd.DataFrame:
    """Wins and podiums since 1950, and the titles. The index is the id."""
    podiums, champions = tables["podiums"], tables["champions"]
    name = WHO[who]
    races = podiums.drop_duplicates(["season", "round", "place", name])      # a shared car counts once
    titles = champions[champions["who"] == who].groupby("id").size()
    found = pd.DataFrame({"wins": races[races["place"] == 1].groupby(name).size(),
                          "podiums": races.groupby(name).size(),
                          "titles": titles})
    return found.fillna(0).astype(int)


def now_first(tables: dict[str, pd.DataFrame], who: str, label: dict[str, str]) -> list[str]:
    """The ids for a select box: first everybody who raced in the newest season, then all others,
    with a BARRIER between them. Both parts go from A to Z. label = the name of every id."""
    results = tables["season_results"]
    now = set(one_season(results, results["season"].max())[WHO[who]])
    a_to_z = sorted(label, key=lambda one: label[one].lower())
    today, before = [one for one in a_to_z if one in now], [one for one in a_to_z if one not in now]
    return [*today, BARRIER, *before] if today and before else a_to_z


def numbers(tables: dict[str, pd.DataFrame], who: str, name: str) -> dict[str, int]:
    table = career(tables, who)
    return (table.loc[name] if name in table.index else pd.Series(0, table.columns)).to_dict()


def season_numbers(row) -> dict[str, str]:
    """The four numbers of a card."""
    return {"Place": rank_words(row), "Points": points_words(row["total"]), "Wins": str(int(row["wins"])),
            "Podiums": str(int(row["podiums"]))}


def driver_cards(tables: dict[str, pd.DataFrame], season: int) -> str:
    """Two drivers per team side by side, the two with the most races. The teams stand in the order of
    their championship. Everybody else stands at the end, so that a team never leaves a gap."""
    table = standing(tables, season, "drivers").set_index("id")
    people = tables["season_drivers"].set_index("driver_id")
    results = one_season(tables["season_results"], season).sort_values("round")
    teams = badges.teams_of(results)                         # changed teams? Then the last one counts
    numbers_ = {one: cars.dropna().unique() for one, cars in results.groupby("driver_id")["car_number"]}

    def card(driver: str, words: str = "") -> str:
        drove = results.loc[results["driver_id"] == driver, "constructor_id"].unique()
        also = ", ".join(team_name(one) for one in drove if one != teams[driver])
        picture = badges.driver_image(driver, teams[driver]) + flag_html(
            people_flag(people["nationality"][driver]))
        number = look.car_number(numbers_[driver][0]) if len(numbers_[driver]) == 1 else ""   # until
        also = f"also drove for {also}" if also else ""             # about 1973 it changed every race
        return look.small_card(people["name"][driver], number + escape(
            " · ".join(part for part in (words, also) if part)),
                               season_numbers(table.loc[driver]),
                               badges.colour(teams[driver]), picture, f"drivers:{driver}")

    groups, others = [], []
    for team in standing(tables, season, "teams")["id"]:
        here = table[table.index.map(teams) == team].sort_values(["starts", "rank"],
                                                                 ascending=[False, True]).index
        if len(here):
            groups.append(look.group(badges.team_image(team), team_name(team),
                                     [card(driver) for driver in here[:2]]))
        others += [card(driver, f"{team_name(team)}, {races_word(table['starts'][driver])}")
                   for driver in here[2:]]
    if others:
        groups.append(look.group("", "Also drove this season", others, wide=True))
    return look.cards(*groups)


def races_word(number: float) -> str:
    return "1 race" if number == 1 else f"{number:.0f} races"


def team_cards(tables: dict[str, pd.DataFrame], season: int) -> str:
    """One card per team: the two drivers with the most races, and one line for everybody else."""
    full, results = names(tables), one_season(tables["season_results"], season)
    races = results[(results["event"] == "grand prix") & ~results["position_text"].isin(NOT_STARTED)]
    cards = []
    for row in standing(tables, season, "teams").itertuples():
        drove = races[races["constructor_id"] == row.id].drop_duplicates(
            ["round", "driver_id"])["driver_id"].value_counts()
        also = ", ".join(f"{full[one].split(maxsplit=1)[-1]} ({races_word(count)})"
                         for one, count in drove.iloc[2:].items())
        lines = "".join(driver_with_flag(tables, one) for one in drove.index[:2])
        also = escape(f"Also: {also}" if also else "")
        cards.append(look.small_card(
            team_name(row.id), f'{lines}<div class="also" title="{also}">{also}</div>',
            season_numbers(row._asdict()), badges.colour(row.id), badges.team_image(row.id),
            f"teams:{row.id}"))
    return look.cards(*cards, even=True)


def by_season(tables: dict[str, pd.DataFrame], who: str, name: str) -> str:
    """One driver or one team in every season that we have, the newest first."""
    rows = []
    every = tables["season_results"]
    for season in sorted(every.loc[every[WHO[who]] == name, "season"].unique(), reverse=True):
        table = standing(tables, season, who).set_index("id")
        row, results = table.loc[name], one_season(tables["season_results"], season)
        drove = results[results[WHO[who]] == name].sort_values("round")
        others = drove["constructor_id" if who == "drivers" else "driver_id"].drop_duplicates()
        cells = [team_cell(one) if who == "drivers" else driver_with_flag(tables, one) for one in others]
        best = "" if pd.isna(row["best"]) else str(int(row["best"]))
        rows.append([str(season), f'<div class="several">{"".join(cells)}</div>', rank_words(row),
                     points_words(row["total"]), str(int(row["wins"])), str(int(row["podiums"])), best])
    return look.table(["Season", "Team" if who == "drivers" else "Drivers", "Championship", "Points",
                       "Wins", "Podiums", "Best finish"], rows,
                      right=("Championship", "Points", "Wins", "Podiums", "Best finish"))


# ---------- Schedule ----------


def calendar() -> pd.DataFrame:
    """The 24 races of 2027. Every weekend has three days and ends with the race."""
    table = pd.DataFrame(CALENDAR, columns=["race", "circuit_id", "last_day"])
    table["last_day"] = pd.to_datetime(table["last_day"]).dt.date
    table["first_day"] = [one - timedelta(days=2) for one in table["last_day"]]
    table.insert(0, "round", range(1, len(table) + 1))
    return table.assign(sprint=table["round"].isin(SPRINTS))


def next_race(today: date | None = None) -> pd.Series | None:
    """The first race that is not over yet, or None after the last one."""
    table = calendar()
    left = table[table["last_day"] >= (today or date.today())]
    return None if left.empty else left.iloc[0]


def weekend(race) -> str:
    """12-14 Mar, or 30 Apr - 2 May"""
    first, last = race.first_day, race.last_day
    return f"{first.day}-{day(last)}" if first.month == last.month else f"{day(first)} - {day(last)}"


def last_winners(podiums: pd.DataFrame, before: int = NEXT) -> dict[str, pd.DataFrame]:
    """circuit_id -> who won the newest race there before this season (with a shared car: two rows)."""
    won = podiums[(podiums["place"] == 1) & (podiums["season"] < before)]
    newest = won.sort_values(["season", "round"]).groupby("circuit_id").tail(1)
    return {row.circuit_id: row for row in newest.itertuples()}


def diary_says(pages: list[dict], round_: int) -> str:
    """What the sealed diary says about this race: the bets for round 1, later the podium chances."""
    found = []
    for page in pages:
        if round_ == 1 and "bets" in page:
            found += [look.one(badges.driver_image(bet["bahrain"], TEAM_OF.get(bet["bahrain"]), 24),
                               f"{person}'s bet") for person, bet in page["bets"].items()]
        if "podium" in page and page["after_round"] + 1 == round_:
            best = sorted(page["podium"], key=page["podium"].get, reverse=True)[:3]
            found = [badges.driver_image(one, TEAM_OF.get(one), 24) for one in best]
    return " ".join(found)


def schedule_html(tables: dict[str, pd.DataFrame], pages: list[dict], results=None,
                  today: date | None = None) -> str:
    """The calendar of 2027: who won there last time, what our diary says, and later who won.

    results = the results file of the diary, so a finished race gets its winner by itself."""
    last, soon = last_winners(tables["podiums"]), next_race(today)
    won = {}
    if results is not None:
        races = results[(results["event"] == "grand prix") & (results["place"] == 1)]
        won = {row.round: row for row in races.itertuples()}
    full = names(tables)
    rows, kinds = [], []
    for race in calendar().itertuples():
        old = last.get(race.circuit_id)
        before = (look.one(badges.driver_image(old.driver_id, old.constructor_id, 28), old.driver,
                           str(old.season)) if old else "<small>New track</small>")
        now = won.get(race.round)
        name = race_cell(race.race)
        rows.append([str(race.round), look.go_button(f"track:{race.circuit_id}", name) if old else name,
                     escape(track_name(race.circuit_id)),
                     weekend(race), '<span class="pill">Sprint</span>' if race.sprint else "",
                     before, diary_says(pages, race.round),
                     driver_cell(now.driver_id, full.get(now.driver_id, badges.driver_name(
                         now.driver_id)), now.constructor_id) if now else ""])
        kinds.append("best" if soon is not None and race.round == soon["round"] else "")
    return look.table(["Round", "Grand Prix", "Track", "Weekend", "", "Last winner here", "Our diary",
                       f"Winner {NEXT}"], rows, kinds=kinds)


# ---------- The history of a track ----------


def track_list(podiums: pd.DataFrame) -> dict[str, str]:
    """circuit_id -> "Sepang, Malaysia", from A to Z. Also the tracks that are long gone."""
    newest = podiums.drop_duplicates("circuit_id", keep="last").set_index("circuit_id")
    shown = {}
    for track, row in newest.iterrows():
        shown[track] = (place_flag(row["country"]), f"{old_track_name(track, row)}, {row['country']}")
    shown = dict(sorted(shown.items(), key=lambda pair: pair[1][1].lower()))
    return {track: f"{drawing} {name}".strip() for track, (drawing, name) in shown.items()}


def old_track_name(track: str, row) -> str:
    """Our own short name if we have one, else the official one."""
    return TRACKS.get(track, row["circuit_name"])


def most(won: pd.DataFrame, column: str) -> pd.DataFrame:
    """How often everybody won, the most first. Two drivers in one car both get the win."""
    first = won.drop_duplicates(["season", "round", column])
    count = first.groupby(column).agg(wins=("season", "size"), last=("season", "max"),
                                      years=("season", lambda years: ", ".join(map(str, years))))
    return count.sort_values(["wins", "last"], ascending=False).reset_index()


def track_story(podiums: pd.DataFrame, track: str) -> dict:
    """The few facts on top: how many races, when, who won last and who won most."""
    here = podiums[podiums["circuit_id"] == track]
    won = here[here["place"] == 1]
    label = {**dict(zip(won["driver_id"], won["driver"], strict=True)),
             **dict(zip(won["constructor_id"], won["team"], strict=True))}

    def winners(column):
        table = most(won, column)
        top = table[table["wins"] == table["wins"].max()]
        return [label[one] for one in top[column]], int(table["wins"].max())
    newest = won[won["date"] == won["date"].max()]                # two rows for a shared car
    return {"newest": " / ".join(newest["driver"]), "races": len(won.drop_duplicates(["season", "round"])),
            "first": int(here["season"].min()),
            "last": int(here["season"].max()), "drivers": winners("driver_id"),
            "teams": winners("constructor_id")}


def best_words(found: tuple[list[str], int]) -> str:
    """Sebastian Vettel · 4, or Hamilton, Schumacher · 5, or 3 share it · 2"""
    people, wins = found
    if len(people) == 2:
        people = [", ".join(name.split()[-1] for name in people)]
    return f"{people[0] if len(people) == 1 else f'{len(people)} share it'} · {wins}"


def winners_html(tables: dict[str, pd.DataFrame], track: str) -> str:
    """Every race on this track, the newest first, with the whole podium."""
    here = tables["podiums"][tables["podiums"]["circuit_id"] == track]
    rows = []
    ours = set(zip(tables["season_results"]["season"], tables["season_results"]["round"], strict=True))
    for (season, round_), race in sorted(here.groupby(["season", "round"]), reverse=True):
        steps = [" / ".join(look.one(badges.driver_image(one.driver_id, one.constructor_id, 28),
                                     one.driver) for one in race[race["place"] == place].itertuples())
                 for place in track_history.PLACES]
        first = race[race["place"] == 1].iloc[0]
        name = look.one(flag_html(place_flag(first["country"])), first["race_name"])
        if (season, round_) in ours:
            name = look.go_button(f"race:{season}:{round_}", name)
        rows.append([str(season), name, steps[0],
                     team_cell(first["constructor_id"], first["team"]), steps[1], steps[2]])
    return look.table(["Year", "Race", "Winner", "Team", "Second", "Third"], rows)


def draw_most(podiums: pd.DataFrame, track: str, who: str, how_many: int = 12) -> alt.LayerChart:
    """Bars: who won most here. The names stand left, with their badge."""
    here = podiums[(podiums["circuit_id"] == track) & (podiums["place"] == 1)]
    column, label = (("driver_id", "driver") if who == "drivers" else ("constructor_id", "team"))
    table = most(here, column).head(how_many)
    newest = here.drop_duplicates(column, keep="last").set_index(column)
    table["name"] = table[column].map(newest[label])
    team = table[column].map(newest["constructor_id"]) if who == "drivers" else table[column]
    table["colour"] = team.map(badges.colour)
    table["badge"] = [badges.badge(one, who, {one: its}) for one, its in
                      zip(table[column], team, strict=True)]
    rows = look.name_axis(table, table["name"].tolist())
    bars = alt.Chart(table).mark_bar(cornerRadiusEnd=4, height=16).encode(
        x=alt.X("wins:Q", title="Wins", axis=alt.Axis(tickMinStep=1, format="d")), y=rows,
        color=alt.Color("colour:N", scale=None), tooltip=["name", "wins", "years"])
    text = bars.mark_text(align="left", dx=6, color="#fafafa", fontWeight="bold").encode(
        text="wins:Q", color=alt.value("#fafafa"))
    return alt.layer(bars, text, *look.name_badges(table, rows)).properties(
        height=alt.Step(30))


# ---------- Champions ----------


def champions_html(tables: dict[str, pd.DataFrame]) -> str:
    """Every season since 1950. Teams have a title of their own since 1958."""
    champions = tables["champions"]
    teams = champions[champions["who"] == "teams"].set_index("season")
    drivers = champions[champions["who"] == "drivers"].sort_values("season", ascending=False)
    rows = []
    for row in drivers.itertuples():
        best = teams.loc[row.season] if row.season in teams.index else None
        rows.append([str(row.season), look.one(badges.driver_image(row.id, row.constructor_id, 28)
                                               + flag_html(people_flag(row.nationality)), row.name),
                     escape(row.team), f"{row.points:g}", str(row.wins),
                     team_cell(best["constructor_id"], best["name"]) if best is not None else ""])
    return look.table(["Season", "Drivers' champion", "Drove for", "Points", "Wins",
                       "Teams' champion"], rows, right=("Points", "Wins"))


def most_titles(champions: pd.DataFrame, who: str, how_many: int = 5) -> pd.DataFrame:
    """Name and number of titles, the most first."""
    here = champions[champions["who"] == who]
    count = here.groupby("id").agg(name=("name", "last"), titles=("season", "size"),
                                   last=("season", "max"))
    return count.sort_values(["titles", "last"], ascending=False).head(how_many)


def read_diary() -> tuple[list[dict], pd.DataFrame | None]:
    """The sealed pages and the results of 2027. This only reads."""
    return diary.read(diary.book()), diary.read_results(diary.results_path())
