"""Command-line tool: run the pipeline from the terminal, no notebook needed.

Examples:
    python -m f1platform jolpica --season 2024
    python -m f1platform openf1 --year 2024 --session-key 9472
    python -m f1platform openf1-sync --year 2024 --dry-run
    python -m f1platform fastf1-sync --season 2021 --limit 1
    python -m f1platform manifest
    python -m f1platform silver --season 2024
    python -m f1platform silver-openf1 --year 2024
    python -m f1platform silver-openf1 --year 2024 --session-key 9472
    python -m f1platform silver-fastf1 --season 2021
    python -m f1platform crosswalk --season 2024
    python -m f1platform fill-gaps
    python -m f1platform telemetry --year 2024 --session-key 9550 --drivers 14 63
    python -m f1platform warehouse
    python -m f1platform warehouse --season 2024
    python -m f1platform alert --test
    python -m f1platform report
    python -m f1platform features
    python -m f1platform tracks
    python -m f1platform drivers
    python -m f1platform title
    python -m f1platform history
    python -m f1platform seasons
    python -m f1platform simulator
    python -m f1platform forecast
    python -m f1platform diary
    python -m f1platform diary --check
"""
import argparse

import pandas as pd
import requests
from sqlalchemy.exc import OperationalError, ProgrammingError, SQLAlchemyError

from f1platform.alerts import AlertError, describe_failure, send_email
from f1platform.bronze import BRONZE_ROOT, read_manifest
from f1platform.checks import DataQualityError, print_report, remember_report
from f1platform.clients import make_jolpica_client, make_openf1_client
from f1platform.crosswalk import build_crosswalk
from f1platform.database import DatabaseNotConfiguredError, make_engine
from f1platform.dimensions import seasons_in_silver
from f1platform.fastf1_sync import sync_fastf1_races
from f1platform.features import check_pre_race, make_pre_race, save_pre_race
from f1platform.gaps import KNOWN_GAPS, fill_gap
from f1platform.incremental import season_has_started, sync_openf1_races
from f1platform.landing import land_jolpica_season, land_openf1_session
from f1platform.laps import check_laps, make_laps, save_laps
from f1platform.logbook import SKIPPED, report_problem, run_logged
from f1platform.logging_config import setup_logging
from f1platform.report import REPORT_PATH, EmptyWarehouseError, make_report
from f1platform.settings import settings
from f1platform.silver import SILVER_ROOT, build_jolpica_season
from f1platform.silver_fastf1 import build_fastf1_season
from f1platform.silver_openf1 import build_openf1_race, build_openf1_year
from f1platform.sources import timing_source
from f1platform.strange import find_strange, race_numbers
from f1platform.telemetry import build_telemetry, land_telemetry
from f1platform.warehouse import check_warehouse, load_warehouse


def build_parser() -> argparse.ArgumentParser:
    """Describe every command and option the tool understands."""
    parser = argparse.ArgumentParser(
        prog="f1platform",
        description="F1 data platform: land raw API data in bronze, build clean silver tables.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    jolpica_cmd = subparsers.add_parser("jolpica", help="Land one Jolpica season in bronze")
    jolpica_cmd.add_argument("--season", type=int, required=True, help="e.g. 2024")

    openf1_cmd = subparsers.add_parser("openf1", help="Land one OpenF1 session in bronze")
    openf1_cmd.add_argument("--year", type=int, required=True, help="e.g. 2024")
    openf1_cmd.add_argument("--session-key", type=int, required=True, help="e.g. 9472")

    sync_cmd = subparsers.add_parser("openf1-sync", help="Land only the missing OpenF1 races of a year")
    sync_cmd.add_argument("--year", type=int, required=True, help="e.g. 2024")
    sync_cmd.add_argument("--limit", type=int, help="land at most this many races")
    sync_cmd.add_argument("--dry-run", action="store_true", help="only show the list, download nothing")

    fastf1_cmd = subparsers.add_parser(
        "fastf1-sync", help="Land the missing raw timing files of a season (2021 or 2022)")
    fastf1_cmd.add_argument("--season", type=int, required=True, choices=[2021, 2022])
    fastf1_cmd.add_argument("--limit", type=int, help="land at most this many races")
    fastf1_cmd.add_argument("--dry-run", action="store_true",
                            help="only show the list, download nothing")
    fastf1_cmd.add_argument("--telemetry", action="store_true",
                            help="also land car data and positions (large files)")

    subparsers.add_parser("manifest", help="Show what is in bronze")

    silver_cmd = subparsers.add_parser("silver", help="Build clean silver tables for one Jolpica season")
    silver_cmd.add_argument("--season", type=int, required=True, help="e.g. 2024")

    silver_openf1_cmd = subparsers.add_parser(
        "silver-openf1", help="Build clean silver tables for one OpenF1 race, or a whole year")
    silver_openf1_cmd.add_argument("--year", type=int, required=True, help="e.g. 2024")
    silver_openf1_cmd.add_argument("--session-key", type=int,
                                   help="e.g. 9472; leave out to build every landed race")

    silver_fastf1_cmd = subparsers.add_parser(
        "silver-fastf1", help="Build clean silver tables from the FastF1 timing files")
    silver_fastf1_cmd.add_argument("--season", type=int, required=True, choices=[2021, 2022])

    crosswalk_cmd = subparsers.add_parser(
        "crosswalk", help="Build the maps between OpenF1 and Jolpica for one season")
    crosswalk_cmd.add_argument("--season", type=int, required=True, help="e.g. 2024")

    subparsers.add_parser(
        "fill-gaps", help="Borrow laps and pit stops from Jolpica where OpenF1 has none")

    telemetry_cmd = subparsers.add_parser(
        "telemetry", help="Land and build telemetry for chosen drivers in one OpenF1 race")
    telemetry_cmd.add_argument("--year", type=int, required=True, help="e.g. 2024")
    telemetry_cmd.add_argument("--session-key", type=int, required=True, help="e.g. 9550")
    telemetry_cmd.add_argument("--drivers", type=int, nargs="+", required=True,
                               help="car numbers, e.g. 14 63")

    warehouse_cmd = subparsers.add_parser(
        "warehouse", help="Load silver into PostgreSQL and check that both match")
    warehouse_cmd.add_argument("--season", type=int, help="e.g. 2024; leave out to load every season")

    alert_cmd = subparsers.add_parser("alert", help="Send yourself an email about a failed task")
    what = alert_cmd.add_mutually_exclusive_group(required=True)
    what.add_argument("--test", action="store_true", help="send a test email")
    what.add_argument("--task", help="the Airflow task that failed, e.g. silver_openf1")
    alert_cmd.add_argument("--run-id", default="", help="the name of the Airflow run")

    subparsers.add_parser("report", help="Make the health report, a web page")

    subparsers.add_parser("features", help="Build the tables that the machine learning models learn from")
    subparsers.add_parser("tracks", help="Download one fast lap per track, for the track families")
    subparsers.add_parser("drivers", help="Build the small tables for the 'Driver or car?' tab")
    subparsers.add_parser("history", help="Get the results of the old seasons, 1950 to 2020")
    subparsers.add_parser("seasons", help="Get all podiums and champions since 1950, and build the "
                                          "tables for 'Results & history'")
    subparsers.add_parser("simulator", help="Build the small tables for the 'Simulator' tab")
    diary_cmd = subparsers.add_parser("diary", help="Write the next page of the prediction diary")
    diary_cmd.add_argument("--check", action="store_true",
                           help="Write nothing, only look if somebody changed an old page")
    subparsers.add_parser("forecast", help="Build the small tables for the '2027 forecast' tab")
    subparsers.add_parser("title", help="Build the small tables for the 'Title fight' tab")

    return parser


def print_paths(paths) -> None:
    """Show each saved file, relative to the bronze folder."""
    for path in paths:
        print("  ", path.relative_to(BRONZE_ROOT).as_posix())


def run_jolpica(args: argparse.Namespace) -> int:
    """Land every Jolpica endpoint for one season."""
    client = make_jolpica_client()
    paths = land_jolpica_season(client, args.season)
    print(f"\nDone: {len(paths)} files saved for Jolpica season {args.season}")
    print_paths(paths)
    return 0


def run_openf1(args: argparse.Namespace) -> int:
    """Land every OpenF1 endpoint for one session."""
    client = make_openf1_client()
    paths = land_openf1_session(client, args.year, args.session_key)
    print(f"\nDone: {len(paths)} files saved for OpenF1 session {args.session_key}")
    print_paths(paths)
    return 0


def run_openf1_sync(args: argparse.Namespace) -> int:
    """Land only the races that are finished and not complete in bronze."""
    client = make_openf1_client()
    result = sync_openf1_races(client, args.year, limit=args.limit, dry_run=args.dry_run)

    print(f"\nMissing races in {args.year}: {len(result['missing'])}")
    if args.dry_run:
        for race in result["missing"]:
            print(f"   {race['session_key']}  {race['date_start'][:10]}  {race['location']}")
        return 0

    still_missing = len(result["missing"]) - len(result["landed"])
    print(f"Landed: {len(result['landed'])} | failed: {len(result['failed'])} | "
          f"still missing: {still_missing}")
    for race in result["failed"]:
        report_problem(f"   FAILED {race['session_key']} {race['location']} (run the command again to retry)")
    return 1 if result["failed"] else 0


def run_fastf1_sync(args: argparse.Namespace) -> int:
    """Land the raw timing files that are not in bronze yet."""
    result = sync_fastf1_races(args.season, limit=args.limit, dry_run=args.dry_run,
                               telemetry=args.telemetry)

    print(f"\nRaces with missing files in {args.season}: {len(result['missing'])}")
    if args.dry_run:
        for race in result["missing"]:
            print(f"   round {race['round']:>2}  {race['name']:<28} {len(race['todo'])} files")
        return 0

    still_missing = len(result["missing"]) - len(result["landed"])
    print(f"Landed: {len(result['landed'])} | failed: {len(result['failed'])} | "
          f"still missing: {still_missing} | downloaded: {sum(result['bytes']) / 1e6:.1f} MB")
    for race, reason in result["failed"]:
        report_problem(f"   FAILED round {race['round']} {race['name']}: {reason}")
    return 1 if result["failed"] else 0


def run_manifest(args: argparse.Namespace) -> int:
    """Print one summary row per shelf (source + endpoint + partition)."""
    entries = read_manifest()
    if not entries:
        print("Bronze is empty. Land something first.")
        return 0

    # Group the logbook lines by shelf. Lines are oldest first, so group[-1] is the newest.
    groups = {}
    for entry in entries:
        partition = "/".join(f"{k}={v}" for k, v in entry["partitions"].items())
        shelf = (entry["source"], entry["endpoint"], partition)
        groups.setdefault(shelf, []).append(entry)

    print(f"{'SOURCE':<8} {'ENDPOINT':<15} {'PARTITION':<27} {'FILES':>5} "
          f"{'RECORDS':>7}  {'LATEST (UTC)':<16}  SAME DATA?")
    for (source, endpoint, partition), group in sorted(groups.items()):
        newest = group[-1]
        fingerprints = {e["data_sha256"] for e in group}
        if len(group) == 1:
            same = "-"
        elif len(fingerprints) == 1:
            same = "yes"
        else:
            same = "no, changed"
        latest = newest["extracted_at"][:16].replace("T", " ")
        print(f"{source:<8} {endpoint:<15} {partition:<27} {len(group):>5} "
              f"{newest['record_count']:>7}  {latest:<16}  {same}")

    print(f"\n{len(entries)} files in {len(groups)} partitions")
    return 0


def run_silver(args: argparse.Namespace) -> int:
    """Bronze -> quality checks -> silver for one Jolpica season."""
    try:
        paths = build_jolpica_season(args.season)
    except FileNotFoundError as error:
        report_problem(f"\nCannot build silver: {error}")
        print(f"Land the season first: python -m f1platform jolpica --season {args.season}")
        return 1
    except DataQualityError as error:
        report_problem(f"\nQuality gate FAILED, nothing was written: {error}")
        return 1

    print(f"\nDone: {len(paths)} silver tables written for Jolpica season {args.season}")
    for path in paths.values():
        print("  ", path.relative_to(SILVER_ROOT).as_posix())
    return 0


def run_silver_openf1_year(year: int) -> int:
    """Build every landed race and report which ones the quality gate stopped."""
    built, failed = build_openf1_year(year)
    if not built and not failed:
        report_problem(f"\nNo OpenF1 races in bronze for {year}.")
        print(f"Land them first: python -m f1platform openf1-sync --year {year}")
        return 1

    print(f"\nOpenF1 {year}: {len(built)} races built | {len(failed)} stopped by the quality gate")
    for session_key, reason in failed.items():
        report_problem(f"   {session_key}: {reason}")
    return 1 if failed else 0


def run_silver_openf1(args: argparse.Namespace) -> int:
    """Bronze -> quality checks -> silver for one OpenF1 race, or every landed race of a year."""
    if args.session_key is None:
        return run_silver_openf1_year(args.year)
    try:
        paths = build_openf1_race(args.year, args.session_key)
    except FileNotFoundError as error:
        report_problem(f"\nCannot build silver: {error}")
        print(f"Land the session first: python -m f1platform openf1 "
              f"--year {args.year} --session-key {args.session_key}")
        return 1
    except DataQualityError as error:
        report_problem(f"\nQuality gate FAILED, nothing was written: {error}")
        return 1

    print(f"\nDone: {len(paths)} silver tables written for OpenF1 session {args.session_key}")
    for path in paths.values():
        print("  ", path.relative_to(SILVER_ROOT).as_posix())
    return 0


def run_silver_fastf1(args: argparse.Namespace) -> int:
    """Bronze -> quality checks -> silver for every landed FastF1 race of a season."""
    built, failed = build_fastf1_season(args.season)
    if not built and not failed:
        report_problem(f"\nNo FastF1 races in bronze for {args.season}.")
        print(f"Land them first: python -m f1platform fastf1-sync --season {args.season}")
        return 1

    print(f"\nFastF1 {args.season}: {len(built)} races built | {len(failed)} stopped by the quality gate")
    for round_, reason in failed.items():
        report_problem(f"   round {round_}: {reason}")
    return 1 if failed else 0


def run_crosswalk(args: argparse.Namespace) -> int:
    """Match the timing data and Jolpica: races, drivers and teams for one season."""
    try:
        paths = build_crosswalk(args.season)
    except FileNotFoundError as error:
        report_problem(f"\nCannot build the crosswalk: {error}")
        print("It needs these commands first:")
        timing = {"openf1": (f"openf1-sync --year {args.season}", f"silver-openf1 --year {args.season}"),
                  "fastf1": (f"fastf1-sync --season {args.season}", f"silver-fastf1 --season {args.season}")}
        for command in (f"jolpica --season {args.season}", f"silver --season {args.season}",
                        *timing[timing_source(args.season)]):
            print(f"   python -m f1platform {command}")
        return 1
    except DataQualityError as error:
        report_problem(f"\nQuality gate FAILED, nothing was written: {error}")
        return 1

    print(f"\nDone: {len(paths)} crosswalk tables written for {args.season}")
    for path in paths.values():
        print("  ", path.relative_to(SILVER_ROOT).as_posix())
    return 0


def run_fill_gaps(args: argparse.Namespace) -> int:
    """Fill every gap we know of. One bad gap does not stop the rest."""
    client = make_jolpica_client()
    failed = 0
    print()
    for table, season, round_ in KNOWN_GAPS:
        try:
            rows = fill_gap(client, table, season, round_)
            print(f"   {season} round {round_}: {rows:>4} rows borrowed for {table}")
        except (requests.RequestException, FileNotFoundError, DataQualityError) as error:
            report_problem(f"   FAILED {season} round {round_} ({table}): {error}")
            failed += 1
    print("Now load them into PostgreSQL: python -m f1platform warehouse")
    return 1 if failed else 0


def run_telemetry(args: argparse.Namespace) -> int:
    """API -> bronze -> checks -> silver for each chosen driver. One bad driver does not stop the rest."""
    client = make_openf1_client()
    built, failed = [], {}
    for number in args.drivers:
        try:
            land_telemetry(client, args.year, args.session_key, [number])
            built.append(build_telemetry(args.year, args.session_key, number))
        except (requests.RequestException, FileNotFoundError, DataQualityError) as error:
            failed[number] = error

    print(f"\nTelemetry for session {args.session_key}: {len(built)} drivers built | {len(failed)} failed")
    for path in built:
        print("  ", path.relative_to(SILVER_ROOT).as_posix())
    for number, error in failed.items():
        report_problem(f"   FAILED car {number}: {error}")
    return 1 if failed else 0


def run_warehouse(args: argparse.Namespace) -> int:
    """Silver -> PostgreSQL, then compare the two."""
    seasons = [args.season] if args.season else seasons_in_silver()
    if not seasons:
        report_problem("\nSilver is empty. Build it first (see the README).")
        return 1
    try:
        engine = make_engine()
        changed, loaded = load_warehouse(engine, seasons)
        report = check_warehouse(engine, seasons)
    except DatabaseNotConfiguredError as error:
        report_problem(f"\nCannot connect: {error}")
        return 1
    except OperationalError as error:
        report_problem(f"\nCannot connect to PostgreSQL. Is it running, and are the port and password "
              f"in .env right?\n{error.orig}")
        return 1
    except ProgrammingError as error:
        report_problem(f"\nThe tables are not up to date. Run: alembic upgrade head\n{error.orig}")
        return 1
    except FileNotFoundError as error:
        report_problem(f"\nSomething is missing in silver, so this season was not loaded: {error}")
        return 1

    print("\nDimensions, rows added or changed:")
    for table, count in changed.items():
        print(f"   {table:<20} {count:>7}")
    for season, tables in loaded.items():
        print(f"Facts of {season}, rows loaded:")
        for table, count in tables.items():
            print(f"   {table:<20} {count:>7}")
    print("\nWarehouse compared with silver:")
    print_report(report)
    remember_report(report, "warehouse", args.season)

    print("\nStrange data (yellow cards, they never stop the pipeline):")
    for season in seasons:
        strange = find_strange(race_numbers(engine, season), pd.Timestamp.now(tz="UTC"))
        print(f"Season {season}")
        print_report(strange, card="WARN")
        remember_report(strange, "strange", season, card="warn")
    return 1 if any(report.values()) else 0


def run_alert(args: argparse.Namespace) -> int:
    """Send a test email, or tell what went wrong in an Airflow task."""
    try:
        if args.test:
            text = "✅ Test: your F1 pipeline can reach you"
        else:
            command = args.task.replace("_", "-")       # silver_openf1 -> silver-openf1
            try:
                text = describe_failure(make_engine(), command, args.run_id)
            except (DatabaseNotConfiguredError, SQLAlchemyError):
                text = (f"🟥 F1 pipeline: {command} failed\n"
                        "The logbook could not be read either. Is PostgreSQL running?")
        send_email(text)
    except AlertError as error:
        print(f"No email sent. {error}")
        return 1
    print("Email sent.")
    return 0


def run_report(args: argparse.Namespace) -> int:
    """Make the health report. It only reads, so a red card in it is not a failure here."""
    try:
        verdict = make_report(make_engine())
    except DatabaseNotConfiguredError as error:
        print(f"Cannot connect: {error}")
        return 1
    except OperationalError:
        print("Cannot connect to PostgreSQL. Is it running?")
        return 1
    except ProgrammingError:
        print("The tables are not up to date. Run: alembic upgrade head")
        return 1
    except EmptyWarehouseError as error:
        print(f"{error}. Load it first: python -m f1platform warehouse")
        return 1
    print(f"\n{verdict}\nOpen this page in your browser: {REPORT_PATH}")
    return 0


def run_features(args: argparse.Namespace) -> int:
    """Warehouse + silver -> quality checks -> the two tables for the models."""
    try:
        engine = make_engine()
        table = make_pre_race(engine)
        print("\nChecks of the race table:")
        print_report(check_pre_race(table))
        path = save_pre_race(table)
        laps = make_laps(engine)
        print("\nChecks of the lap table:")
        print_report(check_laps(laps))
        laps_path = save_laps(laps)
    except DatabaseNotConfiguredError as error:
        report_problem(f"\nCannot connect: {error}")
        return 1
    except OperationalError:
        report_problem("\nCannot connect to PostgreSQL. Is it running?")
        return 1
    except ProgrammingError:
        report_problem("\nThe tables are not up to date. Run: alembic upgrade head")
        return 1
    except EmptyWarehouseError as error:
        report_problem(f"\n{error}. Load it first: python -m f1platform warehouse")
        return 1
    except FileNotFoundError as error:
        report_problem(f"\nSomething is missing in silver: {error}")
        return 1
    except DataQualityError as error:
        report_problem(f"\nQuality gate FAILED, nothing was written: {error}")
        return 1

    races = len(table.groupby(["season", "round"]))
    print(f"\nDone: {len(table)} rows from {races} races")
    print("  ", path)
    print(f"Done: {len(laps)} laps, {(laps['label'] == 'clean').sum()} of them clean")
    print("  ", laps_path)
    return 0


def run_tracks(args: argparse.Namespace) -> int:
    """One fast qualifying lap per track. Downloads only what is not in bronze yet."""
    # Loaded only here: Airflow's image has no scikit-learn and altair, and does not need them.
    from f1platform import tracks

    try:
        races = tracks.read_races()
    except FileNotFoundError:
        report_problem("\nThe lap table is missing. Run this first: python -m f1platform features")
        return 1
    track_laps = tracks.download_fast_laps(make_openf1_client(), races)
    saved = pd.read_parquet(tracks.TRACK_LAPS_PATH) if tracks.TRACK_LAPS_PATH.exists() else None
    try:
        track_laps = pd.concat([track_laps, tracks.download_old_laps(saved)], ignore_index=True)
    except Exception as error:      # FastF1 can fail in many ways, and the other tracks are fine
        report_problem(f"\nNo maps for the tracks of 2021 and 2022: {error}")
    path = tracks.save_track_laps(track_laps)
    print(f"\n{track_laps['circuit_id'].nunique()} tracks saved -> {path}")
    return 0


def build_page_tables(make_tables) -> int:
    """Make the small tables for a tab of the page, and save them. No download."""
    from f1platform import driver_car  # only here, for the same reason as in run_tracks

    try:
        tables = make_tables()
    except FileNotFoundError as error:
        report_problem(f"\nA table is missing: {error.filename}\n"
                       "Run this first: python -m f1platform features")
        return 1
    for path, table in zip(driver_car.save_tables(tables), tables.values(), strict=True):
        print(f"{len(table)} rows -> {path}")
    return 0


def run_drivers(args: argparse.Namespace) -> int:
    """The gaps between teammates and the pace of the teams."""
    from f1platform import driver_car

    return build_page_tables(driver_car.make_tables)


def run_history(args: argparse.Namespace) -> int:
    """Old seasons for the results pages and for our tests. Seasons that are there are skipped."""
    from f1platform import first_seasons, history
    new = first_seasons.download() + history.download()
    print(f"\nDone: {len(new)} new seasons in {history.HISTORY}")
    return 0


def run_seasons(args: argparse.Namespace) -> int:
    """Podiums and champions since 1950 from Jolpica, together with our own results since 1950."""
    from f1platform import seasons_page, track_history

    track_history.download()
    return build_page_tables(seasons_page.make_tables)


def run_simulator(args: argparse.Namespace) -> int:
    """The results, the sizes of the dice, and the chances after every round."""
    from f1platform import simulator_page

    return build_page_tables(simulator_page.make_tables)


def run_diary(args: argparse.Namespace) -> int:
    """Write first, race later. A page that is written can never be changed."""
    from f1platform import diary

    if args.check:
        pages = diary.read(diary.book())
        problems = diary.check_chain(pages)
        print("\n".join(problems) or f"{len(pages)} pages, and nobody changed them")
        return 1 if problems else 0
    try:
        page = diary.write_next()
    except FileNotFoundError as error:
        report_problem(f"\nA table is missing: {error.filename}\nFor page 1, run this first: "
                       "python -m f1platform forecast")
        return 1
    except ValueError as error:
        report_problem(f"\nNo new page: {error}")
        return 1
    print(f"Page {page['page']} is written in {diary.book()}\n"
          f"Written at:  {page['written_at']}\nFingerprint: {page['fingerprint'][:16]}...\n"
          f"Now push it before {page['deadline']}")
    return 0


def run_forecast(args: argparse.Namespace) -> int:
    """Play 2027, and forecast 14 old seasons to see how good we are. About one minute."""
    from f1platform import forecast_page, history

    if not history.HISTORY.exists():
        report_problem("\nThe old seasons are missing. Run this first: python -m f1platform history")
        return 1
    return build_page_tables(forecast_page.make_tables)


def run_title(args: argparse.Namespace) -> int:
    """All the points, and the surprise drives."""
    from f1platform import title_page

    return build_page_tables(title_page.make_tables)


# command name -> the function that runs it
COMMANDS = {
    "jolpica": run_jolpica,
    "openf1": run_openf1,
    "openf1-sync": run_openf1_sync,
    "fastf1-sync": run_fastf1_sync,
    "manifest": run_manifest,
    "silver": run_silver,
    "silver-openf1": run_silver_openf1,
    "silver-fastf1": run_silver_fastf1,
    "crosswalk": run_crosswalk,
    "fill-gaps": run_fill_gaps,
    "telemetry": run_telemetry,
    "warehouse": run_warehouse,
    "alert": run_alert,
    "report": run_report,
    "features": run_features,
    "tracks": run_tracks,
    "drivers": run_drivers,
    "title": run_title,
    "history": run_history,
    "seasons": run_seasons,
    "simulator": run_simulator,
    "forecast": run_forecast,
    "diary": run_diary,
}


# These need at least one finished race
NEEDS_A_RACE = {"silver-openf1", "crosswalk", "warehouse"}


def main(argv: list[str] | None = None) -> int:
    """Read the command line, run the chosen command, return an exit code (0 = OK)."""
    args = build_parser().parse_args(argv)
    setup_logging(settings.log_level)
    season = getattr(args, "season", None) or getattr(args, "year", None)

    def work() -> int:
        if args.command in NEEDS_A_RACE and season and not season_has_started(season):
            report_problem(f"\nNo race has finished in {season} yet, so there is nothing to do.")
            return SKIPPED
        return COMMANDS[args.command](args)

    if args.command in ("manifest", "alert", "report") or getattr(args, "dry_run", False):
        return work()                    # nothing changes in the data, so there is nothing to log
    return run_logged(args.command, season, work)
