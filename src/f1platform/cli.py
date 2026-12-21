"""Command-line tool: run the pipeline from the terminal, no notebook needed.

Examples:
    python -m f1platform jolpica --season 2024
    python -m f1platform openf1 --year 2024 --session-key 9472
    python -m f1platform manifest
"""
import argparse

from f1platform.bronze import BRONZE_ROOT, read_manifest
from f1platform.clients import make_jolpica_client, make_openf1_client
from f1platform.landing import land_jolpica_season, land_openf1_session
from f1platform.logging_config import setup_logging


def build_parser() -> argparse.ArgumentParser:
    """Describe every command and option the tool understands."""
    parser = argparse.ArgumentParser(
        prog="f1platform",
        description="F1 data platform: land raw API data in bronze.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    jolpica_cmd = subparsers.add_parser("jolpica", help="Land one Jolpica season in bronze")
    jolpica_cmd.add_argument("--season", type=int, required=True, help="e.g. 2024")

    openf1_cmd = subparsers.add_parser("openf1", help="Land one OpenF1 session in bronze")
    openf1_cmd.add_argument("--year", type=int, required=True, help="e.g. 2024")
    openf1_cmd.add_argument("--session-key", type=int, required=True, help="e.g. 9472")

    subparsers.add_parser("manifest", help="Show what is in bronze")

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


# command name -> the function that runs it
COMMANDS = {
    "jolpica": run_jolpica,
    "openf1": run_openf1,
    "manifest": run_manifest,
}


def main(argv: list[str] | None = None) -> int:
    """Read the command line, run the chosen command, return an exit code (0 = OK)."""
    args = build_parser().parse_args(argv)
    setup_logging("INFO")
    return COMMANDS[args.command](args)