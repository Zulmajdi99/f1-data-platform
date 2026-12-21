"""Tests for the command-line tool: argument parsing, exit codes and printed output."""
import functools
from datetime import datetime, timedelta, timezone

import pytest

from f1platform import bronze, cli
from f1platform.bronze import read_manifest, write_bronze


# ---------- argparse: reading the command line ----------

def test_parser_reads_jolpica_season_as_a_number():
    args = cli.build_parser().parse_args(["jolpica", "--season", "2024"])
    assert args.command == "jolpica"
    assert args.season == 2024  # a number, not the text "2024"


def test_parser_reads_openf1_session_key():
    args = cli.build_parser().parse_args(["openf1", "--year", "2024", "--session-key", "9472"])
    assert (args.year, args.session_key) == (2024, 9472)


@pytest.mark.parametrize("argv", [
    [],                                # no command at all
    ["jolpica"],                       # --season missing
    ["jolpica", "--season", "abc"],    # not a number
    ["openf1", "--year", "2024"],      # --session-key missing
    ["pitstop"],                       # unknown command
])
def test_bad_command_lines_exit_with_code_2(argv):
    with pytest.raises(SystemExit) as exit_info:
        cli.main(argv)
    assert exit_info.value.code == 2


# ---------- running commands (with fakes, no internet) ----------

def test_jolpica_command_lands_the_season_and_returns_0(monkeypatch, capsys):
    landed = {}

    def fake_land(client, season):
        landed["season"] = season
        return [cli.BRONZE_ROOT / "jolpica" / "races" / "season=2024" / "a.json"]

    monkeypatch.setattr(cli, "make_jolpica_client", lambda: "fake client")
    monkeypatch.setattr(cli, "land_jolpica_season", fake_land)

    assert cli.main(["jolpica", "--season", "2024"]) == 0
    assert landed == {"season": 2024}
    out = capsys.readouterr().out
    assert "Done: 1 files saved for Jolpica season 2024" in out
    assert "jolpica/races/season=2024/a.json" in out


@pytest.fixture
def temp_bronze(tmp_path, monkeypatch):
    """Point the manifest command at an empty temporary bronze folder."""
    monkeypatch.setattr(cli, "read_manifest", functools.partial(read_manifest, tmp_path))
    return tmp_path


def test_manifest_on_empty_bronze(temp_bronze, capsys):
    assert cli.main(["manifest"]) == 0
    assert "Bronze is empty" in capsys.readouterr().out


def test_manifest_spots_same_and_changed_data(temp_bronze, monkeypatch, capsys):
    # Each write gets its own moment, one second apart, so file names never clash.
    start = datetime(2024, 1, 1, tzinfo=timezone.utc)
    moments = (start + timedelta(seconds=i) for i in range(100))
    monkeypatch.setattr(bronze, "utc_now", lambda: next(moments))

    write = functools.partial(write_bronze, root=temp_bronze)
    write([1, 2], "jolpica", "races", {"season": 2023})
    write([1, 2], "jolpica", "races", {"season": 2023})        # same data again
    write([1], "jolpica", "results", {"season": 2023})
    write([1, 2, 3], "jolpica", "results", {"season": 2023})   # data changed

    assert cli.main(["manifest"]) == 0
    lines = capsys.readouterr().out.splitlines()
    races = next(line for line in lines if " races " in line)
    results = next(line for line in lines if " results " in line)
    assert races.rstrip().endswith("yes")
    assert results.rstrip().endswith("no, changed")
    assert "4 files in 2 partitions" in lines[-1]