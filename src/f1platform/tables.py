"""The tables of the gold layer: what they are called, their columns and their rules.

Dimension tables describe things (races, drivers, teams, circuits), one row per thing.
Each one has two keys:
    ..._key   a short number that PostgreSQL gives out; other tables point to it
    ..._id    the name the API uses; must be unique, so nothing is stored twice

Fact tables hold what happened, mostly as numbers. Their "grain" says what one row means:
    fact_race_result   one driver in one race
    fact_sprint_result one driver in one sprint
    fact_lap           one lap of one driver in one race
    fact_pit_stop      one pit stop of one driver in one race
"""
from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Column,
    Date,
    DateTime,
    Double,
    ForeignKey,
    Identity,
    Integer,
    MetaData,
    Table,
    Text,
    UniqueConstraint,
)

metadata = MetaData()   # the list of all our tables

# ---------- Dimensions ----------


def number_key(name: str) -> Column:
    """A primary key that PostgreSQL fills in by itself: 1, 2, 3, ..."""
    return Column(name, Integer, Identity(always=True), primary_key=True)


dim_circuit = Table(
    "dim_circuit", metadata,
    number_key("circuit_key"),
    Column("circuit_id", Text, nullable=False, unique=True),       # "monza"
    Column("circuit_name", Text, nullable=False),
    Column("locality", Text),
    Column("country", Text),
    Column("latitude", Double),
    Column("longitude", Double),
)

dim_driver = Table(
    "dim_driver", metadata,
    number_key("driver_key"),
    Column("driver_id", Text, nullable=False, unique=True),        # "norris"
    Column("driver_code", Text),                                   # "NOR"
    Column("given_name", Text, nullable=False),
    Column("family_name", Text, nullable=False),
    Column("date_of_birth", Date),
    Column("nationality", Text),
)

dim_team = Table(
    "dim_team", metadata,
    number_key("team_key"),
    Column("constructor_id", Text, nullable=False, unique=True),   # "mclaren"
    Column("team_name", Text, nullable=False),
    Column("nationality", Text),
)

dim_race = Table(
    "dim_race", metadata,
    number_key("race_key"),
    Column("season", Integer, nullable=False),
    Column("round", Integer, nullable=False),
    Column("race_name", Text, nullable=False),
    Column("circuit_key", ForeignKey("dim_circuit.circuit_key"), nullable=False),
    Column("race_date_local", Date, nullable=False),
    Column("race_start_utc", DateTime(timezone=True)),             # unknown for very old races
    Column("session_key", Integer, unique=True),                   # F1's own number for the race
    UniqueConstraint("season", "round"),
)

# ---------- Facts ----------


def points_to(dimension: str, **options) -> Column:
    """A foreign key, e.g. points_to("driver") -> driver_key, which must exist in dim_driver."""
    key = f"{dimension}_key"
    return Column(key, ForeignKey(f"dim_{dimension}.{key}"), nullable=False, **options)


def result_table(name: str) -> Table:
    """Races and sprints have the same columns, so they share one description."""
    return Table(
        name, metadata,
        points_to("race", primary_key=True),
        points_to("driver", primary_key=True),      # race + driver together = one row
        points_to("team"),
        Column("car_number", Integer, nullable=False),
        Column("grid", Integer),                     # 0 = started from the pit lane
        Column("position", Integer, nullable=False),
        Column("position_text", Text),               # "1", "R" retired, "D" disqualified, ...
        Column("points", Double, nullable=False),
        Column("laps", Integer, nullable=False),
        Column("status", Text),
        Column("race_time_ms", BigInteger),          # empty when there is no finishing time
        Column("fastest_lap_number", Integer),
        Column("fastest_lap_seconds", Double),
    )


fact_race_result = result_table("fact_race_result")
fact_sprint_result = result_table("fact_sprint_result")   # race_key = the race of that weekend

fact_lap = Table(
    "fact_lap", metadata,
    points_to("race", primary_key=True),
    points_to("driver", primary_key=True),
    Column("lap_number", Integer, primary_key=True),
    points_to("team"),
    Column("lap_start_utc", DateTime(timezone=True)),
    Column("lap_seconds", Double),               # empty for unfinished laps
    Column("sector_1_seconds", Double),
    Column("sector_2_seconds", Double),
    Column("sector_3_seconds", Double),
    Column("speed_i1_kph", Integer),
    Column("speed_i2_kph", Integer),
    Column("speed_trap_kph", Integer, index=True),
    Column("is_pit_out_lap", Boolean),
    Column("stint_number", Integer),
    Column("compound", Text),                    # SOFT, MEDIUM, HARD, INTERMEDIATE, WET
    Column("tyre_age_laps", Integer),            # laps already on the tyres when the lap starts
    Column("data_source", Text),                 # openf1, fastf1, or jolpica (a filled gap)
)

fact_pit_stop = Table(
    "fact_pit_stop", metadata,
    points_to("race", primary_key=True),
    points_to("driver", primary_key=True),
    Column("lap_number", Integer, primary_key=True),
    points_to("team"),
    Column("pit_time_utc", DateTime(timezone=True)),
    Column("pit_lane_seconds", Double),
    Column("stationary_seconds", Double),        # empty for older races
    Column("data_source", Text),                 # openf1, fastf1, or jolpica (a filled gap)
)


# ---------- The logbook (monitoring) ----------

log_run = Table(                                 # one row = one command that was run
    "log_run", metadata,
    number_key("run_key"),
    Column("command", Text, nullable=False),     # "silver", "warehouse", ...
    Column("season", Integer),                   # empty when the command covers every season
    Column("airflow_run_id", Text),              # empty when you ran it by hand
    Column("started_at", DateTime(timezone=True), nullable=False),
    Column("finished_at", DateTime(timezone=True)),    # empty while it is still running
    Column("status", Text, nullable=False),
    Column("message", Text),                     # the reason, when it failed
    CheckConstraint("status IN ('running', 'success', 'failed')", name="log_run_status"),
)

log_check = Table(                               # one row = one check in one run
    "log_check", metadata,
    number_key("check_key"),
    Column("run_key", ForeignKey("log_run.run_key"), nullable=False, index=True),
    Column("source", Text, nullable=False),      # "jolpica", "openf1", "warehouse", ...
    Column("season", Integer),
    Column("session_key", Integer),              # filled in when the check is about one race
    Column("rule", Text, nullable=False),        # "results: exactly one winner per race"
    Column("result", Text, nullable=False),
    Column("problems", Text),                    # what was wrong; empty when it passed
    CheckConstraint("result IN ('pass', 'warn', 'fail')", name="log_check_result"),
)