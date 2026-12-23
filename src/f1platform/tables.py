"""The tables of the gold layer: what they are called, their columns and their rules.

Dimension tables describe things (races, drivers, teams, circuits), one row per thing.
Each one has two keys:
    ..._key   a short number that PostgreSQL gives out; other tables point to it
    ..._id    the name the API uses; must be unique, so nothing is stored twice
"""
from sqlalchemy import (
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
    Column("session_key", Integer, unique=True),                   # OpenF1; empty before 2023
    UniqueConstraint("season", "round"),
)
