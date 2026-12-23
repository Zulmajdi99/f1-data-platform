"""The connection to PostgreSQL, where the gold layer lives."""
from sqlalchemy import URL, Engine, create_engine

from f1platform.settings import Settings, settings


class DatabaseNotConfiguredError(Exception):
    """The database password is missing."""


def database_url(config: Settings = settings) -> URL:
    """Put the database address together from the settings."""
    if config.db_password is None or not config.db_password.get_secret_value():
        raise DatabaseNotConfiguredError("Add a line F1_DB_PASSWORD=... to your .env file")
    return URL.create(
        "postgresql+psycopg",            # PostgreSQL, spoken through the psycopg driver
        username=config.db_user,
        password=config.db_password.get_secret_value(),
        host=config.db_host,
        port=config.db_port,
        database=config.db_name,
    )


def make_engine(config: Settings = settings) -> Engine:
    """Create the engine. It connects only when it is first used."""
    return create_engine(database_url(config), connect_args={"connect_timeout": 5})
