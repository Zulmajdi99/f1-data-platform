"""Alembic runs this file on every command. It connects Alembic to our database and tables."""
from logging.config import fileConfig

from alembic import context

from f1platform.database import make_engine
from f1platform.tables import metadata

if context.config.config_file_name is not None:
    fileConfig(context.config.config_file_name)      # how much Alembic prints

if context.is_offline_mode():
    raise SystemExit("Offline mode (--sql) is not set up in this project.")

# The address and password come from .env, just like in the rest of the project
with make_engine().connect() as connection:
    context.configure(connection=connection, target_metadata=metadata)
    with context.begin_transaction():
        context.run_migrations()
