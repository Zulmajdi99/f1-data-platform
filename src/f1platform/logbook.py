"""The logbook: write every run, and every check in it, to PostgreSQL.

The logbook only watches. If it cannot write (PostgreSQL is off, for example), it says so
and the real work goes on.
"""
import logging
import os
from collections.abc import Callable
from datetime import UTC, datetime

from sqlalchemy import insert, update
from sqlalchemy.exc import SQLAlchemyError

from f1platform.checks import REMEMBERED
from f1platform.database import DatabaseNotConfiguredError, make_engine
from f1platform.tables import log_check, log_run

logger = logging.getLogger(__name__)

PROBLEMS: list[str] = []     # what went wrong in this run, in words
SKIPPED = 99                 # exit code for "nothing to do". Airflow marks such a task as "skipped"


def report_problem(text: str) -> None:
    """Show a problem on the screen and remember it for the logbook."""
    print(text)
    PROBLEMS.append(text.strip())


def start_run(command: str, season: int | None) -> int | None:
    """Sign in: write the run as 'running'. Returns its number, or None if that is impossible."""
    try:
        with make_engine().begin() as connection:
            return connection.execute(
                insert(log_run)
                .values(command=command, season=season, status="running",
                        started_at=datetime.now(UTC),
                        airflow_run_id=os.environ.get("AIRFLOW_CTX_DAG_RUN_ID"))
                .returning(log_run.c.run_key)
            ).scalar_one()
    except DatabaseNotConfiguredError:
        logger.info("No database password in .env, so this run is not in the logbook")
    except SQLAlchemyError as error:
        logger.warning("This run is not in the logbook: %s", type(error).__name__)
    return None


def finish_run(run_key: int | None, status: str) -> None:
    """Sign out: write how the run ended, together with all its checks."""
    if run_key is None:
        return
    try:
        with make_engine().begin() as connection:
            connection.execute(
                update(log_run)
                .where(log_run.c.run_key == run_key)
                .values(status=status, finished_at=datetime.now(UTC),
                        message="\n".join(PROBLEMS) or None))
            if REMEMBERED:
                connection.execute(
                    insert(log_check), [{"run_key": run_key, **check} for check in REMEMBERED])
    except SQLAlchemyError as error:
        logger.warning("The end of run %d is not in the logbook: %s", run_key, type(error).__name__)


def run_logged(command: str, season: int | None, work: Callable[[], int]) -> int:
    """Sign in, do the work, sign out. Returns the exit code of the work (0 = OK)."""
    PROBLEMS.clear()
    REMEMBERED.clear()
    run_key = start_run(command, season)
    try:
        exit_code = work()
    except (Exception, KeyboardInterrupt) as error:      # a crash, or Ctrl+C
        PROBLEMS.append(f"{type(error).__name__}: {error}")
        finish_run(run_key, "failed")
        raise
    finish_run(run_key, "success" if exit_code in (0, SKIPPED) else "failed")
    return exit_code
