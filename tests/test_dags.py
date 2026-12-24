"""Tests for the Airflow DAGs. They need Airflow, so they run on GitHub and are skipped elsewhere."""
import subprocess
from pathlib import Path

import pytest

pytest.importorskip("airflow", reason="Airflow is only installed in the container")

from airflow.dag_processing.dagbag import DagBag  # noqa: E402

DAGS_FOLDER = Path(__file__).resolve().parents[1] / "dags"


@pytest.fixture(scope="module")
def dagbag():
    return DagBag(dag_folder=DAGS_FOLDER)


@pytest.fixture(scope="module")
def weekly(dagbag):
    return dagbag.dags["f1_weekly"]


def test_every_dag_file_loads(dagbag):
    assert dagbag.import_errors == {}
    assert set(dagbag.dags) == {"f1_weekly", "practice_pit_stop"}


def test_tasks_run_in_the_right_order(weekly):
    after = {task.task_id: task.downstream_task_ids for task in weekly.tasks}
    assert after == {
        "jolpica": {"silver"},
        "openf1_sync": {"silver_openf1"},
        "silver": {"crosswalk"},
        "silver_openf1": {"crosswalk"},
        "crosswalk": {"warehouse"},
        "warehouse": set(),
    }


def test_safety_settings(weekly):
    assert weekly.catchup is False
    assert weekly.max_active_runs == 1
    assert all(task.retries == 2 for task in weekly.tasks)


def test_every_command_exists(weekly):
    """A typing mistake such as 'crosswalkk' must fail here, not on a Tuesday morning."""
    for task in weekly.tasks:
        python, dash_m, package, command, *_ = task.bash_command.split()
        result = subprocess.run([python, dash_m, package, command, "--help"], capture_output=True)
        assert result.returncode == 0, f"{task.task_id}: unknown command {command}"
