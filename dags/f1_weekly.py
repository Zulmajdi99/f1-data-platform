"""The F1 pipeline: download, clean, link and load one season, every Tuesday in the F1 season."""

import subprocess
from datetime import timedelta

import pendulum
from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG, Param

F1 = "/opt/f1/.venv/bin/python -m f1platform "  # our own Python, inside the container
SEASON = "{{ params.season or dag_run.run_after.year }}"  # empty box = the year of the run


def send_alert(context):
    """Airflow calls this when a task has failed for good, after its last try."""
    task = context["ti"]
    subprocess.run([*F1.split(), "alert", "--task", task.task_id, "--run-id", task.run_id])


with DAG(
    dag_id="f1_weekly",
    schedule="0 8 * 3-12 2",  # 08:00 every Tuesday, March to December
    start_date=pendulum.datetime(2026, 1, 1, tz="Asia/Kuala_Lumpur"),
    catchup=False,            # after a break, do not run every missed week
    max_active_runs=1,        # never two runs at once: they would write the same files
    default_args={
        "retries": 2,                             # try again twice before giving up
        "retry_delay": timedelta(minutes=5),      # wait between two tries
        "execution_timeout": timedelta(hours=1),  # stop a task that hangs
        "on_failure_callback": send_alert,        # then send me an email
    },
    params={"season": Param(None, type=["null", "integer"], minimum=2023,
                            description="Leave empty for the current season")},
    tags=["f1"],
):
    jolpica = BashOperator(task_id="jolpica", bash_command=F1 + "jolpica --season " + SEASON)
    silver = BashOperator(task_id="silver", bash_command=F1 + "silver --season " + SEASON)

    openf1_sync = BashOperator(task_id="openf1_sync",
                               bash_command=F1 + "openf1-sync --year " + SEASON)
    silver_openf1 = BashOperator(task_id="silver_openf1",
                                 bash_command=F1 + "silver-openf1 --year " + SEASON)

    crosswalk = BashOperator(task_id="crosswalk", bash_command=F1 + "crosswalk --season " + SEASON)
    warehouse = BashOperator(task_id="warehouse", bash_command=F1 + "warehouse --season " + SEASON)

    jolpica >> silver
    openf1_sync >> silver_openf1
    [silver, silver_openf1] >> crosswalk >> warehouse
