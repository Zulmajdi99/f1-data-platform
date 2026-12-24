"""The F1 pipeline: download, clean, link and load one season."""

import pendulum
from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG, Param

F1 = "/opt/f1/.venv/bin/python -m f1platform "  # our own Python, inside the container
SEASON = "{{ params.season }}"                  # Airflow fills this in when the run starts

with DAG(
    dag_id="f1_weekly",
    schedule=None,      # the alarm clock comes in step 5f
    max_active_runs=1,  # never two runs at once: they would write the same files
    params={"season": Param(pendulum.now("UTC").year, type="integer", minimum=2023)},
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