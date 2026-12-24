"""Practice DAG: a pit stop. Four tyres at the same time, then the car may go."""

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG

with DAG(
    dag_id="practice_pit_stop",
    schedule=None,  # no alarm clock yet: it runs only when you press Trigger
    tags=["practice"],
):
    car_stops = BashOperator(task_id="car_stops", bash_command="echo 'The car is in the box'")

    front_left = BashOperator(task_id="front_left", bash_command="sleep 2 && echo 'Front left done'")
    front_right = BashOperator(task_id="front_right", bash_command="sleep 2 && echo 'Front right done'")
    rear_left = BashOperator(task_id="rear_left", bash_command="sleep 2 && echo 'Rear left done'")
    rear_right = BashOperator(task_id="rear_right", bash_command="sleep 2 && echo 'Rear right done'")

    car_leaves = BashOperator(task_id="car_leaves", bash_command="echo 'Go, go, go!'")

    # >> means "then". A list means "these can run at the same time".
    car_stops >> [front_left, front_right, rear_left, rear_right] >> car_leaves