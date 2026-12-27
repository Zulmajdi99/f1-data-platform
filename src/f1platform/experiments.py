"""The recipe book: write down every model we try, with its settings and its scores.

MLflow does the writing. Everything stays on this computer, in data/mlflow. To read the book as
a web page, run this in the project folder and open http://localhost:5000:

    mlflow ui --backend-store-uri sqlite:///data/mlflow/mlflow.db
"""
import os
from collections.abc import Mapping
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")      # send no usage data to anybody

import mlflow  # noqa: E402  (the line above has to come first)
import pandas as pd  # noqa: E402

from f1platform.scoring import Method, score_finish, score_podium, scoreboard  # noqa: E402
from f1platform.settings import settings as project  # noqa: E402

BOOK_FOLDER = project.data_dir / "mlflow"
PODIUM, FINISH = "podium", "finishing place"            # the two chapters of the book


def open_book(chapter: str, folder: Path | None = None) -> None:
    """Tell MLflow where the book is and which chapter we write in. Makes them if needed."""
    folder = (folder or BOOK_FOLDER).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{(folder / 'mlflow.db').as_posix()}")
    if mlflow.get_experiment_by_name(chapter) is None:
        mlflow.create_experiment(chapter, artifact_location=(folder / "files").as_uri())
    mlflow.set_experiment(chapter)


def total_scores(board: pd.DataFrame, chapter: str) -> dict[str, float]:
    """One score for all practice exams together."""
    if chapter == FINISH:
        return {"places_off": float(board["places_off"].mean())}
    right, picks = int(board["right"].sum()), int(board["picks"].sum())
    return {"right": right, "picks": picks, "percent": 100 * right / picks,
            "miss": float(board["miss"].mean())}


def write_down(name: str, method: Method, table: pd.DataFrame, chapter: str = PODIUM,
               settings: Mapping | None = None, folder: Path | None = None) -> dict[str, float]:
    """Let a method take the practice exams, and save its settings and scores in the book."""
    board = scoreboard(table, {name: method}, score_finish if chapter == FINISH else score_podium)
    total = total_scores(board, chapter)
    mark = "places_off" if chapter == FINISH else "percent"

    open_book(chapter, folder)
    with mlflow.start_run(run_name=name):
        mlflow.log_params({key: ", ".join(value) if isinstance(value, list | tuple) else value
                           for key, value in (settings or {}).items()})
        mlflow.log_metrics(total)
        for row in board.to_dict("records"):            # a small line chart on the web page
            mlflow.log_metric(f"{mark}_by_season", row[mark], step=row["season"])
    return total


def read_book(chapter: str = PODIUM, folder: Path | None = None) -> pd.DataFrame:
    """The newest try of every recipe, the best score first."""
    open_book(chapter, folder)
    runs = mlflow.search_runs(experiment_names=[chapter], filter_string="status = 'FINISHED'",
                              order_by=["attributes.start_time DESC"])
    if runs.empty:
        return pd.DataFrame()
    runs = runs.rename(columns={"tags.mlflow.runName": "recipe"}).drop_duplicates("recipe")
    best = "places_off" if chapter == FINISH else "miss"
    scores = [column for column in runs if column.startswith("metrics.")
              and not column.endswith("_by_season")]
    choices = [column for column in runs if column.startswith("params.")]
    book = runs[["recipe", *scores, *choices]].rename(columns=lambda name: name.split(".")[-1])
    whole = {name: "Int64" for name in ("right", "picks") if name in book}
    return book.astype(whole).sort_values(best).reset_index(drop=True)
