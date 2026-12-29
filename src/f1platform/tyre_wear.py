"""How fast do tyres wear? One number per race, and a prediction for the next race.

wear = how many seconds per lap slower a car is after 10 extra laps on its tyres.

Before a race we know the wear of all earlier races, and nothing about the race itself.
"""
import numpy as np
import pandas as pd

from f1platform.scoring import RACE

PER_LAPS = 10       # wear is shown per 10 laps, because per lap it is a very small number
TRUST = 2           # the blend: the average of all circuits counts as 2 extra races

# ---------- Measuring ----------


def take_out_levels(numbers: pd.DataFrame, groups: list[list[pd.Series]],
                    rounds: int = 30) -> pd.DataFrame:
    """Subtract the average of every group, for one kind of group after the other.
    Taking out one average moves the other a little, so we repeat it until nothing moves."""
    for _ in range(rounds):
        for group in groups:
            numbers = numbers - numbers.groupby(group).transform("mean")
    return numbers


def measure_wear(laps: pd.DataFrame, fewest: int = 300) -> pd.DataFrame:
    """One row per dry race: the wear, and the number of clean laps it comes from.

    Fair comparison: we take out how fast each driver is, and how fast each lap of the race was
    (fuel, track). SOFT and HARD get their own level too, because a new soft is faster than a new
    hard. What is left is the age of the tyre."""
    clean = laps[laps["label"] == "clean"]
    numbers = clean[["lap_seconds", "tyre_age_laps"]].assign(
        soft=(clean["compound"] == "SOFT") * 1.0, hard=(clean["compound"] == "HARD") * 1.0)
    race = [clean["season"], clean["round"]]
    fair = take_out_levels(numbers, [[*race, clean["driver_id"]], [*race, clean["lap_number"]]])
    rows = []
    for (season, round_, name, circuit), rows_of_race in clean.groupby(
            [*RACE, "race_name", "circuit_id"]).groups.items():
        if len(rows_of_race) < fewest:
            continue
        lines = fair.loc[rows_of_race]
        answer, *_ = np.linalg.lstsq(lines[["tyre_age_laps", "soft", "hard"]].to_numpy(),
                                     lines["lap_seconds"].to_numpy(), rcond=None)
        rows.append({"season": season, "round": round_, "race_name": name, "circuit_id": circuit,
                     "wear": answer[0] * PER_LAPS, "clean_laps": len(rows_of_race)})
    return pd.DataFrame(rows)


def by_circuit(races: pd.DataFrame, fewest: int = 2) -> pd.DataFrame:
    """The average wear per circuit, with the lowest and highest race. Most wear first."""
    table = races.groupby("circuit_id")["wear"].agg(
        races="size", average="mean", lowest="min", highest="max")
    return table[table["races"] >= fewest].sort_values("average", ascending=False)


# ---------- Predicting: method(past, exam) -> the wear of every race in the exam ----------


def same_everywhere(past: pd.DataFrame, exam: pd.DataFrame) -> pd.Series:
    """The score to beat: every circuit gets the average of all earlier races."""
    return pd.Series(past["wear"].mean(), index=exam.index)


def this_circuit_only(past: pd.DataFrame, exam: pd.DataFrame) -> pd.Series:
    """The average of the earlier races on this circuit. A new circuit gets the overall average."""
    known = past.groupby("circuit_id")["wear"].mean()
    return exam["circuit_id"].map(known).fillna(past["wear"].mean())


def blend(past: pd.DataFrame, exam: pd.DataFrame) -> pd.Series:
    """Mix both. With few races on a circuit we lean on the overall average, and with every
    extra race we trust the circuit more."""
    overall = past["wear"].mean()
    circuits = past.groupby("circuit_id")["wear"].agg(["sum", "size"])
    mixed = (circuits["sum"] + TRUST * overall) / (circuits["size"] + TRUST)
    return exam["circuit_id"].map(mixed).fillna(overall)


def score_wear(exam: pd.DataFrame, wear: pd.Series) -> dict:
    """How far the predicted wear is from the measured wear, on average. Lower is better."""
    return {"races": len(exam), "seconds_off": (exam["wear"] - wear).abs().mean()}
