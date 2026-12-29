"""A neural network with memory (LSTM) that forecasts lap times. Needs the "ml" packages.

The trees in forecast.py get a summary, such as "the average of the last 3 laps". This network
reads the last 10 laps one by one, in order, and decides by itself what to remember.

    lap 21 ──► lap 22 ──► ... ──► lap 30 ──► memory (32 numbers) ┐
                                                                 ├──► change of the lap time
                          the same clues as the trees ───────────┘
"""
from collections.abc import Callable

import numpy as np
import pandas as pd
import torch
from torch import nn

from f1platform.forecast import CLUES, DRIVER, STINT, field_until_lap_before, make_forecast_table
from f1platform.network import best_device, to_tensor
from f1platform.tyre_wear import RACE

STORY = 10              # how many laps the network reads
MEMORY = 32             # how many numbers it can remember
EPOCHS = 10             # how often it sees all laps of the past
BATCH = 512             # it learns from 512 moments at a time
LEARNING_RATE = 0.004
TEAM = 3                # the average of 3 networks with different random starts
LIMIT = 5.0             # bigger numbers are cut off, so one strange lap cannot shout too loudly

OWN = [f"own_{back}" for back in reversed(range(STORY))]            # oldest lap first
OTHERS = [f"others_{back}" for back in reversed(range(STORY))]

# ---------- The stories ----------


def make_story_table(laps: pd.DataFrame, ahead: int = 1) -> pd.DataFrame:
    """The forecast table, plus the last 10 laps of every moment in their own columns.

    own_0 is the current lap, own_1 the lap before, and so on, on the same tyres. others_0 is the
    middle car, as far as it is known (up to the lap before). All are differences in seconds
    from the driver's last 3 laps, or from the last 3 laps of the field."""
    table = make_forecast_table(laps, ahead)
    clean = laps[laps["label"] == "clean"].sort_values([*DRIVER, "lap_number"], ignore_index=True)
    known = field_until_lap_before(clean)[[*RACE, "lap_number", "field"]]
    clean = clean.merge(known, on=[*RACE, "lap_number"], how="left")
    stint = clean.groupby(STINT)
    columns = {}
    for back in range(STORY):
        columns[f"own_{back}"] = stint["lap_seconds"].shift(back)
        columns[f"others_{back}"] = stint["field"].shift(back)
    stories = pd.concat([clean[[*DRIVER, "lap_number"]], pd.DataFrame(columns)], axis=1)
    table = table.merge(stories, on=[*DRIVER, "lap_number"], how="left", validate="one_to_one")
    table[OWN] = table[OWN].sub(table["average_3"], axis=0)
    table[OTHERS] = table[OTHERS].sub(table["average_3"] - table["gap_to_field"], axis=0)
    return table


def read_stories(table: pd.DataFrame) -> np.ndarray:
    """Moments x 10 laps x 3 numbers: the own lap, the other cars, and 1 if this lap exists.
    A new tyre has no 10 laps yet. The missing laps become 0, 0, 0."""
    own, others = table[OWN].to_numpy("float32"), table[OTHERS].to_numpy("float32")
    exists = ~np.isnan(own)
    story = np.stack([np.nan_to_num(own), np.nan_to_num(others), exists], axis=2)
    return story.clip(-LIMIT, LIMIT).astype("float32")


# ---------- The network ----------


class LapMemory(nn.Module):
    """Reads the story lap by lap, then looks at the memory and the clues together."""

    def __init__(self, clues: int, memory: int = MEMORY):
        super().__init__()
        self.reader = nn.LSTM(input_size=3, hidden_size=memory, batch_first=True)
        self.decide = nn.Sequential(nn.Linear(memory + clues, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, story: torch.Tensor, clues: torch.Tensor) -> torch.Tensor:
        _, (memory, _) = self.reader(story)         # what it remembers after the last lap
        return self.decide(torch.cat([memory[-1], clues], dim=1)).squeeze(1)


def train_memory(story: torch.Tensor, clues: torch.Tensor, change: torch.Tensor, seed: int = 0,
                 epochs: int = EPOCHS) -> LapMemory:
    """Train one network. Big steps in the middle, small steps at the end."""
    torch.manual_seed(seed)
    network = LapMemory(clues.shape[1]).to(story.device)
    helper = torch.optim.Adam(network.parameters())
    steps = epochs * len(range(0, len(change), BATCH))
    speed = torch.optim.lr_scheduler.OneCycleLR(helper, LEARNING_RATE, total_steps=steps)
    network.train()
    for _ in range(epochs):
        for batch in torch.randperm(len(change)).to(story.device).split(BATCH):
            helper.zero_grad()
            wrong = (network(story[batch], clues[batch]) - change[batch]).abs().mean()
            wrong.backward()
            helper.step()
            speed.step()
    return network.eval()


def memory_network(team: int = TEAM, epochs: int = EPOCHS, device: str | None = None) -> Callable:
    """The network as method(past, exam), like the trees. It needs a table with stories.
    It uses the graphics card when there is one."""
    def method(past: pd.DataFrame, exam: pd.DataFrame) -> pd.Series:
        where = device or best_device()
        middle = past[CLUES].median()
        numbers = past[CLUES].fillna(middle)
        mean, spread = numbers.mean(), numbers.std().replace(0, 1)

        def clues_of(df: pd.DataFrame) -> torch.Tensor:
            same_scale = (df[CLUES].fillna(middle) - mean) / spread
            return to_tensor(same_scale.clip(-LIMIT, LIMIT).to_numpy("float32"), where)

        story, clues = to_tensor(read_stories(past), where), clues_of(past)
        change = to_tensor((past["future_lap"] - past["average_3"]).to_numpy("float32"), where)
        exam_story, exam_clues = to_tensor(read_stories(exam), where), clues_of(exam)
        answers = []
        for seed in range(team):
            network = train_memory(story, clues, change, seed, epochs)
            with torch.no_grad():
                answers.append(network(exam_story, exam_clues).cpu().numpy())
        return exam["average_3"] + np.mean(answers, axis=0)
    return method


def together(*methods: Callable) -> Callable:
    """The average of several methods: two different views are often better than one."""
    def method(past: pd.DataFrame, exam: pd.DataFrame) -> pd.Series:
        return sum(one(past, exam) for one in methods) / len(methods)
    return method
