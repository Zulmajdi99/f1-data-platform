"""A small neural network, built with PyTorch. This file needs the "ml" packages.

    10 clues ──► 16 little calculators ("neurons") ──► chance of a podium

Every line between them has a weight. The network starts with random weights, looks at how wrong
it is, and changes every weight a tiny bit in the right direction. One look at all races of the
past is called an epoch. It does that many times.
"""
from collections.abc import Callable, Sequence

import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

from f1platform.features import FEATURES
from f1platform.models import clues_of
from f1platform.scoring import Method, score_podium

NEURONS = 16
EPOCHS = 150
LEARNING_RATE = 0.01        # how big each small change is
FORGET = 0.2                # dropout: ignore 20% of the neurons at random, so none gets lazy
TEAM = 5                    # train 5 networks with different random starts, and take the average


def best_device() -> str:
    """The NVIDIA graphics card if PyTorch can use it, otherwise the normal processor."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def build_network(clues: int, neurons: int = NEURONS) -> nn.Sequential:
    """The layers, from the clues to one number per driver."""
    return nn.Sequential(nn.Linear(clues, neurons), nn.ReLU(), nn.Dropout(FORGET),
                         nn.Linear(neurons, 1))


def prepare(past: pd.DataFrame, clues: Sequence[str]) -> Pipeline:
    """Fill empty clues and put them on one scale, like in models.py. Learned from the past only."""
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                         StandardScaler()).fit(clues_of(past, clues))


def to_tensor(numbers, device: str) -> torch.Tensor:
    """A tensor is PyTorch's own kind of table. It can live on the graphics card."""
    return torch.tensor(numbers, dtype=torch.float32, device=device)


def chances(network: nn.Module, x: torch.Tensor) -> list[float]:
    """Ask the network, without learning."""
    network.eval()                                  # exam mode: use all neurons
    with torch.no_grad():
        return torch.sigmoid(network(x)).squeeze(1).cpu().tolist()


def train_network(x: torch.Tensor, y: torch.Tensor, seed: int = 0, epochs: int = EPOCHS,
                  neurons: int = NEURONS,
                  after_epoch: Callable[[int, nn.Module], None] | None = None) -> nn.Module:
    """Train one network. after_epoch lets you watch it while it learns."""
    torch.manual_seed(seed)                         # the same random start every time
    network = build_network(x.shape[1], neurons).to(x.device)
    how_wrong = nn.BCEWithLogitsLoss()
    helper = torch.optim.Adam(network.parameters(), lr=LEARNING_RATE)
    for epoch in range(1, epochs + 1):
        network.train()                             # learning mode
        helper.zero_grad()                          # forget the previous step
        wrong = how_wrong(network(x).squeeze(1), y)     # 1. guess and measure the mistake
        wrong.backward()                                # 2. which weights caused it?
        helper.step()                                   # 3. change them a tiny bit
        if after_epoch:
            after_epoch(epoch, network)
    return network


def podium_network(clues: Sequence[str] = FEATURES, team: int = TEAM, epochs: int = EPOCHS,
                   neurons: int = NEURONS, device: str = "cpu") -> Method:
    """The network, ready for a podium exam: the average chance of a small team of networks.
    It uses the normal processor: our table is so small that sending it to the graphics card
    takes longer than the work itself, and this way everybody gets the same result."""
    def method(past: pd.DataFrame, exam: pd.DataFrame) -> pd.Series:
        ready = prepare(past, clues)
        x = to_tensor(ready.transform(clues_of(past, clues)), device)
        y = to_tensor(past["podium"].to_numpy(dtype="float32"), device)
        x_exam = to_tensor(ready.transform(clues_of(exam, clues)), device)
        answers = [chances(train_network(x, y, seed, epochs, neurons), x_exam)
                   for seed in range(team)]
        return pd.DataFrame(answers, columns=exam.index).mean()
    return method


def watch_learning(past: pd.DataFrame, exam: pd.DataFrame, clues: Sequence[str] = FEATURES,
                   epochs: int = 1500, neurons: int = 64, every: int = 10) -> pd.DataFrame:
    """Train one big network for a long time and write down its miss as it learns.
    Only for looking: never use the exam to decide when to stop."""
    ready = prepare(past, clues)
    x, x_exam = (to_tensor(ready.transform(clues_of(df, clues)), "cpu") for df in (past, exam))
    y = to_tensor(past["podium"].to_numpy(dtype="float32"), "cpu")
    diary = []

    def look(epoch: int, network: nn.Module) -> None:
        if epoch % every == 0:
            row = {"epoch": epoch}
            for name, df, numbers in [("on the past", past, x), ("in the exam", exam, x_exam)]:
                chance = pd.Series(chances(network, numbers), index=df.index)
                row[name] = score_podium(df, chance)["miss"]
            diary.append(row)

    train_network(x, y, epochs=epochs, neurons=neurons, after_epoch=look)
    return pd.DataFrame(diary).set_index("epoch")
