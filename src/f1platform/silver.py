"""Silver layer: read the newest bronze files and turn them into clean tables."""
import json
from pathlib import Path

from f1platform.bronze import BRONZE_ROOT


def partition_folder(source, endpoint, partitions, root=None):
    """Build the shelf path, e.g. bronze/jolpica/results/season=2024."""
    root = Path(root) if root is not None else BRONZE_ROOT
    folder = root / source / endpoint
    for key, value in partitions.items():
        folder = folder / f"{key}={value}"
    return folder


def latest_bronze_file(source, endpoint, partitions, root=None):
    """Return the newest bronze file on a shelf (filenames are UTC timestamps)."""
    folder = partition_folder(source, endpoint, partitions, root)
    files = sorted(folder.glob("*.json"))  # *.json skips any half-written .tmp files
    if not files:
        raise FileNotFoundError(f"No bronze files in {folder}")
    return files[-1]


def read_bronze(path):
    """Open one bronze file and return (metadata, data)."""
    envelope = json.loads(Path(path).read_text(encoding="utf-8"))
    return envelope["metadata"], envelope["data"]


def load_latest(source, endpoint, partitions, root=None):
    """Find the newest bronze file on a shelf and read it."""
    path = latest_bronze_file(source, endpoint, partitions, root)
    metadata, data = read_bronze(path)
    return path, metadata, data