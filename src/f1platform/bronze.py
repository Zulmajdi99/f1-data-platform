"""Bronze layer: save raw API responses to disk, exactly as received."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

# src/f1platform/bronze.py -> parents[2] is the project folder
PROJECT_ROOT = Path(__file__).resolve().parents[2]
BRONZE_ROOT = PROJECT_ROOT / "data" / "bronze"
MANIFEST_NAME = "_manifest.jsonl"


def utc_now() -> datetime:
    """The current time in UTC (we store every time in UTC)."""
    return datetime.now(timezone.utc)


def build_bronze_path(source: str, endpoint: str, partitions: dict,
                      extracted_at: datetime, root: Path = BRONZE_ROOT) -> Path:
    """Where one raw response is saved, e.g.
    data/bronze/jolpica/results/season=2024/20261221T062848_123456Z.json
    """
    folder = Path(root) / source / endpoint
    for key, value in partitions.items():
        folder = folder / f"{key}={value}"
    filename = extracted_at.strftime("%Y%m%dT%H%M%S_%fZ") + ".json"
    return folder / filename


def fingerprint(records: list) -> str:
    """A short code that is the same whenever the data is the same (SHA-256)."""
    text = json.dumps(records, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def append_manifest(entry: dict, root: Path = BRONZE_ROOT) -> None:
    """Add one line to the logbook. We only ever add lines, never change old ones."""
    manifest_path = Path(root) / MANIFEST_NAME
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def read_manifest(root: Path = BRONZE_ROOT) -> list[dict]:
    """Every logbook line, oldest first ([] if nothing has been landed yet)."""
    manifest_path = Path(root) / MANIFEST_NAME
    if not manifest_path.exists():
        return []
    with open(manifest_path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_bronze(records: list, source: str, endpoint: str, partitions: dict,
                 params: dict | None = None, root: Path = BRONZE_ROOT) -> Path:
    """Save one extractor result as a new bronze file, log it, and return its path.

    The file holds a 'metadata' tag plus the 'data' exactly as received.
    """
    root = Path(root)
    extracted_at = utc_now()
    path = build_bronze_path(source, endpoint, partitions, extracted_at, root)

    metadata = {
        "source": source,
        "endpoint": endpoint,
        "partitions": partitions,
        "params": params or {},
        "extracted_at": extracted_at.isoformat(),
        "record_count": len(records),
    }
    envelope = {"metadata": metadata, "data": records}
    content = json.dumps(envelope, ensure_ascii=False, indent=2).encode("utf-8")

    if path.exists():  # rule 2: never overwrite
        raise FileExistsError(f"Bronze file already exists: {path}")

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".json.tmp")
    tmp_path.write_bytes(content)
    tmp_path.replace(path)  # appears in one go, never half-written

    # The logbook line is written only AFTER the file is safely in place.
    append_manifest({
        "file": path.relative_to(root).as_posix(),
        **metadata,
        "bytes": len(content),
        "data_sha256": fingerprint(records),
    }, root)
    return path