"""Dataset loading, label normalization, and provenance checks."""

from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import re

import pandas as pd


@dataclass(frozen=True)
class DatasetBundle:
    frame: pd.DataFrame
    label_column: str
    source_path: str
    source_sha256: str
    rows: int
    columns: list[str]


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_label(value: object) -> str:
    text = re.sub(r"\s+", " ", str(value).strip()).lower()
    aliases = {"benign": "benign", "normal": "benign", "normal traffic": "benign", "0": "benign", "attack": "attack", "malicious": "attack", "1": "attack"}
    return aliases.get(text, text)


def load_csv_dataset(path: str | Path, label_column: str) -> DatasetBundle:
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Dataset not found: {source}. Download it from the documented official source and pass the local CSV path.")
    frame = pd.read_csv(source, low_memory=False)
    # CICIDS2017 CSVs contain leading/trailing whitespace in several headers,
    # including the label header (" Label"). Normalize headers at ingestion so
    # configuration can consistently refer to semantic names such as "Label".
    frame.columns = [str(column).strip() for column in frame.columns]
    if label_column not in frame.columns:
        raise ValueError(f"Label column {label_column!r} not found. Available columns: {list(frame.columns)}")
    if frame.empty:
        raise ValueError("Dataset is empty")
    frame = frame.dropna(axis=0, how="all").dropna(axis=1, how="all")
    frame[label_column] = frame[label_column].map(normalize_label)
    frame = frame.drop_duplicates().reset_index(drop=True)
    return DatasetBundle(frame=frame, label_column=label_column, source_path=str(source.resolve()), source_sha256=sha256_file(source), rows=len(frame), columns=list(frame.columns))


def write_manifest(bundle: DatasetBundle, output: Path, extra: dict[str, object] | None = None) -> None:
    manifest = {"source_path": bundle.source_path, "source_sha256": bundle.source_sha256, "rows_after_cleaning": bundle.rows, "columns": bundle.columns, "label_column": bundle.label_column, **(extra or {})}
    output.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

