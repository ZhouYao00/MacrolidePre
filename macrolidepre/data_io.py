from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import pandas as pd

from pipeline_common import resolve_path


def _drop_empty_unnamed_columns(frame: pd.DataFrame) -> pd.DataFrame:
    removable = [
        column
        for column in frame.columns
        if str(column).startswith("Unnamed:")
        and (frame[column].isna() | (frame[column].fillna("").astype(str).str.strip() == "")).all()
    ]
    return frame.drop(columns=removable) if removable else frame


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")
    frame = pd.read_csv(path, encoding="utf-8-sig")
    frame = _drop_empty_unnamed_columns(frame)
    frame.insert(0, "input_index", range(1, len(frame) + 1))
    return frame


def load_train_frame(config: Dict[str, Any], limit: int | None = None) -> tuple[Path, pd.DataFrame]:
    path = resolve_path(config["data"]["train_csv"])
    frame = _read_csv(path)
    smiles_column = config["data"]["smiles_column"]
    label_column = config["data"]["label_column"]
    missing = [column for column in (smiles_column, label_column) if column not in frame.columns]
    if missing:
        raise ValueError(f"Training CSV is missing columns {missing}; current columns: {list(frame.columns)}")
    if limit is not None:
        frame = frame.iloc[:limit].copy()
    if frame.empty:
        raise ValueError("Training CSV is empty.")
    if frame[smiles_column].isna().any() or (frame[smiles_column].astype(str).str.strip() == "").any():
        bad = frame.loc[
            frame[smiles_column].isna() | (frame[smiles_column].astype(str).str.strip() == ""),
            "input_index",
        ].tolist()
        raise ValueError(f"Training CSV contains empty SMILES at input rows: {bad[:20]}")
    numeric = pd.to_numeric(frame[label_column], errors="coerce")
    if numeric.isna().any():
        bad = frame.loc[numeric.isna(), "input_index"].tolist()
        raise ValueError(f"Training labels are not numeric at input rows: {bad[:20]}")
    invalid_labels = ~numeric.isin([0, 1])
    if invalid_labels.any():
        bad = frame.loc[invalid_labels, "input_index"].tolist()
        raise ValueError(f"Binary labels must be 0 or 1; invalid input rows: {bad[:20]}")
    frame[label_column] = numeric.astype(int)
    return path, frame


def load_design_frame(
    config: Dict[str, Any],
    input_path: str | Path | None = None,
    limit: int | None = None,
) -> tuple[Path, pd.DataFrame]:
    path = resolve_path(input_path or config["data"]["design_csv"])
    frame = _read_csv(path)
    smiles_column = config["data"]["smiles_column"]
    name_column = config["data"]["name_column"]
    if smiles_column not in frame.columns:
        raise ValueError(f"Design CSV needs '{smiles_column}'; current columns: {list(frame.columns)}")
    if name_column not in frame.columns:
        frame[name_column] = [f"mol_{index}" for index in frame["input_index"]]
    else:
        empty_name = frame[name_column].isna() | (frame[name_column].astype(str).str.strip() == "")
        frame.loc[empty_name, name_column] = [
            f"mol_{index}" for index in frame.loc[empty_name, "input_index"]
        ]
    if limit is not None:
        frame = frame.iloc[:limit].copy()
    if frame.empty:
        raise ValueError("Design CSV is empty.")
    return path, frame


def safe_source_name(path: Path) -> str:
    value = "".join(character if character.isalnum() or character in "-_" else "_" for character in path.stem)
    return value.strip("_") or "designed"
