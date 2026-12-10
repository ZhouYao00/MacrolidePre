from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import pandas as pd

from pipeline_common import ensure_scage_on_path
from macrolidepre.split_audit import audit_split, write_comparison_if_available, write_split_atomic


def create_and_audit_scaffold_split(
    frame: pd.DataFrame,
    config: Dict[str, Any],
    split_root: Path,
    train_csv: Path,
) -> tuple[Path, Path, Dict[str, Any]]:
    """Reproduce the deterministic allocation in SCAGE prepare_data.ScaffoldSplitter."""
    split_config = config["split"]
    train_fraction = float(split_config["train_fraction"])
    valid_fraction = float(split_config["valid_fraction"])
    test_fraction = float(split_config["test_fraction"])
    include_chirality = bool(split_config["include_chirality"])
    if abs(train_fraction + valid_fraction + test_fraction - 1.0) > 1e-8:
        raise ValueError("Scaffold split fractions must sum to 1.")

    ensure_scage_on_path(config)
    from prepare_data import generate_scaffold

    smiles_column = config["data"]["smiles_column"]
    smiles = frame[smiles_column].astype(str).tolist()
    all_scaffolds: Dict[str, list[int]] = {}
    for index, item in enumerate(smiles):
        scaffold = generate_scaffold(item, include_chirality=include_chirality)
        all_scaffolds.setdefault(scaffold, []).append(index)
    all_scaffolds = {key: sorted(value) for key, value in all_scaffolds.items()}
    scaffold_groups = [
        group
        for _, group in sorted(
            all_scaffolds.items(),
            key=lambda entry: (len(entry[1]), entry[1][0]),
            reverse=True,
        )
    ]

    train_cutoff = train_fraction * len(smiles)
    valid_cutoff = (train_fraction + valid_fraction) * len(smiles)
    train_indices: list[int] = []
    valid_indices: list[int] = []
    test_indices: list[int] = []
    for group in scaffold_groups:
        if len(train_indices) + len(group) > train_cutoff:
            if len(train_indices) + len(valid_indices) + len(group) > valid_cutoff:
                test_indices.extend(group)
            else:
                valid_indices.extend(group)
        else:
            train_indices.extend(group)
    split = {
        "train_idx": train_indices,
        "valid_idx": valid_indices,
        "test_idx": test_indices,
    }
    task_name = config["project"]["task_name"]
    split_path = split_root / "scaffold" / f"{task_name}.pkl"
    audit_path = split_root / "scaffold_audit.json"
    write_split_atomic(split_path, split)
    audit = audit_split(
        split,
        frame,
        config,
        train_csv,
        method="SCAGE prepare_data.ScaffoldSplitter (path-adapted, allocation-equivalent)",
        audit_path=audit_path,
    )
    write_comparison_if_available(split_root)
    return split_path, audit_path, audit

