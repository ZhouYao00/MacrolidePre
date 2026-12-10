from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Dict

import pandas as pd

from pipeline_common import ensure_scage_on_path, sha256_file, write_json_atomic


def write_split_atomic(path: Path, split: Dict[str, list[int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        pickle.dump(split, handle)
    temporary.replace(path)


def audit_split(
    split: Dict[str, list[int]],
    frame: pd.DataFrame,
    config: Dict[str, Any],
    train_csv: Path,
    method: str,
    audit_path: Path,
    optimization: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    expected_keys = {"train_idx", "valid_idx", "test_idx"}
    if set(split) != expected_keys:
        raise ValueError(f"Unexpected split keys: {sorted(split)}")
    all_indices = [int(index) for key in expected_keys for index in split[key]]
    if sorted(all_indices) != list(range(len(frame))):
        raise ValueError("Split does not cover each training row exactly once.")

    ensure_scage_on_path(config)
    from prepare_data import generate_scaffold

    split_config = config["split"]
    include_chirality = bool(split_config["include_chirality"])
    smiles_column = config["data"]["smiles_column"]
    label_column = config["data"]["label_column"]
    smiles = frame[smiles_column].astype(str).tolist()
    scaffold_values = [generate_scaffold(item, include_chirality=include_chirality) for item in smiles]
    global_rate = float(frame[label_column].mean())
    rate_delta_limit = float(split_config["severe_positive_rate_delta"])
    audit_splits: Dict[str, Any] = {}
    scaffold_sets: Dict[str, set[str]] = {}
    warnings = []
    for public_name, split_key in (("train", "train_idx"), ("valid", "valid_idx"), ("test", "test_idx")):
        indices = [int(index) for index in split[split_key]]
        subset = frame.iloc[indices]
        counts = subset[label_column].value_counts().to_dict()
        positive_rate = float(subset[label_column].mean()) if len(subset) else None
        has_both = set(counts) == {0, 1}
        scaffold_sets[public_name] = {scaffold_values[index] for index in indices}
        severe_delta = positive_rate is not None and abs(positive_rate - global_rate) > rate_delta_limit
        if not has_both:
            warnings.append(f"{public_name} split does not contain both classes")
        if severe_delta:
            warnings.append(
                f"{public_name} positive-rate delta is {abs(positive_rate - global_rate):.4f}, "
                f"above {rate_delta_limit:.4f}"
            )
        audit_splits[public_name] = {
            "size": len(indices),
            "fraction": len(indices) / len(frame),
            "negative_count": int(counts.get(0, 0)),
            "positive_count": int(counts.get(1, 0)),
            "positive_rate": positive_rate,
            "positive_rate_delta_from_global": abs(positive_rate - global_rate) if positive_rate is not None else None,
            "has_both_classes": has_both,
            "scaffold_count": len(scaffold_sets[public_name]),
            "severe_positive_rate_delta": severe_delta,
        }

    overlaps = {
        "train_valid": len(scaffold_sets["train"] & scaffold_sets["valid"]),
        "train_test": len(scaffold_sets["train"] & scaffold_sets["test"]),
        "valid_test": len(scaffold_sets["valid"] & scaffold_sets["test"]),
    }
    if any(overlaps.values()):
        raise ValueError(f"Scaffold leakage detected: {overlaps}")

    audit = {
        "method": method,
        "include_chirality": include_chirality,
        "requested_fractions": {
            "train": float(split_config["train_fraction"]),
            "valid": float(split_config["valid_fraction"]),
            "test": float(split_config["test_fraction"]),
        },
        "train_csv": str(train_csv),
        "train_csv_sha256": sha256_file(train_csv),
        "num_rows": len(frame),
        "global_positive_rate": global_rate,
        "splits": audit_splits,
        "scaffold_overlap_counts": overlaps,
        "warnings": warnings,
        "random_fallback_used": False,
    }
    if optimization is not None:
        audit["optimization"] = optimization
    write_json_atomic(audit_path, audit)

    if split_config.get("require_both_classes_in_valid_test", True):
        missing = [name for name in ("valid", "test") if not audit_splits[name]["has_both_classes"]]
        if missing:
            raise ValueError(
                f"Split was retained, but {missing} lacks one class. "
                f"See audit: {audit_path}. No random fallback was used."
            )
    return audit


def write_comparison_if_available(split_root: Path) -> Path | None:
    import json

    paths = {
        "scaffold": split_root / "scaffold_audit.json",
        "balanced_scaffold": split_root / "balanced_scaffold_audit.json",
        "difficulty_balanced_scaffold": split_root / "difficulty_balanced_scaffold_audit.json",
    }
    available = {name: path for name, path in paths.items() if path.exists()}
    if len(available) < 2:
        return None
    audits = {name: json.loads(path.read_text(encoding="utf-8")) for name, path in available.items()}
    comparison: Dict[str, Any] = {
        "methods": {},
        "default_method": "difficulty_balanced_scaffold",
        "selection_rule": "The configured split type selects one explicit split pickle; no fallback is used.",
    }
    for method, audit in audits.items():
        split_summaries = {}
        for name, values in audit["splits"].items():
            rate_delta = values.get("positive_rate_delta_from_global")
            if rate_delta is None and values.get("positive_rate") is not None:
                rate_delta = abs(float(values["positive_rate"]) - float(audit["global_positive_rate"]))
            split_summaries[name] = {
                "size": values["size"],
                "positive_count": values["positive_count"],
                "negative_count": values["negative_count"],
                "positive_rate": values["positive_rate"],
                "positive_rate_delta_from_global": rate_delta,
                "scaffold_count": values["scaffold_count"],
            }
        comparison["methods"][method] = {
            "warnings": audit["warnings"],
            "scaffold_overlap_counts": audit["scaffold_overlap_counts"],
            "splits": split_summaries,
        }
    output = split_root / "split_comparison.json"
    write_json_atomic(output, comparison)
    return output
