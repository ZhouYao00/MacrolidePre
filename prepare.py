from __future__ import annotations

import argparse
from typing import Any, Dict

from pipeline_common import load_config, project_paths, update_run_manifest
from macrolidepre.data_io import load_design_frame, load_train_frame
from macrolidepre.feature_runtime import featurize_design, featurize_train
from macrolidepre.balanced_scaffold_split import create_and_audit_balanced_scaffold_split
from macrolidepre.difficulty_balanced_scaffold_split import (
    create_and_audit_difficulty_balanced_scaffold_split,
)
from macrolidepre.scaffold_split import create_and_audit_scaffold_split
from macrolidepre.split_methods import SPLIT_TYPES


def _parse_bool(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"true", "1", "yes", "y"}:
        return True
    if normalized in {"false", "0", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError("Expected true or false.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare v0.3-compatible SCAGE features and scaffold split.")
    parser.add_argument("--stage", choices=("train", "split", "design", "all"), default="all")
    parser.add_argument("--task-name", default=None)
    parser.add_argument("--train-csv", default=None)
    parser.add_argument("--design-csv", default=None)
    parser.add_argument("--smiles-column", default=None)
    parser.add_argument("--label-column", default=None)
    parser.add_argument("--name-column", default=None)
    parser.add_argument("--scage-dir", default=None)
    parser.add_argument("--features-dir", default=None)
    parser.add_argument("--splits-dir", default=None)
    parser.add_argument("--split-type", choices=SPLIT_TYPES, default=None)
    parser.add_argument("--train-fraction", type=float, default=None)
    parser.add_argument("--valid-fraction", type=float, default=None)
    parser.add_argument("--test-fraction", type=float, default=None)
    parser.add_argument("--include-chirality", type=_parse_bool, default=None)
    parser.add_argument("--size-weight", type=float, default=None)
    parser.add_argument("--class-weight", type=float, default=None)
    parser.add_argument("--max-search-steps", type=int, default=None)
    parser.add_argument("--split-seed", type=int, default=None)
    parser.add_argument("--split-candidates", type=int, default=None)
    parser.add_argument("--train-workers", type=int, default=None)
    parser.add_argument("--design-workers", type=int, default=None)
    parser.add_argument("--shard-size", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None, help="Debug-only row limit.")
    parser.add_argument("--force", action="store_true", help="Regenerate matching feature caches.")
    return parser.parse_args()


def _set_if_not_none(mapping: Dict[str, Any], key: str, value: Any) -> None:
    if value is not None:
        mapping[key] = value


def apply_overrides(config: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    _set_if_not_none(config["project"], "task_name", args.task_name)
    _set_if_not_none(config["data"], "train_csv", args.train_csv)
    _set_if_not_none(config["data"], "design_csv", args.design_csv)
    _set_if_not_none(config["data"], "smiles_column", args.smiles_column)
    _set_if_not_none(config["data"], "label_column", args.label_column)
    _set_if_not_none(config["data"], "name_column", args.name_column)
    _set_if_not_none(config["paths"], "scage_dir", args.scage_dir)
    _set_if_not_none(config["paths"], "features_dir", args.features_dir)
    _set_if_not_none(config["paths"], "splits_dir", args.splits_dir)
    _set_if_not_none(config["split"], "type", args.split_type)
    _set_if_not_none(config["split"], "train_fraction", args.train_fraction)
    _set_if_not_none(config["split"], "valid_fraction", args.valid_fraction)
    _set_if_not_none(config["split"], "test_fraction", args.test_fraction)
    _set_if_not_none(config["split"], "include_chirality", args.include_chirality)
    _set_if_not_none(config["split"], "size_weight", args.size_weight)
    _set_if_not_none(config["split"], "class_weight", args.class_weight)
    _set_if_not_none(config["split"], "max_search_steps", args.max_search_steps)
    _set_if_not_none(config["split"], "split_seed", args.split_seed)
    _set_if_not_none(config["split"], "split_candidates", args.split_candidates)
    _set_if_not_none(config["features"], "train_workers", args.train_workers)
    _set_if_not_none(config["features"], "design_workers", args.design_workers)
    _set_if_not_none(config["features"], "design_shard_size", args.shard_size)
    fractions = [
        float(config["split"]["train_fraction"]),
        float(config["split"]["valid_fraction"]),
        float(config["split"]["test_fraction"]),
    ]
    if any(value < 0 or value > 1 for value in fractions) or abs(sum(fractions) - 1.0) > 1e-8:
        raise ValueError(f"Split fractions must be in [0, 1] and sum to 1; got {fractions}")
    for key in ("train_workers", "design_workers", "design_shard_size"):
        if int(config["features"][key]) < 1:
            raise ValueError(f"features.{key} must be at least 1; got {config['features'][key]}")
    if float(config["split"]["size_weight"]) < 0 or float(config["split"]["class_weight"]) < 0:
        raise ValueError("Split objective weights cannot be negative.")
    if float(config["split"]["size_weight"]) + float(config["split"]["class_weight"]) <= 0:
        raise ValueError("At least one split objective weight must be positive.")
    if int(config["split"]["max_search_steps"]) < 1:
        raise ValueError("split.max_search_steps must be positive.")
    if int(config["split"]["split_candidates"]) < 1:
        raise ValueError("split.split_candidates must be positive.")
    return config


def main() -> None:
    args = parse_args()
    config = apply_overrides(load_config(), args)
    paths = project_paths(config, create=True)
    preparation = {}

    if args.stage in ("train", "split", "all"):
        train_csv, train_frame = load_train_frame(config, limit=args.limit)
        if args.stage in ("train", "all"):
            train_pickle, train_meta = featurize_train(
                train_frame, config, train_csv, paths["features"], force=args.force
            )
            preparation["train_features"] = train_meta
            print(f"Training features: {train_pickle}")
        if args.stage in ("split", "all"):
            if config["split"]["type"] == "scaffold":
                split_path, audit_path, audit = create_and_audit_scaffold_split(
                    train_frame, config, paths["splits"], train_csv
                )
            elif config["split"]["type"] == "balanced_scaffold":
                split_path, audit_path, audit = create_and_audit_balanced_scaffold_split(
                    train_frame, config, paths["splits"], train_csv
                )
            else:
                split_path, audit_path, audit = create_and_audit_difficulty_balanced_scaffold_split(
                    train_frame, config, paths["splits"], train_csv
                )
            preparation[f"{config['split']['type']}_split"] = audit
            print(f"Scaffold split: {split_path}")
            print(f"Scaffold audit: {audit_path}")

    if args.stage in ("design", "all"):
        design_csv, design_frame = load_design_frame(config, args.design_csv, limit=args.limit)
        source, meta_path, design_meta = featurize_design(
            design_frame,
            config,
            design_csv,
            paths["features"],
            workers=args.design_workers,
            shard_size=args.shard_size,
            force=args.force,
        )
        preparation["design_features"] = design_meta
        print(f"Design source '{source}': {meta_path}")

    manifest = update_run_manifest("preparation", preparation, config=config)
    print(f"Run manifest: {manifest}")


if __name__ == "__main__":
    main()
