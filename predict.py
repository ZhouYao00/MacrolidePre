from __future__ import annotations

import argparse

from pipeline_common import load_config, project_paths, resolve_path, validate_model_config
from macrolidepre.data_io import load_design_frame
from macrolidepre.feature_runtime import featurize_design
from macrolidepre.prediction_runtime import run_prediction
from macrolidepre.split_methods import SPLIT_TYPES


def _parse_seeds(raw: str | None):
    if raw is None:
        return None
    values = [int(value.strip()) for value in raw.split(",") if value.strip()]
    if not values:
        raise ValueError("--seeds must contain at least one integer.")
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict designed molecules with the ten-seed SCAGE ensemble.")
    parser.add_argument("--input", default=None, help="Input CSV; defaults to designed.csv from config.yaml.")
    parser.add_argument("--smiles-column", default=None)
    parser.add_argument("--name-column", default=None)
    parser.add_argument("--scage-dir", default=None)
    parser.add_argument("--features-dir", default=None)
    parser.add_argument("--models-dir", default=None)
    parser.add_argument("--split-type", choices=SPLIT_TYPES, default=None)
    parser.add_argument("--model-pattern", default="best_model_seed{seed}.pth")
    parser.add_argument("--output", default=None)
    parser.add_argument("--summary-output", default=None)
    parser.add_argument("--seeds", default=None, help="Comma-separated seed ids.")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--feature-workers", type=int, default=None)
    parser.add_argument("--embed-dim", type=int, default=None)
    parser.add_argument("--hidden-dim", type=int, default=None)
    parser.add_argument("--layer-num", type=int, default=None)
    parser.add_argument("--num-heads", type=int, default=None)
    parser.add_argument("--dist-bar", nargs="+", type=int, default=None)
    parser.add_argument("--force-features", action="store_true")
    args = parser.parse_args()

    config = load_config()
    overrides = {
        "data": {
            "design_csv": args.input,
            "smiles_column": args.smiles_column,
            "name_column": args.name_column,
        },
        "paths": {
            "scage_dir": args.scage_dir,
            "features_dir": args.features_dir,
            "models_dir": args.models_dir,
        },
        "prediction": {
            "batch_size": args.batch_size,
            "workers": args.workers,
            "threshold": args.threshold,
        },
        "features": {"design_workers": args.feature_workers},
        "split": {"type": args.split_type},
        "model": {
            "embed_dim": args.embed_dim,
            "hidden_dim": args.hidden_dim,
            "layer_num": args.layer_num,
            "num_heads": args.num_heads,
            "dist_bar": args.dist_bar,
        },
    }
    for section, values in overrides.items():
        for key, value in values.items():
            if value is not None:
                config[section][key] = value
    validate_model_config(config["model"])
    if int(config["prediction"]["batch_size"]) <= 0:
        raise ValueError("prediction.batch_size must be positive.")
    if int(config["prediction"]["workers"]) < 1:
        raise ValueError("prediction.workers must be at least 1 for multi-model SCAGE inference.")
    if int(config["features"]["design_workers"]) < 1:
        raise ValueError("features.design_workers must be at least 1.")
    if not 0 <= float(config["prediction"]["threshold"]) <= 1:
        raise ValueError("prediction.threshold must be in [0, 1].")
    paths = project_paths(config, create=True)
    source_csv, frame = load_design_frame(config, args.input)
    source, _, feature_meta = featurize_design(
        frame,
        config,
        source_csv,
        paths["features"],
        workers=args.feature_workers,
        force=args.force_features,
    )
    output_path, summary_path = run_prediction(
        frame,
        source_csv,
        source,
        feature_meta,
        config,
        paths,
        seeds=_parse_seeds(args.seeds),
        device_name=args.device,
        model_pattern=args.model_pattern,
        output_path=resolve_path(args.output) if args.output else None,
        summary_path=resolve_path(args.summary_output) if args.summary_output else None,
    )
    print(f"Prediction table: {output_path}")
    print(f"Prediction summary: {summary_path}")


if __name__ == "__main__":
    main()
