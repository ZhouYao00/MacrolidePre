from __future__ import annotations

import json
from pathlib import Path
from statistics import median, pstdev
from typing import Any, Dict, Iterable, List

import pandas as pd

from pipeline_common import sha256_file, update_run_manifest, write_json_atomic
from macrolidepre.feature_runtime import load_design_shards


def prediction_sort_key(row: Dict[str, Any]) -> tuple[bool, int, float, int]:
    mean_probability = row.get("mean_probability")
    return (
        row.get("prediction_status") != "ok",
        -int(row.get("n_models_gt_0.5", 0)),
        -(float(mean_probability) if mean_probability is not None else -1.0),
        int(row["input_index"]),
    )


def run_prediction(
    frame: pd.DataFrame,
    source_csv: Path,
    source: str,
    feature_meta: Dict[str, Any],
    config: Dict[str, Any],
    paths: Dict[str, Path],
    seeds: Iterable[int] | None = None,
    device_name: str = "cuda",
    model_pattern: str = "best_model_seed{seed}.pth",
    output_path: Path | None = None,
    summary_path: Path | None = None,
) -> tuple[Path, Path]:
    selected_seeds = [int(seed) for seed in (seeds or config["training"]["seeds"])]
    import torch
    from macrolidepre.model_runtime import build_inference_loader, load_binary_scage_model, move_batch_to_device

    finetune_meta_path = paths["models"] / "finetune_meta.json"
    if not finetune_meta_path.exists():
        raise FileNotFoundError(
            f"Model metadata not found: {finetune_meta_path}. "
            "Use the --models-dir produced by the selected split method."
        )
    finetune_meta = json.loads(finetune_meta_path.read_text(encoding="utf-8"))
    trained_split_method = finetune_meta.get("split_method")
    if trained_split_method is None:
        recorded_split = str(finetune_meta.get("split_pickle", "")).replace("\\", "/")
        if "/difficulty_balanced_scaffold/" in recorded_split:
            trained_split_method = "difficulty_balanced_scaffold"
        elif "/balanced_scaffold/" in recorded_split:
            trained_split_method = "balanced_scaffold"
        elif "/scaffold/" in recorded_split:
            trained_split_method = "scaffold"
    requested_split_method = config["split"]["type"]
    if trained_split_method != requested_split_method:
        raise ValueError(
            f"Model/split mismatch: model metadata says {trained_split_method!r}, "
            f"but prediction requested {requested_split_method!r}."
        )

    if device_name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in the current environment.")
    device = torch.device(device_name)
    models = []
    model_audits = []
    for seed in selected_seeds:
        rendered = Path(model_pattern.format(seed=seed))
        checkpoint = rendered.resolve() if rendered.is_absolute() else (paths["models"] / rendered).resolve()
        if not checkpoint.exists():
            raise FileNotFoundError(f"Seed model not found: {checkpoint}")
        model, audit = load_binary_scage_model(checkpoint, config["model"], device, config=config)
        models.append(model)
        audit["seed"] = seed
        audit["checkpoint_sha256"] = sha256_file(checkpoint)
        model_audits.append(audit)

    batch_size = int(config["prediction"]["batch_size"])
    workers = int(config["prediction"]["workers"])
    scores_by_index: Dict[int, List[float]] = {}
    for items in load_design_shards(feature_meta):
        if not items:
            continue
        loader = build_inference_loader(items, batch_size, workers, config=config)
        per_model: List[List[float]] = [[] for _ in models]
        for model_index, model in enumerate(models):
            with torch.no_grad():
                for batch in loader:
                    batch_on_device = move_batch_to_device(batch, device)
                    logits = model(batch_on_device)["graph_feature"].view(-1)
                    per_model[model_index].extend(torch.sigmoid(logits).detach().cpu().tolist())
            if len(per_model[model_index]) != len(items):
                raise RuntimeError(
                    f"Prediction count mismatch for seed {selected_seeds[model_index]}: "
                    f"{len(per_model[model_index])} != {len(items)}"
                )
        for item_index, item in enumerate(items):
            input_index = int(item["input_index"])
            scores_by_index[input_index] = [float(scores[item_index]) for scores in per_model]

    errors_path = Path(feature_meta["errors_csv"])
    error_by_index: Dict[int, str] = {}
    if errors_path.exists() and errors_path.stat().st_size:
        error_frame = pd.read_csv(errors_path, encoding="utf-8-sig")
        error_by_index = {
            int(row["input_index"]): str(row["error_message"])
            for _, row in error_frame.iterrows()
        }

    threshold = float(config["prediction"]["threshold"])
    output_rows: List[Dict[str, Any]] = []
    for _, input_row in frame.iterrows():
        input_index = int(input_row["input_index"])
        row = input_row.to_dict()
        scores = scores_by_index.get(input_index)
        if scores is None:
            row.update(
                {
                    "prediction_status": "failed",
                    "error_message": error_by_index.get(input_index, "feature_or_prediction_missing"),
                }
            )
            for seed in selected_seeds:
                row[f"probability_seed{seed}"] = None
            row.update(
                {
                    "mean_probability": None,
                    "median_probability": None,
                    "std_probability": None,
                    "n_models_gt_0.5": 0,
                    "predicted_label": None,
                }
            )
        else:
            for seed, score in zip(selected_seeds, scores):
                row[f"probability_seed{seed}"] = score
            mean_score = sum(scores) / len(scores)
            row.update(
                {
                    "mean_probability": mean_score,
                    "median_probability": float(median(scores)),
                    "std_probability": float(pstdev(scores)) if len(scores) > 1 else 0.0,
                    "n_models_gt_0.5": int(sum(score > threshold for score in scores)),
                    "predicted_label": int(mean_score > threshold),
                    "prediction_status": "ok",
                    "error_message": "",
                }
            )
        output_rows.append(row)

    output_rows.sort(key=prediction_sort_key)
    rank = 0
    for row in output_rows:
        if row["prediction_status"] == "ok":
            rank += 1
            row["rank"] = rank
        else:
            row["rank"] = None

    output_path = (output_path or (paths["results"] / f"{source}_predictions.csv")).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(output_rows).to_csv(output_path, index=False, encoding="utf-8-sig")
    summary = {
        "method_profile": config["project"]["method_profile"],
        "source_csv": str(source_csv.resolve()),
        "source_csv_sha256": sha256_file(source_csv),
        "prediction_csv": str(output_path.resolve()),
        "num_total": len(output_rows),
        "num_predicted": rank,
        "num_failed": len(output_rows) - rank,
        "ensemble_seeds": selected_seeds,
        "ensemble_size": len(selected_seeds),
        "split_method": requested_split_method,
        "threshold_rule": "> 0.5",
        "num_mean_probability_gt_0.5": sum(
            row["prediction_status"] == "ok" and row["mean_probability"] > threshold
            for row in output_rows
        ),
        "models": model_audits,
    }
    summary_path = (summary_path or (paths["results"] / f"{source}_prediction_summary.json")).resolve()
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(summary_path, summary)
    update_run_manifest(f"prediction_{requested_split_method}", summary, config=config)
    return output_path, summary_path
