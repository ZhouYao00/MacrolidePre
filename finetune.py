from __future__ import annotations

import argparse

from pipeline_common import (
    load_config,
    project_paths,
    resolve_path,
    validate_model_config,
    validate_training_config,
)
from macrolidepre.training_runtime import run_finetuning
from macrolidepre.split_methods import SPLIT_TYPES


def _parse_seeds(raw: str | None):
    if raw is None:
        return None
    seeds = [int(value.strip()) for value in raw.split(",") if value.strip()]
    if not seeds:
        raise ValueError("--seeds must contain at least one integer.")
    return seeds


def main() -> None:
    parser = argparse.ArgumentParser(description="Finetune SCAGE using the MacrolidePre v0.3 method.")
    parser.add_argument("--task-name", default=None)
    parser.add_argument("--scage-dir", default=None)
    parser.add_argument("--train-pkl", default=None)
    parser.add_argument("--split-pkl", default=None)
    parser.add_argument("--split-type", choices=SPLIT_TYPES, default=None)
    parser.add_argument("--pretrain-ckpt", default=None)
    parser.add_argument("--models-dir", default=None)
    parser.add_argument("--logs-dir", default=None)
    parser.add_argument("--optimizer", choices=("adam", "rms", "sgd"), default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--encoder-dropout", type=float, default=None)
    parser.add_argument("--head-dropout", type=float, default=None)
    parser.add_argument("--scheduler", choices=("None", "linear", "square", "cos"), default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--seeds", default=None, help="Comma-separated random seeds.")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--gpu", default=None)
    parser.add_argument("--embed-dim", type=int, default=None)
    parser.add_argument("--hidden-dim", type=int, default=None)
    parser.add_argument("--layer-num", type=int, default=None)
    parser.add_argument("--num-heads", type=int, default=None)
    parser.add_argument("--dist-bar", nargs="+", type=int, default=None)
    args = parser.parse_args()
    config = load_config()
    direct = {
        "project": {"task_name": args.task_name},
        "paths": {
            "scage_dir": args.scage_dir,
            "pretrain_checkpoint": args.pretrain_ckpt,
            "models_dir": args.models_dir,
            "logs_dir": args.logs_dir,
        },
        "training": {
            "optimizer": args.optimizer,
            "learning_rate": args.lr,
            "weight_decay": args.weight_decay,
            "batch_size": args.batch_size,
            "lr_scheduler": args.scheduler,
            "max_epochs": args.epochs,
            "patience": args.patience,
            "workers": args.workers,
            "gpu": args.gpu,
        },
        "model": {
            "encoder_dropout": args.encoder_dropout,
            "head_dropout": args.head_dropout,
            "embed_dim": args.embed_dim,
            "hidden_dim": args.hidden_dim,
            "layer_num": args.layer_num,
            "num_heads": args.num_heads,
            "dist_bar": args.dist_bar,
        },
        "split": {"type": args.split_type},
    }
    for section, values in direct.items():
        for key, value in values.items():
            if value is not None:
                config[section][key] = value
    if args.seeds is not None:
        config["training"]["seeds"] = _parse_seeds(args.seeds)
    validate_model_config(config["model"])
    validate_training_config(config["training"])
    paths = project_paths(config, create=True)
    meta_path = run_finetuning(
        config,
        paths,
        seeds=config["training"]["seeds"],
        gpu=config["training"]["gpu"],
        train_pickle=resolve_path(args.train_pkl) if args.train_pkl else None,
        split_pickle=resolve_path(args.split_pkl) if args.split_pkl else None,
        pretrain_checkpoint=resolve_path(args.pretrain_ckpt) if args.pretrain_ckpt else None,
    )
    print(f"Finetuning complete: {meta_path}")


if __name__ == "__main__":
    main()
