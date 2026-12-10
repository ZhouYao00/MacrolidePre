from __future__ import annotations

import os
import pickle
import re
import shutil
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterable, List

import yaml

from pipeline_common import ROOT_DIR, ensure_scage_on_path, sha256_file, update_run_manifest, write_json_atomic


@contextmanager
def _working_directory(path: Path):
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def _parse_record(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    text = path.read_text(encoding="utf-8", errors="replace")
    pattern = re.compile(
        r"best_epoch:(\d+)\s+best_val_metric:([^\s]+)\s+"
        r"final_test_metric:([^\s]+)\s+test_classification_loss:([^\s]+)"
    )
    matches = pattern.findall(text)
    if not matches:
        return {}
    best_epoch, best_valid, selected_test, test_loss = matches[-1]
    return {
        "best_epoch": int(best_epoch),
        "best_valid_auc": float(best_valid),
        "test_auc": float(selected_test),
        "test_classification_loss": float(test_loss),
    }


def _dropout_audit(model: Any) -> Dict[str, Any]:
    import torch

    encoder = []
    heads = []
    other = []
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Dropout):
            record = {"name": name, "p": float(module.p)}
            if name.startswith("EncoderAtomList"):
                encoder.append(record)
            elif name.startswith("head_"):
                heads.append(record)
            else:
                other.append(record)
    return {
        "encoder_values": sorted({record["p"] for record in encoder}),
        "head_values": sorted({record["p"] for record in heads}),
        "encoder_module_count": len(encoder),
        "head_module_count": len(heads),
        "other_modules": other,
    }


def _pretrain_checkpoint_audit(model: Any, checkpoint_path: Path) -> Dict[str, Any]:
    import torch
    from macrolidepre.model_runtime import extract_state_dict, normalize_state_dict

    state = normalize_state_dict(extract_state_dict(torch.load(str(checkpoint_path), map_location="cpu")))
    model_state = model.state_dict()
    same_shape = [
        key for key in state if key in model_state and tuple(state[key].shape) == tuple(model_state[key].shape)
    ]
    backbone = [
        key for key in model_state if key.startswith("atom_feature") or key.startswith("EncoderAtomList")
    ]
    matched_backbone = [key for key in backbone if key in same_shape]
    return {
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "checkpoint_tensor_count": len(state),
        "matched_tensor_count": len(same_shape),
        "backbone_tensor_count": len(backbone),
        "matched_backbone_tensor_count": len(matched_backbone),
        "backbone_coverage": len(matched_backbone) / len(backbone) if backbone else 0.0,
    }


def run_finetuning(
    config: Dict[str, Any],
    paths: Dict[str, Path],
    seeds: Iterable[int] | None = None,
    gpu: str | None = None,
    train_pickle: Path | None = None,
    split_pickle: Path | None = None,
    pretrain_checkpoint: Path | None = None,
) -> Path:
    training = config["training"]
    model_config = config["model"]
    task_name = config["project"]["task_name"]
    seed_values = [int(seed) for seed in (seeds or training["seeds"])]
    if not seed_values:
        raise ValueError("At least one training seed is required.")

    train_pickle = (train_pickle or (paths["features"] / f"{task_name}.pkl")).resolve()
    split_pickle = (
        split_pickle
        or (paths["splits"] / str(config["split"]["type"]) / f"{task_name}.pkl")
    ).resolve()
    pretrain_checkpoint = (pretrain_checkpoint or paths["pretrain_checkpoint"]).resolve()
    for required in (train_pickle, split_pickle, pretrain_checkpoint):
        if not required.exists():
            raise FileNotFoundError(f"Required training input not found: {required}")

    selected_gpu = str(gpu if gpu is not None else training["gpu"])
    os.environ["CUDA_VISIBLE_DEVICES"] = selected_gpu
    ensure_scage_on_path(config)

    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. v03_exact training requires GPU 0 in the scage environment.")

    from utils.global_var_util import DEFAULTS, GlobalVar, RoutineControl, set_dist_bar_two, set_dist_bar_three
    # Bind the encoder default before importing the SCAGE model modules.
    DEFAULTS.DROP_RATE = float(model_config["encoder_dropout"])
    from _config import pdir
    import finetune_mpp as scage_finetune
    from data_process.function_group_constant import nfg
    from utils.public_util import set_seed
    from utils.userconfig_util import config_current_user, config_dataset_form

    class ExactPickleDataset(torch.utils.data.Dataset):
        def __init__(self, root=None, task_name=None):
            with train_pickle.open("rb") as handle:
                self.data = pickle.load(handle)

        def __len__(self):
            return len(self.data)

        def __getitem__(self, index):
            return self.data[index]

    def exact_scaffold_split(dataset, _task_name):
        with split_pickle.open("rb") as handle:
            indices = pickle.load(handle)
        return (
            torch.utils.data.Subset(dataset, indices["train_idx"]),
            torch.utils.data.Subset(dataset, indices["valid_idx"]),
            torch.utils.data.Subset(dataset, indices["test_idx"]),
        )

    class ExactSplitter:
        @staticmethod
        def split(dataset, task_name):
            return exact_scaffold_split(dataset, task_name)

    scage_finetune.FinetuneDataset_pkl = ExactPickleDataset
    scage_finetune.create_splitter = lambda split_type, seed: ExactSplitter()
    original_summary_writer = scage_finetune.SummaryWriter

    def project_summary_writer(log_dir):
        return original_summary_writer(str(paths["logs"] / Path(log_dir).name))

    scage_finetune.SummaryWriter = project_summary_writer

    results: List[Dict[str, Any]] = []
    pretrain_audit = None
    with _working_directory(ROOT_DIR):
        for run_number, seed in enumerate(seed_values, start=1):
            base_path = Path(pdir) / "config" / "config_finetune.yaml"
            runtime_config = yaml.load(base_path.read_text(encoding="utf-8"), Loader=yaml.FullLoader)
            runtime_config["userconfig"]["mpp"]["dataset_dir"] = str(paths["features"])
            runtime_config["userconfig"]["mpp"]["split_dir"] = str(paths["splits"])
            runtime_config = config_current_user("mpp", runtime_config)
            runtime_config = config_dataset_form("pkl", runtime_config)

            runtime_config["task_name"] = task_name
            runtime_config["target"] = [config["data"]["label_column"]]
            runtime_config["task"] = "classification"
            runtime_config["loss_type"] = "bce"
            runtime_config["num_tasks"] = 1
            runtime_config["batch_size"] = int(training["batch_size"])
            runtime_config["epochs"] = int(training["max_epochs"])
            runtime_config["seed"] = seed
            runtime_config["dropout"] = float(model_config["head_dropout"])
            runtime_config["dataloader_num_workers"] = int(training["workers"])
            runtime_config["optim"]["init_lr"] = float(training["learning_rate"])
            runtime_config["optim"]["weight_decay"] = float(training["weight_decay"])
            runtime_config["optim"]["type"] = str(training["optimizer"])
            runtime_config["optim"]["momentum"] = 0
            runtime_config["lr_scheduler"]["type"] = str(training["lr_scheduler"])
            runtime_config["split_type"] = str(config["split"]["type"])
            runtime_config["mode"] = "finetune"
            runtime_config["DP"] = False
            runtime_config["save_model"] = "best_valid"
            runtime_config["save_ckpt"] = 50
            runtime_config["checkpoint"] = str(pretrain_checkpoint)

            # finetune_mpp has already imported encoder defaults at 0.1. Its heads read this at construction.
            DEFAULTS.DROP_RATE = float(model_config["head_dropout"])
            set_seed(seed)
            GlobalVar.use_ckpt = True
            dist_bar = list(model_config["dist_bar"])
            if len(dist_bar) == 2:
                set_dist_bar_two(*dist_bar)
            elif len(dist_bar) == 3:
                set_dist_bar_three(*dist_bar)
            elif len(dist_bar) == 1:
                GlobalVar.dist_bar = dist_bar
            else:
                raise ValueError("model.dist_bar must contain one, two, or three integers.")
            GlobalVar.patience = int(training["patience"])
            GlobalVar.embedding_style = "more"
            GlobalVar.transformer_dim = int(model_config["embed_dim"])
            GlobalVar.ffn_dim = int(model_config["hidden_dim"])
            GlobalVar.num_heads = int(model_config["num_heads"])
            GlobalVar.freeze_layers = 0
            GlobalVar.parallel_train = False
            RoutineControl.save_best_ckpt = True

            runtime_config["patience"] = GlobalVar.patience
            runtime_config["model"]["atom_embed_dim"] = GlobalVar.transformer_dim
            runtime_config["model"]["bond_embed_dim"] = GlobalVar.transformer_dim
            runtime_config["model"]["hidden_size"] = GlobalVar.ffn_dim
            runtime_config["model"]["num_heads"] = GlobalVar.num_heads
            runtime_config["model"]["layer_num"] = int(model_config["layer_num"])
            runtime_config["fg_num_"] = nfg() + 1
            runtime_config["freeze_layers"] = 0

            print(f"[Run {run_number}/{len(seed_values)}] seed={seed}, GPU={selected_gpu}")
            scage_finetune.config = runtime_config
            trainer = scage_finetune.Trainer(runtime_config, str(ROOT_DIR / "finetune.py"))
            dropout = _dropout_audit(trainer.net)
            expected_encoder = float(model_config["encoder_dropout"])
            expected_head = float(model_config["head_dropout"])
            if dropout["encoder_values"] != [expected_encoder] or dropout["head_values"] != [expected_head]:
                raise RuntimeError(f"v0.3 dropout compatibility check failed: {dropout}")
            if pretrain_audit is None:
                pretrain_audit = _pretrain_checkpoint_audit(trainer.net, pretrain_checkpoint)
                if pretrain_audit["backbone_coverage"] != 1.0:
                    raise RuntimeError(f"Pretrain checkpoint does not cover the complete SCAGE backbone: {pretrain_audit}")

            trainer.train()
            source_model = Path(trainer.writer.log_dir) / "model.pth"
            if not source_model.exists():
                raise FileNotFoundError(f"SCAGE training finished without a best model: {source_model}")
            seed_model = paths["models"] / f"best_model_seed{seed}.pth"
            shutil.copy2(source_model, seed_model)
            if run_number == 1:
                shutil.copy2(seed_model, paths["models"] / "best_model.pth")
            result = {
                "seed": seed,
                "model_path": str(seed_model.resolve()),
                "model_sha256": sha256_file(seed_model),
                "log_dir": str(Path(trainer.writer.log_dir).resolve()),
                "dropout_audit": dropout,
            }
            final_metrics = _parse_record(Path(trainer.txtfile))
            if not final_metrics:
                raise RuntimeError(f"Final test summary missing from {trainer.txtfile}")
            result.update(final_metrics)
            results.append(result)
            trainer.writer.close()

    meta = {
        "method_profile": config["project"]["method_profile"],
        "task_name": task_name,
        "training": training,
        "model": model_config,
        "effective_behavior": {
            "encoder_dropout": float(model_config["encoder_dropout"]),
            "head_dropout": float(model_config["head_dropout"]),
            "validation_updates_dynamic_multitask_loss_state": True,
            "test_updates_dynamic_multitask_loss_state": False,
            "epoch_order": ["train", "valid"],
            "test_schedule": "once_after_restoring_best_validation_model",
            "test_loss": "classification_only",
        },
        "train_pickle": str(train_pickle.resolve()),
        "train_pickle_sha256": sha256_file(train_pickle),
        "split_pickle": str(split_pickle.resolve()),
        "split_pickle_sha256": sha256_file(split_pickle),
        "split_method": config["split"]["type"],
        "pretrain_checkpoint_audit": pretrain_audit,
        "runs": results,
    }
    meta_path = paths["models"] / "finetune_meta.json"
    write_json_atomic(meta_path, meta)
    update_run_manifest(f"finetuning_{config['split']['type']}", meta, config=config)
    return meta_path
