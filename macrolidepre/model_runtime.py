from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import torch
from torch.utils.data import DataLoader, Dataset

from pipeline_common import ensure_scage_on_path


class DictListDataset(Dataset):
    def __init__(self, items: List[Dict[str, Any]]):
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        return self.items[index]


def build_inference_loader(
    items: List[Dict[str, Any]],
    batch_size: int,
    workers: int,
    config: Dict[str, Any] | None = None,
) -> DataLoader:
    ensure_scage_on_path(config)
    from data_process.data_collator import collator_finetune_pkl

    return DataLoader(
        DictListDataset(items),
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=int(workers),
        collate_fn=collator_finetune_pkl,
        pin_memory=True,
        drop_last=False,
    )


def extract_state_dict(checkpoint: Any) -> Dict[str, torch.Tensor]:
    if isinstance(checkpoint, dict):
        for key in ("model", "model_state_dict", "net"):
            candidate = checkpoint.get(key)
            if isinstance(candidate, dict):
                return candidate
        if checkpoint and all(isinstance(value, torch.Tensor) for value in checkpoint.values()):
            return checkpoint
    raise ValueError("Unsupported checkpoint format.")


def normalize_state_dict(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {
        key[7:] if key.startswith("module.") else key: value
        for key, value in state_dict.items()
    }


def load_binary_scage_model(
    checkpoint_path: Path,
    model_config: Dict[str, Any],
    device: torch.device,
    config: Dict[str, Any] | None = None,
) -> tuple[torch.nn.Module, Dict[str, Any]]:
    ensure_scage_on_path(config)
    # Importing Scage first binds v0.3 encoder default dropout at 0.1.
    from models.scage import Scage
    from data_process.compound_tools import CompoundKit
    from data_process.function_group_constant import nfg
    from utils.global_var_util import DEFAULTS, GlobalVar

    GlobalVar.dist_bar = list(model_config["dist_bar"])
    DEFAULTS.DROP_RATE = float(model_config["head_dropout"])
    model = Scage(
        mode="finetune",
        atom_names=CompoundKit.atom_vocab_dict.keys(),
        atom_embed_dim=int(model_config["embed_dim"]),
        num_kernel=128,
        layer_num=int(model_config["layer_num"]),
        num_heads=int(model_config["num_heads"]),
        atom_FG_class=nfg() + 1,
        hidden_size=int(model_config["hidden_dim"]),
        num_tasks=1,
    ).to(device)

    checkpoint = torch.load(str(checkpoint_path), map_location=device)
    state_dict = normalize_state_dict(extract_state_dict(checkpoint))
    model_keys = set(model.state_dict())
    checkpoint_keys = set(state_dict)
    missing = sorted(model_keys - checkpoint_keys)
    unexpected = sorted(checkpoint_keys - model_keys)
    shape_mismatch = sorted(
        key
        for key in model_keys & checkpoint_keys
        if tuple(model.state_dict()[key].shape) != tuple(state_dict[key].shape)
    )
    if missing or unexpected or shape_mismatch:
        raise ValueError(
            f"Seed checkpoint is incompatible with the v0.3 model. "
            f"missing={missing[:10]}, unexpected={unexpected[:10]}, shape_mismatch={shape_mismatch[:10]}"
        )
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    audit = {
        "checkpoint": str(checkpoint_path.resolve()),
        "parameter_tensor_count": len(model_keys),
        "strict_load": True,
    }
    return model, audit


def move_batch_to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    return {
        key: value.to(device)
        for key, value in batch.items()
        if value is not None and not isinstance(value, list)
    }
