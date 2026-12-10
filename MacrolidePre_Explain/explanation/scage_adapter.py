"""Read-only access to existing SCAGE weights/features; never run its Trainer."""
from __future__ import annotations

import copy
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem

from .partition import atom_order_hash, parse_molecule


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def state_hash(model):
    digest = hashlib.sha256()
    for key, value in sorted(model.state_dict().items()):
        digest.update(key.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def load_features(meta_path, input_path, records):
    from macrolidepre.feature_runtime import load_feature_metadata

    meta_path = Path(meta_path)
    meta = load_feature_metadata(meta_path)
    if meta.get("source_sha256") != sha256_file(input_path):
        raise ValueError("Feature source hash differs from input CSV; use its matching feature metadata.")
    if meta.get("format") != "sharded" or not meta.get("shards"):
        raise ValueError("Expected design feature metadata from prepare.py --stage design.")
    selected = {r["input_index"] for r in records if r["status"] == "ok"}
    features, audits = {}, []
    for shard in meta["shards"]:
        path = Path(shard["path"])
        if not path.is_file():
            raise FileNotFoundError(f"Feature shard missing: {path}; metadata paths must be valid in this environment")
        digest = sha256_file(path)
        if digest != shard.get("path_sha256"):
            raise ValueError(f"Feature shard SHA256 mismatch: {path}")
        # These are existing local project pickle caches, not untrusted uploads.
        with path.open("rb") as handle:
            items = pickle.load(handle)
        if len(items) != shard["num_items"]:
            raise ValueError("Feature shard count mismatch")
        for item in items:
            index = int(item["input_index"])
            if index in selected:
                if index in features:
                    raise ValueError(f"Duplicate cached input_index: {index}")
                features[index] = item
        audits.append({"path": str(path.resolve()), "sha256": digest})
    return features, {"metadata": str(meta_path.resolve()), "metadata_sha256": sha256_file(meta_path),
                      "source_sha256": meta["source_sha256"], "shards": audits,
                      "feature_signature": meta.get("feature_signature")}


class ScageAdapter:
    def __init__(self, models_dir, scage_dir, device_name):
        from pipeline_common import load_config, ensure_scage_on_path, validate_model_config

        self.models_dir = Path(models_dir).resolve()
        self.meta_path = self.models_dir / "finetune_meta.json"
        self.meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        self.config = load_config()
        self.config["paths"]["scage_dir"] = str(Path(scage_dir).resolve())
        self.model_config = self.meta["model"]
        validate_model_config(self.model_config)
        ensure_scage_on_path(self.config)
        self.device = torch.device(device_name)
        # Upstream encoder allocates intermediate tensors on 'cuda'. Do not pretend CPU works.
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise ValueError("Current unmodified SCAGE encoder requires a CUDA device.")
        torch.cuda.set_device(self.device)
        self.config["model"] = self.model_config
        self.seed_records = {int(r["seed"]): r for r in self.meta.get("models", [])}
        if not self.seed_records:
            # Current metadata uses per_seed for some exported runs.
            for value in self.meta.values():
                if isinstance(value, list) and value and isinstance(value[0], dict) and "model_sha256" in value[0]:
                    self.seed_records = {int(r["seed"]): r for r in value}
        from utils.global_var_util import GlobalVar
        GlobalVar.dist_bar = list(self.model_config["dist_bar"])

    def checkpoints(self, seeds, pattern):
        records = []
        for seed in seeds:
            path = (self.models_dir / pattern.format(seed=seed)).resolve()
            if not path.is_relative_to(self.models_dir):
                raise ValueError("All seed checkpoints must belong to the selected models directory")
            digest = sha256_file(path)
            recorded = self.seed_records.get(seed)
            if not recorded or digest != recorded.get("model_sha256"):
                raise ValueError(f"Seed {seed} checkpoint does not match finetune_meta.json")
            records.append({"seed": seed, "path": str(path), "sha256": digest})
        return records

    def load_model(self, checkpoint):
        from macrolidepre.model_runtime import load_binary_scage_model
        model, audit = load_binary_scage_model(Path(checkpoint["path"]), self.model_config,
                                               self.device, self.config)
        if not torch.equal(model.dist_bar.cpu(), torch.tensor(self.model_config["dist_bar"])):
            raise ValueError("Checkpoint distance thresholds differ from metadata")
        model.requires_grad_(False)
        return model

    def verify_feature(self, item, record):
        from data_process.compound_tools import CompoundKit

        mol = parse_molecule(record["smiles"])
        if item.get("smiles") != record["smiles"]:
            raise ValueError("Cached SMILES differs from source row; no implicit canonical reindexing allowed")
        if atom_order_hash(mol) != record["partition"]["atom_order_sha256"]:
            raise ValueError("Partition atom order mismatch")
        n = mol.GetNumAtoms()
        expected_edges = {tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))) for b in mol.GetBonds()}
        actual_edges = {tuple(sorted(map(int, pair))) for pair in item["edges"]}
        if expected_edges != actual_edges or len(item["atomic_num"]) != n:
            raise ValueError("Cached graph connectivity/atom count differs from source")
        # Upstream MMFF preparation uses AddHs -> RemoveHs, which changes
        # explicit-valence bookkeeping without reordering the heavy atoms.
        # Its 2D fallback uses the source molecule. Accept exactly either full
        # categorical signature, never mix individual features from variants.
        signatures = [CompoundKit.get_atom_names(Chem.Mol(mol)),
                      CompoundKit.get_atom_names(Chem.RemoveHs(Chem.AddHs(Chem.Mol(mol))))]
        if not any(all(np.array_equal(np.array([a[key] for a in raw]), item[key])
                       for key in CompoundKit.atom_vocab_dict) for raw in signatures):
            raise ValueError("Cached atom-order/features mismatch for source and AddHs/RemoveHs signatures")
        for key in CompoundKit.atom_float_names:
            if np.asarray(item[key]).shape != (n,) or not np.isfinite(item[key]).all():
                raise ValueError(f"Invalid cached feature: {key}")
        dist, pos = np.asarray(item["pair_distances"]), np.asarray(item["atom_pos"])
        if dist.shape != (n, n) or pos.shape != (n, 3) or not np.isfinite(dist).all() or not np.isfinite(pos).all():
            raise ValueError("Invalid cached geometry")
        if not np.allclose(dist, np.linalg.norm(pos[:, None] - pos[None, :], axis=-1), atol=1e-4):
            raise ValueError("Cached coordinates and distances disagree")

    def collate(self, items):
        from data_process.data_collator import collator_finetune_pkl
        from macrolidepre.model_runtime import move_batch_to_device

        # Upstream collator pops keys and adds 1 to atom features in-place.
        # Every call receives a new deep copy, independent of seed and mask batch.
        batch = collator_finetune_pkl([copy.deepcopy(item) for item in items])
        return move_batch_to_device(batch, self.device)

    @staticmethod
    def mask_batch(base, atom_sets):
        batch = {key: value.clone() for key, value in base.items()}
        mask = batch["atom_attention_mask"]
        if mask.ndim != 3 or len(atom_sets) != mask.shape[0]:
            raise ValueError("Expected [batch, query, key] mask and one fragment per item")
        for row, atoms in enumerate(atom_sets):
            if any(a < 0 or a >= int(batch["atom_length"][row]) for a in atoms):
                raise ValueError("Fragment index outside molecule")
            if atoms:
                columns = torch.tensor(atoms, device=mask.device, dtype=torch.long) + 1
                mask[row, :, columns] = 0
        if not (mask[:, :, 0].sum(dim=-1) > 0).all():
            raise ValueError("Graph token must remain readable")
        return batch

    @staticmethod
    def logits(model, batch):
        with torch.inference_mode():
            output = model(batch)["graph_feature"].reshape(-1)
        if not torch.isfinite(output).all():
            raise ValueError("Non-finite model prediction")
        return output

    def predict_fragments(self, model, item, fragments, batch_size):
        baseline_batch = self.collate([item])
        baseline = float(self.logits(model, baseline_batch)[0])
        logits = []
        for start in range(0, len(fragments), batch_size):
            part = fragments[start:start + batch_size]
            # Repetition here has identical molecule size: fixed original distance bars.
            batch = self.collate([item] * len(part))
            masked = self.mask_batch(batch, [f["atom_indices"] for f in part])
            logits.extend(self.logits(model, masked).cpu().tolist())
        return baseline, logits

    def verify_mask(self, model, item, fragment, atol):
        """Test real-model isolation, all attention scales/layers, and batch invariance."""
        before = state_hash(model)
        base = self.collate([item])
        full = self.logits(model, base)
        empty = self.logits(model, self.mask_batch(base, [[]]))
        atoms = fragment["atom_indices"]
        masked = self.mask_batch(base, [atoms])
        for key in base:
            if key != "atom_attention_mask" and not torch.equal(base[key], masked[key]):
                raise AssertionError("Frozen input changed: " + key)
        observed = []
        handles = []

        def hook(module, args, output):
            for attention in output[1]:
                observed.append(float(attention[..., [a + 1 for a in atoms]].abs().max()))

        for layer in model.EncoderAtomList:
            handles.append(layer.transformer.self_attention.register_forward_hook(hook))
        try:
            target = self.logits(model, masked)
        finally:
            for handle in handles:
                handle.remove()
        expected = len(model.EncoderAtomList) * len(self.model_config["dist_bar"])
        if len(observed) != expected or max(observed) > atol:
            raise AssertionError("Not all layers/scales block the selected keys")
        perturbed = {k: v.clone() for k, v in masked.items()}
        perturbed["atomic_num"][:, atoms] = 1  # valid but different categorical feature
        changed = self.logits(model, perturbed)
        repeated = self.collate([item, item])
        doubled = self.logits(model, self.mask_batch(repeated, [atoms, atoms]))
        restored = self.logits(model, base)
        checks = {"empty_mask_delta": float((full - empty).abs().max()),
                  "masked_feature_perturbation_delta": float((target - changed).abs().max()),
                  "batch_size_delta": float((doubled - target).abs().max()),
                  "restored_baseline_delta": float((full - restored).abs().max()),
                  "max_blocked_attention": max(observed), "attention_scale_checks": len(observed)}
        for key in ("empty_mask_delta", "masked_feature_perturbation_delta", "batch_size_delta", "restored_baseline_delta"):
            if checks[key] > atol:
                raise AssertionError(f"Mask verification failed: {key}={checks[key]} > {atol}")
        if state_hash(model) != before:
            raise AssertionError("Inference changed model state")
        checks["model_state_unchanged"] = True
        return checks
