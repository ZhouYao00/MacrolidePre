from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import yaml


ROOT_DIR = Path(__file__).resolve().parent
CONFIG_PATH = ROOT_DIR / "config.yaml"


def load_config() -> Dict[str, Any]:
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(f"Configuration file not found: {CONFIG_PATH}")
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"Configuration must be a mapping: {CONFIG_PATH}")
    required = {"project", "data", "paths", "model", "training", "features", "split", "prediction"}
    missing = sorted(required.difference(config))
    if missing:
        raise ValueError(f"Missing configuration sections: {missing}")
    return config


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (ROOT_DIR / path).resolve()


def project_paths(config: Dict[str, Any], create: bool = False) -> Dict[str, Path]:
    raw = config["paths"]
    paths = {
        "root": ROOT_DIR,
        "scage": resolve_path(raw["scage_dir"]),
        "pretrain_checkpoint": resolve_path(raw["pretrain_checkpoint"]),
        "features": resolve_path(raw["features_dir"]),
        "splits": resolve_path(raw["splits_dir"]),
        "models": resolve_path(raw["models_dir"]),
        "results": resolve_path(raw["results_dir"]),
        "logs": resolve_path(raw["logs_dir"]),
    }
    if create:
        for key in ("features", "splits", "models", "results", "logs"):
            paths[key].mkdir(parents=True, exist_ok=True)
        (paths["splits"] / "scaffold").mkdir(parents=True, exist_ok=True)
    return paths


def ensure_scage_on_path(
    config: Dict[str, Any] | None = None,
    scage_dir: str | Path | None = None,
) -> Path:
    config = config or load_config()
    resolved_scage_dir = resolve_path(scage_dir) if scage_dir is not None else project_paths(config)["scage"]
    if not resolved_scage_dir.is_dir():
        raise FileNotFoundError(f"SCAGE directory not found: {resolved_scage_dir}")
    value = str(resolved_scage_dir)
    if value not in sys.path:
        sys.path.insert(0, value)
    return resolved_scage_dir


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def collect_software_versions() -> Dict[str, str]:
    versions = {"python": platform.python_version(), "platform": platform.platform()}
    for module_name in ("numpy", "pandas", "rdkit", "torch"):
        try:
            module = __import__(module_name)
            versions[module_name] = str(getattr(module, "__version__", "unknown"))
        except Exception as exc:  # pragma: no cover - environment reporting only
            versions[module_name] = f"unavailable: {type(exc).__name__}"
    return versions


def validate_model_config(model: Dict[str, Any]) -> None:
    for key in ("embed_dim", "hidden_dim", "layer_num", "num_heads"):
        if int(model[key]) <= 0:
            raise ValueError(f"model.{key} must be positive; got {model[key]}")
    if int(model["embed_dim"]) % int(model["num_heads"]) != 0:
        raise ValueError("model.embed_dim must be divisible by model.num_heads.")
    for key in ("encoder_dropout", "head_dropout"):
        if not 0 <= float(model[key]) < 1:
            raise ValueError(f"model.{key} must be in [0, 1); got {model[key]}")
    dist_bar = [int(value) for value in model["dist_bar"]]
    if not 1 <= len(dist_bar) <= 3 or any(a >= b for a, b in zip(dist_bar, dist_bar[1:])):
        raise ValueError(f"model.dist_bar must contain 1-3 strictly increasing integers; got {dist_bar}")


def validate_training_config(training: Dict[str, Any]) -> None:
    if float(training["learning_rate"]) <= 0:
        raise ValueError("training.learning_rate must be positive.")
    if float(training["weight_decay"]) < 0:
        raise ValueError("training.weight_decay cannot be negative.")
    for key in ("batch_size", "max_epochs", "patience"):
        if int(training[key]) <= 0:
            raise ValueError(f"training.{key} must be positive; got {training[key]}")
    if int(training["workers"]) < 0:
        raise ValueError("training.workers cannot be negative.")
    if not training["seeds"]:
        raise ValueError("training.seeds cannot be empty.")


def update_run_manifest(
    section: str,
    payload: Dict[str, Any],
    config: Dict[str, Any] | None = None,
) -> Path:
    manifest_path = ROOT_DIR / "run_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = {
            "project_root": str(ROOT_DIR),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
    effective_config = config or load_config()
    manifest["method_profile"] = effective_config["project"]["method_profile"]
    manifest["config_path"] = str(CONFIG_PATH)
    manifest["config_sha256"] = sha256_file(CONFIG_PATH)
    manifest["last_effective_config"] = effective_config
    scage_dir = project_paths(effective_config)["scage"]
    method_files = {
        "finetune_mpp": scage_dir / "finetune_mpp.py",
        "prepare_data": scage_dir / "prepare_data.py",
        "compound_tools": scage_dir / "data_process" / "compound_tools.py",
        "scage_model": scage_dir / "models" / "scage.py",
    }
    manifest["scage_source_sha256"] = {
        name: sha256_file(path) for name, path in method_files.items() if path.exists()
    }
    manifest["software"] = collect_software_versions()
    if isinstance(manifest.get(section), dict) and isinstance(payload, dict):
        manifest[section].update(payload)
    else:
        manifest[section] = payload
    manifest["updated_at"] = datetime.now(timezone.utc).isoformat()
    write_json_atomic(manifest_path, manifest)
    return manifest_path
