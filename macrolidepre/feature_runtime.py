from __future__ import annotations

import copy
import json
import os
import pickle
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import pandas as pd

from pipeline_common import ensure_scage_on_path, resolve_path, sha256_file, write_json_atomic
from macrolidepre.data_io import safe_source_name


def _feature_path_fields(meta: Dict[str, Any]) -> Iterable[Tuple[Dict[str, Any], str]]:
    for key in ("source_csv", "feature_pickle", "errors_csv"):
        if key in meta:
            yield meta, key
    signature = meta.get("feature_signature", {})
    if "compound_tools_path" in signature:
        yield signature, "compound_tools_path"
    for shard in meta.get("shards", []):
        yield shard, "path"


def load_feature_metadata(meta_path: Path) -> Dict[str, Any]:
    """Resolve feature file paths relative to the metadata file, independent of cwd."""
    meta_path = Path(meta_path).resolve()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    for record, key in _feature_path_fields(meta):
        record[key] = str((meta_path.parent / record[key]).resolve())
    return meta


def _write_feature_metadata(meta_path: Path, meta: Dict[str, Any]) -> None:
    """Store portable paths while retaining absolute paths in the runtime metadata."""
    base = Path(meta_path).resolve().parent
    stored = copy.deepcopy(meta)
    for record, key in _feature_path_fields(stored):
        path = (base / record[key]).resolve()
        record[key] = Path(os.path.relpath(path, base)).as_posix()
    write_json_atomic(meta_path, stored)


def _feature_signature(config: Dict[str, Any], mode: str) -> Dict[str, Any]:
    scage_dir = resolve_path(config["paths"]["scage_dir"])
    code_path = scage_dir / "data_process" / "compound_tools.py"
    signature = {
        "method": "mol_to_data_pkl",
        "compound_tools_path": str(code_path),
        "compound_tools_sha256": sha256_file(code_path),
        "smiles_column": config["data"]["smiles_column"],
        "mode": mode,
    }
    if mode == "train":
        signature["label_column"] = config["data"]["label_column"]
    else:
        signature["name_column"] = config["data"]["name_column"]
    return signature


def _featurize_one(task: Tuple[int, str, Any, str | None, str | None]) -> Tuple[int, Dict[str, Any] | None, str]:
    zero_index, smiles, label, name, scage_dir = task
    try:
        ensure_scage_on_path(scage_dir=scage_dir)
        from rdkit.Chem import AllChem
        from data_process.compound_tools import mol_to_data_pkl

        molecule = AllChem.MolFromSmiles(smiles)
        if molecule is None:
            return zero_index, None, "invalid_smiles"
        data = mol_to_data_pkl(molecule)
        if data is None:
            return zero_index, None, "empty_molecule"
        data["smiles"] = smiles
        data["input_index"] = zero_index + 1
        if label is not None:
            data["label"] = int(label)
        if name is not None:
            data["name"] = str(name)
        return zero_index, data, ""
    except Exception as exc:
        return zero_index, None, f"{type(exc).__name__}: {exc}"


def _run_tasks(
    tasks: Sequence[Tuple[int, str, Any, str | None, str | None]],
    workers: int,
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    workers = max(1, int(workers))
    valid: Dict[int, Dict[str, Any]] = {}
    errors: Dict[int, str] = {}
    total = len(tasks)
    if workers == 1:
        iterator: Iterable[Tuple[int, Dict[str, Any] | None, str]] = map(_featurize_one, tasks)
        for done, (index, data, error) in enumerate(iterator, start=1):
            if data is None:
                errors[index] = error
            else:
                valid[index] = data
            if done % 200 == 0 or done == total:
                print(f"Featurized {done}/{total}")
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(_featurize_one, task) for task in tasks]
            for done, future in enumerate(as_completed(futures), start=1):
                index, data, error = future.result()
                if data is None:
                    errors[index] = error
                else:
                    valid[index] = data
                if done % 200 == 0 or done == total:
                    print(f"Featurized {done}/{total}")
    valid_items = [valid[index] for index in sorted(valid)]
    error_items = [
        {"input_index": index + 1, "error_message": errors[index]} for index in sorted(errors)
    ]
    return valid_items, error_items


def _write_pickle_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        pickle.dump(payload, handle)
    temporary.replace(path)


def featurize_train(
    frame: pd.DataFrame,
    config: Dict[str, Any],
    train_csv: Path,
    features_dir: Path,
    force: bool = False,
) -> tuple[Path, Dict[str, Any]]:
    task_name = config["project"]["task_name"]
    output_path = features_dir / f"{task_name}.pkl"
    meta_path = features_dir / f"{task_name}_meta.json"
    source_hash = sha256_file(train_csv)
    signature = _feature_signature(config, "train")
    if not force and output_path.exists() and meta_path.exists():
        meta = load_feature_metadata(meta_path)
        if (
            meta.get("source_sha256") == source_hash
            and meta.get("num_valid") == len(frame)
            and meta.get("feature_signature") == signature
        ):
            print(f"Using existing training features: {output_path}")
            return output_path, meta

    smiles_column = config["data"]["smiles_column"]
    label_column = config["data"]["label_column"]
    scage_dir = str(resolve_path(config["paths"]["scage_dir"]))
    tasks = [
        (index, str(row[smiles_column]), int(row[label_column]), None, scage_dir)
        for index, (_, row) in enumerate(frame.iterrows())
    ]
    items, errors = _run_tasks(tasks, int(config["features"]["train_workers"]))
    if errors:
        error_path = features_dir / "train_feature_errors.csv"
        pd.DataFrame(errors).to_csv(error_path, index=False, encoding="utf-8-sig")
        raise ValueError(
            f"Training featurization failed for {len(errors)} rows. "
            f"No training pickle was written. See: {error_path}"
        )
    if len(items) != len(frame):
        raise RuntimeError(f"Training feature count mismatch: {len(items)} != {len(frame)}")
    _write_pickle_atomic(output_path, items)
    meta = {
        "method": "pretrain.data_process.compound_tools.mol_to_data_pkl",
        "source_csv": str(train_csv),
        "source_sha256": source_hash,
        "num_total": len(frame),
        "num_valid": len(items),
        "num_invalid": 0,
        "workers": int(config["features"]["train_workers"]),
        "feature_pickle": str(output_path),
        "feature_pickle_sha256": sha256_file(output_path),
        "feature_signature": signature,
    }
    _write_feature_metadata(meta_path, meta)
    return output_path, meta


def featurize_design(
    frame: pd.DataFrame,
    config: Dict[str, Any],
    source_csv: Path,
    features_dir: Path,
    workers: int | None = None,
    shard_size: int | None = None,
    force: bool = False,
) -> tuple[str, Path, Dict[str, Any]]:
    source = safe_source_name(source_csv)
    meta_path = features_dir / f"{source}_meta.json"
    source_hash = sha256_file(source_csv)
    signature = _feature_signature(config, "design")
    if not force and meta_path.exists():
        meta = load_feature_metadata(meta_path)
        shard_paths = [Path(record["path"]) for record in meta.get("shards", [])]
        if (
            meta.get("source_sha256") == source_hash
            and meta.get("num_total") == len(frame)
            and meta.get("feature_signature") == signature
            and all(path.exists() for path in shard_paths)
        ):
            print(f"Using existing design features: {meta_path}")
            return source, meta_path, meta

    smiles_column = config["data"]["smiles_column"]
    name_column = config["data"]["name_column"]
    scage_dir = str(resolve_path(config["paths"]["scage_dir"]))
    workers = int(workers if workers is not None else config["features"]["design_workers"])
    shard_size = max(1, int(shard_size if shard_size is not None else config["features"]["design_shard_size"]))
    shard_dir = features_dir / source
    shard_dir.mkdir(parents=True, exist_ok=True)
    for stale in shard_dir.glob("part_*.pkl"):
        stale.unlink()

    shard_records = []
    all_errors: List[Dict[str, Any]] = []
    total_valid = 0
    for start in range(0, len(frame), shard_size):
        end = min(start + shard_size, len(frame))
        part = frame.iloc[start:end]
        tasks = [
            (
                int(row["input_index"]) - 1,
                str(row[smiles_column]) if pd.notna(row[smiles_column]) else "",
                None,
                str(row[name_column]),
                scage_dir,
            )
            for _, row in part.iterrows()
        ]
        items, errors = _run_tasks(tasks, workers)
        shard_path = shard_dir / f"part_{start // shard_size:05d}.pkl"
        _write_pickle_atomic(shard_path, items)
        total_valid += len(items)
        all_errors.extend(errors)
        shard_records.append(
            {
                "path": str(shard_path.resolve()),
                "path_sha256": sha256_file(shard_path),
                "start_input_index": start + 1,
                "end_input_index": end,
                "num_items": len(items),
            }
        )

    errors_path = features_dir / f"{source}_feature_errors.csv"
    pd.DataFrame(all_errors, columns=["input_index", "error_message"]).to_csv(
        errors_path, index=False, encoding="utf-8-sig"
    )
    meta = {
        "method": "pretrain.data_process.compound_tools.mol_to_data_pkl",
        "source": source,
        "source_csv": str(source_csv),
        "source_sha256": source_hash,
        "format": "sharded",
        "num_total": len(frame),
        "num_valid": total_valid,
        "num_invalid": len(all_errors),
        "workers": workers,
        "shard_size": shard_size,
        "errors_csv": str(errors_path.resolve()),
        "shards": shard_records,
        "feature_signature": signature,
    }
    _write_feature_metadata(meta_path, meta)
    return source, meta_path, meta


def load_design_shards(meta: Dict[str, Any]) -> Iterable[List[Dict[str, Any]]]:
    for record in meta.get("shards", []):
        path = Path(record["path"])
        with path.open("rb") as handle:
            yield pickle.load(handle)
