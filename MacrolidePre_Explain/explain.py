"""CLI coordinator. All artifacts stay inside this isolated module directory."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

# Also suppress bytecode in imported pretrain and macrolidepre packages.
sys.dont_write_bytecode = True
MODULE_DIR = Path(__file__).resolve().parent
DEFAULT_ROOT = MODULE_DIR.parent

import yaml
from rdkit import rdBase

from explanation.partition import PartitionRules, partition_molecule, validate_partition
from explanation.reporting import draw_partition, write_csv, write_json, write_partitions


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def code_hashes(root):
    return {str(p.resolve()): file_hash(p) for p in sorted(Path(root).rglob("*.py"))}


def parse_args():
    p = argparse.ArgumentParser(description="Complete macrolide partitions and SCAGE all-layer key masking.")
    p.add_argument("--stage", choices=["partition", "explain", "all"], default="all")
    p.add_argument("--project-root", default=str(DEFAULT_ROOT))
    p.add_argument("--input", required=True, help="CSV; relative paths are relative to project-root")
    p.add_argument("--smiles-column", default="smiles")
    p.add_argument("--name-column", default="name")
    p.add_argument("--feature-meta", help="Existing design feature metadata; required for explain/all")
    p.add_argument("--partitions", help="Saved partitions.jsonl; required for explain")
    p.add_argument("--scage-dir", default="pretrain")
    p.add_argument("--models-dir", default="models/difficulty_balanced_scaffold_final_test")
    p.add_argument("--model-pattern", default="best_model_seed{seed}.pth")
    p.add_argument("--seeds", default="1,2,3,4,5,6,7,8,9,10")
    p.add_argument("--rules", default=str(MODULE_DIR / "configs/explanation.yaml"))
    p.add_argument("--long-branch-atoms", type=int, default=None)
    p.add_argument("--min-child-atoms", type=int, default=None)
    p.add_argument("--min-macrocycle-atoms", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=16, help="Masked variants per inference batch")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--output-dir", default=str(MODULE_DIR / "outputs"), help="Must stay within this module")
    p.add_argument("--run-name", default=None, help="A new single directory name; existing runs are never overwritten")
    p.add_argument("--limit", type=int, default=None, help="Pilot: first N CSV rows; still hashes complete CSV")
    p.add_argument("--figures", choices=["svg", "none"], default="svg")
    p.add_argument("--verify-mask", action="store_true", help="Audit first successful molecule for every seed")
    p.add_argument("--reference-predictions", help="Optional existing prediction CSV to compare full probabilities")
    return p.parse_args()


def main():
    args = parse_args()
    root = Path(args.project_root).resolve()
    sys.path.insert(0, str(root))

    def resolve(value):
        path = Path(value)
        return path.resolve() if path.is_absolute() else (root / path).resolve()

    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        raise ValueError("batch-size and limit must be positive")
    if args.stage in ("explain", "all") and not args.feature_meta:
        raise ValueError("--feature-meta is required; this module never regenerates conformations")
    if args.stage == "explain" and not args.partitions:
        raise ValueError("--partitions is required for --stage explain")
    config = yaml.safe_load(resolve(args.rules).read_text(encoding="utf-8"))
    for attr in ("long_branch_atoms", "min_child_atoms", "min_macrocycle_atoms"):
        value = getattr(args, attr)
        if value is not None:
            config["partition"][attr] = value
    rules = PartitionRules(config["partition"])
    epsilon = float(config["attribution"]["zero_tolerance"])
    atol = float(config["attribution"]["verification_atol"])
    if not 0 <= epsilon < 1 or not 0 < atol < 1:
        raise ValueError("Invalid attribution tolerances")
    seeds = [int(s) for s in args.seeds.split(",")]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Seeds must be nonempty and unique")
    source = resolve(args.input)
    source_hash = file_hash(source)
    with source.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if args.smiles_column not in (reader.fieldnames or []):
            raise ValueError("SMILES column missing")
        source_rows = list(reader)
    if not source_rows:
        raise ValueError("Empty input CSV")
    records = []
    for i, row in enumerate(source_rows[:args.limit], 1):
        records.append({"input_index": i, "name": (row.get(args.name_column) or "").strip() or f"mol_{i}",
                        "smiles": row[args.smiles_column] or "", "source_sha256": source_hash,
                        "rules": config["partition"], "rdkit_version": rdBase.rdkitVersion})
    scage_dir = resolve(args.scage_dir)
    before = code_hashes(scage_dir)
    adapter = None
    features = None
    checkpoints = []
    if args.stage in ("explain", "all"):
        from explanation.scage_adapter import ScageAdapter
        adapter = ScageAdapter(resolve(args.models_dir), scage_dir, args.device)
        checkpoints = adapter.checkpoints(seeds, args.model_pattern)
    if args.stage == "explain":
        saved_records = [json.loads(line) for line in resolve(args.partitions).read_text(encoding="utf-8").splitlines() if line.strip()]
        saved = {r["input_index"]: r for r in saved_records}
        if len(saved) != len(saved_records):
            raise ValueError("Duplicate saved partition input_index")
        for record in records:
            prior = saved.get(record["input_index"])
            if prior is None or any(prior.get(k) != record[k] for k in
                                    ("smiles", "name", "source_sha256", "rules", "rdkit_version")):
                raise ValueError("Saved partitions differ from input/rules/RDKit version; use matching inputs")
            record.update(prior)
            if record["status"] == "ok":
                validate_partition(record["partition"], rules)
    else:
        for record in records:
            try:
                record["partition"] = partition_molecule(record["smiles"], rules)
                record["status"] = "ok"
            except ValueError as exc:
                record.update(status="failed", error=str(exc))
        print(f"Partitioned {sum(r['status']=='ok' for r in records)}/{len(records)} molecules", flush=True)
    output_base = resolve(args.output_dir)
    if not output_base.is_relative_to(MODULE_DIR):
        raise ValueError("--output-dir must be inside MacrolidePre_Explain to keep project files untouched")
    run_name = args.run_name or datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    if Path(run_name).name != run_name or run_name in (".", "..") or "/" in run_name or "\\" in run_name:
        raise ValueError("run-name must be a single directory name")
    out = output_base / run_name
    out.mkdir(parents=True, exist_ok=False)
    manifest = {"status": "running", "started_at": datetime.now(timezone.utc).isoformat(),
                "method": "scage_all_layer_key_isolation_frozen_geometry", "arguments": vars(args),
                "source_sha256": source_hash, "rules": config, "rdkit_version": rdBase.rdkitVersion,
                "pretrain_code_before": before, "implementation_sha256": code_hashes(MODULE_DIR),
                "checkpoints": checkpoints, "output_dir": str(out),
                "interpretation": "Signed model sensitivity; not physical deletion; not additive or causal"}
    write_json(out / "run_manifest.json", manifest)
    try:
        write_partitions(out, records)
        if args.figures == "svg":
            for record in records:
                if record["status"] == "ok":
                    draw_partition(out, record)
        if adapter is not None:
            from explanation.scage_adapter import load_features
            from explanation.attribution import paired_rows, summarize
            import torch
            features, feature_audit = load_features(resolve(args.feature_meta), source, records)
            manifest["features"] = feature_audit
            manifest["model_metadata"] = {"path": str(adapter.meta_path), "sha256": file_hash(adapter.meta_path),
                                          "model": adapter.model_config, "split_method": adapter.meta.get("split_method"),
                                          "effective_behavior": adapter.meta.get("effective_behavior")}
            valid = []
            for record in records:
                if record["status"] != "ok":
                    continue
                try:
                    if record["input_index"] not in features:
                        raise ValueError("No cached feature for source row")
                    adapter.verify_feature(features[record["input_index"]], record)
                    valid.append(record)
                except ValueError as exc:
                    record["explanation_error"] = str(exc)
            manifest["mask_audits"] = []
            rows = []
            reference = None
            reference_differences = []
            if args.reference_predictions:
                with resolve(args.reference_predictions).open(encoding="utf-8-sig", newline="") as handle:
                    reference = {int(r["input_index"]): r for r in csv.DictReader(handle)}
                manifest["reference_predictions_sha256"] = file_hash(resolve(args.reference_predictions))
            if valid:
                for checkpoint in checkpoints:
                    seed = checkpoint["seed"]
                    print(f"Loading seed {seed}; explaining {len(valid)} molecules", flush=True)
                    model = adapter.load_model(checkpoint)
                    if args.verify_mask:
                        first = valid[0]
                        fragment = min(first["partition"]["fragments"], key=lambda f: (abs(f["heavy_atom_count"] - 6), f["fragment_id"]))
                        audit = adapter.verify_mask(model, features[first["input_index"]], fragment, atol)
                        manifest["mask_audits"].append({"seed": seed, "input_index": first["input_index"],
                                                       "fragment_id": fragment["fragment_id"], **audit})
                    for number, record in enumerate(valid, 1):
                        baseline, masked = adapter.predict_fragments(model, features[record["input_index"]],
                                                                     record["partition"]["fragments"], args.batch_size)
                        added = paired_rows(record, seed, baseline, masked)
                        rows.extend(added)
                        if reference is not None:
                            ref = reference.get(record["input_index"])
                            key = f"probability_seed{seed}"
                            if ref is None or not ref.get(key) or ref.get(args.smiles_column) != record["smiles"]:
                                raise ValueError("Reference prediction row/SMILES/seed missing or mismatched")
                            difference = abs(float(ref[key]) - added[0]["full_probability"])
                            reference_differences.append(difference)
                            if difference > atol:
                                raise ValueError(f"Baseline mismatch row {record['input_index']} seed {seed}: {difference}")
                        if number % 10 == 0 or number == len(valid):
                            print(f"Seed {seed}: {number}/{len(valid)} molecules; all fragments retained", flush=True)
                    write_csv(out / "contributions_per_seed.csv", rows)
                    del model
                    torch.cuda.empty_cache()
            summary = summarize(rows, records, seeds, epsilon)
            write_csv(out / "contributions_per_seed.csv", rows, ["input_index", "fragment_id", "seed", "delta_probability"])
            write_csv(out / "contributions.csv", summary, ["input_index", "fragment_id", "mean_delta_probability"])
            if args.figures == "svg":
                for record in valid:
                    draw_partition(out, record, {r["fragment_id"]: r["mean_delta_probability"] for r in summary
                                                 if r["input_index"] == record["input_index"]})
            successful = {r["input_index"] for r in valid}
            statuses = [{"input_index": r["input_index"], "name": r["name"], "smiles": r["smiles"],
                         "partition_status": r["status"],
                         "explanation_status": "ok" if r["input_index"] in successful else "failed",
                         "error": r.get("explanation_error", r.get("error", "")),
                         "fragment_count": len(r.get("partition", {}).get("fragments", []))} for r in records]
            write_csv(out / "molecule_status.csv", statuses)
            manifest["num_explained"] = len(valid)
            manifest["num_fragment_explanations"] = len(summary)
            if reference_differences:
                manifest["max_reference_probability_difference"] = max(reference_differences)
            failed = len(records) - len(valid)
        else:
            failed = sum(r["status"] != "ok" for r in records)
        manifest.update(status="completed" if failed == 0 else "completed_with_failures",
                        num_input=len(records), num_failed=failed)
    except Exception as exc:
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        manifest["pretrain_code_unchanged"] = code_hashes(scage_dir) == before
        manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
        write_json(out / "run_manifest.json", manifest)
    print(f"Results: {out}\nStatus: {manifest['status']}", flush=True)
    return 0 if manifest["num_failed"] == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
