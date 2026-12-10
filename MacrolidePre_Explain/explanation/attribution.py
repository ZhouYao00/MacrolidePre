"""Signed paired differences, with no additivity or causal assumptions."""
import math
from collections import defaultdict
from statistics import mean, pstdev


def sigmoid(value):
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exp = math.exp(value)
    return exp / (1.0 + exp)


def paired_rows(record, seed, baseline, masked_logits):
    fragments = record["partition"]["fragments"]
    if len(fragments) != len(masked_logits):
        raise ValueError("Missing fragment predictions")
    full_p = sigmoid(baseline)
    rows = []
    for fragment, masked in zip(fragments, masked_logits):
        masked_p = sigmoid(masked)
        rows.append({"input_index": record["input_index"], "name": record["name"],
                     "smiles": record["smiles"], "fragment_id": fragment["fragment_id"],
                     "seed": seed, "full_logit": baseline, "masked_logit": masked,
                     "full_probability": full_p, "masked_probability": masked_p,
                     "delta_probability": full_p - masked_p, "delta_logit": baseline - masked})
    return rows


def summarize(rows, records, seeds, epsilon):
    grouped = defaultdict(list)
    lookup = {r["input_index"]: r for r in records}
    for row in rows:
        grouped[(row["input_index"], row["fragment_id"])].append(row)
    output = []
    for (index, fid), values in sorted(grouped.items()):
        if sorted(v["seed"] for v in values) != sorted(seeds):
            raise ValueError("Incomplete or duplicate ensemble results")
        record = lookup[index]
        fragment = next(f for f in record["partition"]["fragments"] if f["fragment_id"] == fid)
        deltas = [v["delta_probability"] for v in values]
        positive = sum(d > epsilon for d in deltas)
        negative = sum(d < -epsilon for d in deltas)
        output.append({"input_index": index, "name": record["name"], "smiles": record["smiles"],
                       "fragment_id": fid, "type": fragment["type"], "parent_id": fragment["parent_id"],
                       "branch_id": fragment["branch_id"], "atom_indices": fragment["atom_indices"],
                       "heavy_atom_count": fragment["heavy_atom_count"], "annotations": fragment["annotations"],
                       "masked_atom_fraction": fragment["heavy_atom_count"] / record["partition"]["atom_count"],
                       "mean_full_probability": mean(v["full_probability"] for v in values),
                       "mean_masked_probability": mean(v["masked_probability"] for v in values),
                       "mean_delta_probability": mean(deltas), "std_delta_probability": pstdev(deltas),
                       "mean_delta_logit": mean(v["delta_logit"] for v in values),
                       "positive_model_count": positive, "negative_model_count": negative,
                       "near_zero_model_count": len(values) - positive - negative,
                       "model_count": len(values), "sign_disagreement": positive > 0 and negative > 0})
    return output
