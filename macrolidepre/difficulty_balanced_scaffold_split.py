from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import pandas as pd

from pipeline_common import ensure_scage_on_path
from macrolidepre.split_audit import audit_split, write_comparison_if_available, write_split_atomic


SPLIT_NAMES = ("train", "valid", "test")


@dataclass(frozen=True)
class ScaffoldGroup:
    scaffold: str
    indices: Tuple[int, ...]
    positives: int
    negatives: int

    @property
    def size(self) -> int:
        return len(self.indices)


def _size_bin(size: int) -> str:
    if size == 1:
        return "1"
    if size <= 4:
        return "2-4"
    if size <= 9:
        return "5-9"
    return "10+"


def _profile(groups: Sequence[ScaffoldGroup]) -> Dict[str, int]:
    profile = {"1": 0, "2-4": 0, "5-9": 0, "10+": 0}
    for group in groups:
        profile[_size_bin(group.size)] += 1
    return profile


def _profile_loss(left: Sequence[ScaffoldGroup], right: Sequence[ScaffoldGroup]) -> float:
    left_profile = _profile(left)
    right_profile = _profile(right)
    left_total = max(len(left), 1)
    right_total = max(len(right), 1)
    return sum(
        abs(left_profile[key] / left_total - right_profile[key] / right_total)
        for key in left_profile
    )


def _build_candidate(
    groups: Sequence[ScaffoldGroup],
    target_sizes: Sequence[float],
    seed: int,
) -> List[List[ScaffoldGroup]]:
    """Use the Chemprop v1 scaffold-balanced ordering and whole-group allocation."""
    validation_size = target_sizes[1]
    test_size = target_sizes[2]
    large: List[ScaffoldGroup] = []
    small: List[ScaffoldGroup] = []
    for group in groups:
        if group.size > validation_size / 2 or group.size > test_size / 2:
            large.append(group)
        else:
            small.append(group)

    rng = random.Random(seed)
    rng.shuffle(large)
    rng.shuffle(small)
    ordered = large + small
    assigned: List[List[ScaffoldGroup]] = [[], [], []]
    counts = [0, 0, 0]
    for group in ordered:
        if counts[0] + group.size <= target_sizes[0]:
            destination = 0
        elif counts[1] + group.size <= target_sizes[1]:
            destination = 1
        else:
            destination = 2
        assigned[destination].append(group)
        counts[destination] += group.size
    return assigned


def _candidate_score(
    assigned: Sequence[Sequence[ScaffoldGroup]],
    target_sizes: Sequence[float],
    target_positives: Sequence[float],
    target_negatives: Sequence[float],
    total_count: int,
    positive_count: int,
    negative_count: int,
    seed: int,
) -> tuple[tuple[Any, ...], Dict[str, Any]]:
    totals = []
    for groups in assigned:
        totals.append(
            (
                sum(group.size for group in groups),
                sum(group.positives for group in groups),
                sum(group.negatives for group in groups),
            )
        )
    missing_class_violations = sum(
        int(size == 0 or positives == 0 or negatives == 0)
        for size, positives, negatives in totals
    )
    size_loss = sum(
        abs(totals[index][0] - target_sizes[index]) / max(total_count, 1)
        for index in range(3)
    )
    class_loss = sum(
        abs(totals[index][1] - target_positives[index]) / max(positive_count, 1)
        + abs(totals[index][2] - target_negatives[index]) / max(negative_count, 1)
        for index in range(3)
    )
    validation_test_profile_loss = _profile_loss(assigned[1], assigned[2])
    validation_test_scaffold_count_delta = abs(len(assigned[1]) - len(assigned[2]))
    score = (
        missing_class_violations,
        size_loss,
        class_loss,
        validation_test_profile_loss,
        validation_test_scaffold_count_delta,
        seed,
    )
    details = {
        "missing_class_violations": missing_class_violations,
        "size_loss": size_loss,
        "class_loss": class_loss,
        "validation_test_group_size_profile_loss": validation_test_profile_loss,
        "validation_test_scaffold_count_delta": validation_test_scaffold_count_delta,
        "totals": {
            name: {
                "size": totals[index][0],
                "positive_count": totals[index][1],
                "negative_count": totals[index][2],
                "scaffold_count": len(assigned[index]),
                "scaffold_size_bins": _profile(assigned[index]),
            }
            for index, name in enumerate(SPLIT_NAMES)
        },
    }
    return score, details


def create_and_audit_difficulty_balanced_scaffold_split(
    frame: pd.DataFrame,
    config: Dict[str, Any],
    split_root: Path,
    train_csv: Path,
) -> tuple[Path, Path, Dict[str, Any]]:
    split_config = config["split"]
    fractions = [
        float(split_config["train_fraction"]),
        float(split_config["valid_fraction"]),
        float(split_config["test_fraction"]),
    ]
    if abs(sum(fractions) - 1.0) > 1e-8:
        raise ValueError("Difficulty-balanced scaffold split fractions must sum to 1.")
    split_seed = int(split_config["split_seed"])
    split_candidates = int(split_config["split_candidates"])
    if split_candidates < 1:
        raise ValueError("split.split_candidates must be positive.")

    ensure_scage_on_path(config)
    from prepare_data import generate_scaffold

    smiles_column = config["data"]["smiles_column"]
    label_column = config["data"]["label_column"]
    include_chirality = bool(split_config["include_chirality"])
    labels = frame[label_column].astype(int).tolist()
    grouped: Dict[str, List[int]] = {}
    for index, smiles in enumerate(frame[smiles_column].astype(str)):
        scaffold = generate_scaffold(smiles, include_chirality=include_chirality)
        grouped.setdefault(scaffold, []).append(index)
    groups = [
        ScaffoldGroup(
            scaffold=scaffold,
            indices=tuple(sorted(indices)),
            positives=sum(labels[index] == 1 for index in indices),
            negatives=sum(labels[index] == 0 for index in indices),
        )
        for scaffold, indices in sorted(grouped.items())
    ]

    total_count = len(labels)
    positive_count = sum(labels)
    negative_count = total_count - positive_count
    target_sizes = [fraction * total_count for fraction in fractions]
    target_positives = [fraction * positive_count for fraction in fractions]
    target_negatives = [fraction * negative_count for fraction in fractions]

    best_score = None
    best_seed = None
    best_assigned = None
    best_details = None
    valid_candidate_count = 0
    for candidate_seed in range(split_seed, split_seed + split_candidates):
        assigned = _build_candidate(groups, target_sizes, candidate_seed)
        score, details = _candidate_score(
            assigned,
            target_sizes,
            target_positives,
            target_negatives,
            total_count,
            positive_count,
            negative_count,
            candidate_seed,
        )
        if score[0] == 0:
            valid_candidate_count += 1
        if best_score is None or score < best_score:
            best_score = score
            best_seed = candidate_seed
            best_assigned = assigned
            best_details = details

    if best_assigned is None or best_details is None or best_score is None:
        raise RuntimeError("No scaffold-balanced candidate was generated.")
    if best_details["missing_class_violations"] != 0:
        raise ValueError(
            "Could not produce train/valid/test sets containing both classes without scaffold leakage."
        )

    split_lists = {
        name: sorted(index for group in best_assigned[position] for index in group.indices)
        for position, name in enumerate(SPLIT_NAMES)
    }
    split = {
        "train_idx": split_lists["train"],
        "valid_idx": split_lists["valid"],
        "test_idx": split_lists["test"],
    }
    optimization = {
        "deterministic_for_fixed_seed_and_python_runtime": True,
        "base_method": "Chemprop v1 scaffold-balanced whole-group allocation",
        "selection_priority": [
            "both_classes",
            "sample_count_deviation",
            "label_count_deviation",
            "valid_test_scaffold_size_profile",
            "valid_test_scaffold_count_delta",
            "candidate_seed",
        ],
        "split_seed": split_seed,
        "split_candidates": split_candidates,
        "candidate_seed_range": [split_seed, split_seed + split_candidates - 1],
        "valid_candidate_count": valid_candidate_count,
        "selected_candidate_seed": best_seed,
        "num_scaffold_groups": len(groups),
        "large_scaffold_threshold": min(target_sizes[1], target_sizes[2]) / 2,
        "selected_score": best_details,
    }
    task_name = config["project"]["task_name"]
    split_path = split_root / "difficulty_balanced_scaffold" / f"{task_name}.pkl"
    audit_path = split_root / "difficulty_balanced_scaffold_audit.json"
    write_split_atomic(split_path, split)
    audit = audit_split(
        split,
        frame,
        config,
        train_csv,
        method=(
            "SCAGE-compatible Bemis-Murcko grouping with Chemprop-style scaffold-balanced "
            "allocation and label-aware candidate selection"
        ),
        audit_path=audit_path,
        optimization=optimization,
    )
    write_comparison_if_available(split_root)
    return split_path, audit_path, audit

