from __future__ import annotations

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
    size: int
    positives: int
    negatives: int


def _objective(
    totals: Sequence[Sequence[int]],
    target_totals: Sequence[float],
    target_positives: Sequence[float],
    target_negatives: Sequence[float],
    total_count: int,
    positive_count: int,
    negative_count: int,
    size_weight: float,
    class_weight: float,
) -> tuple[int, float, float, float]:
    missing_class_violations = sum(
        int(size == 0 or positives == 0 or negatives == 0)
        for size, positives, negatives in totals
    )
    size_loss = sum(
        abs(totals[index][0] - target_totals[index]) / max(total_count, 1)
        for index in range(3)
    )
    class_loss = sum(
        abs(totals[index][1] - target_positives[index]) / max(positive_count, 1)
        + abs(totals[index][2] - target_negatives[index]) / max(negative_count, 1)
        for index in range(3)
    )
    weighted_loss = size_weight * size_loss + class_weight * class_loss
    return missing_class_violations, weighted_loss, size_loss, class_loss


def _changed_totals(
    totals: Sequence[Sequence[int]],
    source: int | None,
    destination: int | None,
    remove_group: ScaffoldGroup | None,
    add_group: ScaffoldGroup | None,
) -> List[List[int]]:
    candidate = [list(values) for values in totals]
    if source is not None and remove_group is not None:
        candidate[source][0] -= remove_group.size
        candidate[source][1] -= remove_group.positives
        candidate[source][2] -= remove_group.negatives
    if destination is not None and add_group is not None:
        candidate[destination][0] += add_group.size
        candidate[destination][1] += add_group.positives
        candidate[destination][2] += add_group.negatives
    return candidate


def _score(totals, objective_args):
    return _objective(totals, *objective_args)


def _candidate_groups(
    groups: Sequence[ScaffoldGroup],
    assignment: Sequence[int],
    split_index: int,
    limit: int = 96,
) -> List[ScaffoldGroup]:
    candidates = [group for group, owner in zip(groups, assignment) if owner == split_index]
    candidates.sort(
        key=lambda group: (
            group.size,
            -abs(group.positives - group.negatives),
            group.scaffold,
            group.indices[0],
        )
    )
    return candidates[:limit]


def create_and_audit_balanced_scaffold_split(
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
        raise ValueError("Balanced scaffold split fractions must sum to 1.")
    size_weight = float(split_config["size_weight"])
    class_weight = float(split_config["class_weight"])
    max_steps = int(split_config["max_search_steps"])
    if size_weight < 0 or class_weight < 0 or size_weight + class_weight <= 0:
        raise ValueError("At least one positive split objective weight is required.")
    if max_steps < 1:
        raise ValueError("split.max_search_steps must be positive.")

    ensure_scage_on_path(config)
    from prepare_data import generate_scaffold

    smiles_column = config["data"]["smiles_column"]
    label_column = config["data"]["label_column"]
    include_chirality = bool(split_config["include_chirality"])
    grouped: Dict[str, List[int]] = {}
    labels = frame[label_column].astype(int).tolist()
    for index, smiles in enumerate(frame[smiles_column].astype(str)):
        scaffold = generate_scaffold(smiles, include_chirality=include_chirality)
        grouped.setdefault(scaffold, []).append(index)
    groups = [
        ScaffoldGroup(
            scaffold=scaffold,
            indices=tuple(sorted(indices)),
            size=len(indices),
            positives=sum(labels[index] == 1 for index in indices),
            negatives=sum(labels[index] == 0 for index in indices),
        )
        for scaffold, indices in grouped.items()
    ]
    global_positive_rate = sum(labels) / len(labels)
    groups.sort(
        key=lambda group: (
            -group.size,
            -abs(group.positives / group.size - global_positive_rate),
            group.scaffold,
            group.indices[0],
        )
    )

    total_count = len(labels)
    positive_count = sum(labels)
    negative_count = total_count - positive_count
    target_totals = [fraction * total_count for fraction in fractions]
    target_positives = [fraction * positive_count for fraction in fractions]
    target_negatives = [fraction * negative_count for fraction in fractions]
    objective_args = (
        target_totals,
        target_positives,
        target_negatives,
        total_count,
        positive_count,
        negative_count,
        size_weight,
        class_weight,
    )

    assignment: List[int] = []
    totals: List[List[int]] = [[0, 0, 0] for _ in range(3)]
    for group in groups:
        choices = []
        for destination in range(3):
            candidate = _changed_totals(totals, None, destination, None, group)
            choices.append((_score(candidate, objective_args), destination, candidate))
        _, selected, totals = min(choices, key=lambda item: (item[0], item[1]))
        assignment.append(selected)

    initial_score = _score(totals, objective_args)
    steps = 0
    moves = 0
    swaps = 0
    while steps < max_steps:
        current = _score(totals, objective_args)
        best_move = None
        for group_index, group in enumerate(groups):
            source = assignment[group_index]
            removed = _changed_totals(totals, source, None, group, None)
            for destination in range(3):
                if destination == source:
                    continue
                candidate = _changed_totals(removed, None, destination, None, group)
                score = _score(candidate, objective_args)
                key = (score, group.scaffold, destination)
                if score < current and (best_move is None or key < best_move[0]):
                    best_move = (key, group_index, destination, candidate)
        if best_move is not None:
            _, group_index, destination, totals = best_move
            assignment[group_index] = destination
            steps += 1
            moves += 1
            continue

        best_swap = None
        group_to_index = {group: index for index, group in enumerate(groups)}
        candidates = [_candidate_groups(groups, assignment, index) for index in range(3)]
        for left_split in range(3):
            for right_split in range(left_split + 1, 3):
                for left_group in candidates[left_split]:
                    left_removed = _changed_totals(totals, left_split, None, left_group, None)
                    for right_group in candidates[right_split]:
                        candidate = _changed_totals(
                            left_removed,
                            right_split,
                            left_split,
                            right_group,
                            right_group,
                        )
                        candidate = _changed_totals(candidate, None, right_split, None, left_group)
                        score = _score(candidate, objective_args)
                        key = (score, left_group.scaffold, right_group.scaffold)
                        if score < current and (best_swap is None or key < best_swap[0]):
                            best_swap = (
                                key,
                                group_to_index[left_group],
                                group_to_index[right_group],
                                candidate,
                            )
        if best_swap is None:
            break
        _, left_index, right_index, totals = best_swap
        assignment[left_index], assignment[right_index] = assignment[right_index], assignment[left_index]
        steps += 1
        swaps += 1

    final_score = _score(totals, objective_args)
    if final_score[0] != 0:
        raise ValueError("Could not produce train/valid/test sets containing both classes without scaffold leakage.")

    split_lists = {name: [] for name in SPLIT_NAMES}
    for group, owner in zip(groups, assignment):
        split_lists[SPLIT_NAMES[owner]].extend(group.indices)
    split = {
        "train_idx": sorted(split_lists["train"]),
        "valid_idx": sorted(split_lists["valid"]),
        "test_idx": sorted(split_lists["test"]),
    }
    optimization = {
        "deterministic": True,
        "random_seed": None,
        "size_weight": size_weight,
        "class_weight": class_weight,
        "max_search_steps": max_steps,
        "steps_used": steps,
        "moves": moves,
        "swaps": swaps,
        "num_scaffold_groups": len(groups),
        "initial_objective": {
            "missing_class_violations": initial_score[0],
            "weighted_loss": initial_score[1],
            "size_loss": initial_score[2],
            "class_loss": initial_score[3],
        },
        "final_objective": {
            "missing_class_violations": final_score[0],
            "weighted_loss": final_score[1],
            "size_loss": final_score[2],
            "class_loss": final_score[3],
        },
    }
    task_name = config["project"]["task_name"]
    split_path = split_root / "balanced_scaffold" / f"{task_name}.pkl"
    audit_path = split_root / "balanced_scaffold_audit.json"
    write_split_atomic(split_path, split)
    audit = audit_split(
        split,
        frame,
        config,
        train_csv,
        method="Deterministic label-balanced Bemis-Murcko scaffold split",
        audit_path=audit_path,
        optimization=optimization,
    )
    write_comparison_if_available(split_root)
    return split_path, audit_path, audit

