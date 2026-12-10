"""Chemistry rules and deterministic full partitions; no SCAGE dependency."""
from __future__ import annotations

import hashlib
import json
from collections import Counter

from rdkit import Chem
from rdkit.Chem import BRICS


class PartitionError(ValueError):
    pass


def parse_molecule(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        raise PartitionError("invalid_or_empty_smiles")
    if any(a.GetAtomicNum() <= 1 for a in mol.GetAtoms()):
        raise PartitionError("explicit_hydrogen_or_dummy_atom_not_supported")
    return mol


def atom_order_hash(mol):
    payload = {
        "atoms": [(a.GetAtomicNum(), a.GetIsotope(), a.GetFormalCharge(),
                   int(a.GetChiralTag()), a.GetNumExplicitHs(), a.GetIsAromatic())
                  for a in mol.GetAtoms()],
        "bonds": [(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), str(b.GetBondType()),
                   int(b.GetStereo())) for b in mol.GetBonds()],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def components(mol, atoms, removed_bonds=()):
    remaining = set(atoms)
    removed = {tuple(sorted(x)) for x in removed_bonds}
    result = []
    while remaining:
        start = min(remaining)
        group, todo = {start}, [start]
        remaining.remove(start)
        while todo:
            a = todo.pop()
            for neighbor in mol.GetAtomWithIdx(a).GetNeighbors():
                b = neighbor.GetIdx()
                if b in remaining and tuple(sorted((a, b))) not in removed:
                    remaining.remove(b)
                    group.add(b)
                    todo.append(b)
        result.append(group)
    return result


class PartitionRules:
    def __init__(self, config):
        self.config = config
        self.min_ring = int(config["min_macrocycle_atoms"])
        self.long_branch = int(config["long_branch_atoms"])
        self.min_child = int(config["min_child_atoms"])
        if self.min_ring < 3 or self.min_child < 3 or self.long_branch < 2 * self.min_child:
            raise ValueError("Require min_ring>=3, min_child>=3, long_branch>=2*min_child")
        self.patterns = []
        names = set()
        for rule in config.get("smarts", []):
            if rule["name"] in names:
                raise ValueError("Duplicate SMARTS name: " + rule["name"])
            names.add(rule["name"])
            query = Chem.MolFromSmarts(rule["pattern"])
            if query is None:
                raise ValueError("Invalid SMARTS: " + rule["name"])
            maps = {a.GetAtomMapNum(): a.GetIdx() for a in query.GetAtoms() if a.GetAtomMapNum()}
            requested = rule.get("annotate_maps", []) + rule.get("protect_maps", [])
            if not rule.get("annotate_maps") or any(i not in maps for i in requested):
                raise ValueError("SMARTS map indices missing: " + rule["name"])
            self.patterns.append((rule, query, maps))

    def annotations(self, mol):
        hits, protected = [], set()
        for rule, query, maps in self.patterns:
            seen = set()
            for match in mol.GetSubstructMatches(
                query, uniquify=True, useChirality=self.config.get("use_chirality", True),
                maxMatches=100000,
            ):
                selected = tuple(sorted(match[maps[i]] for i in rule["annotate_maps"]))
                protect_atoms = {match[maps[i]] for i in rule.get("protect_maps", [])}
                for bond in query.GetBonds():
                    a, b = match[bond.GetBeginAtomIdx()], match[bond.GetEndAtomIdx()]
                    if a in protect_atoms and b in protect_atoms:
                        protected.add(tuple(sorted((a, b))))
                if selected not in seen:
                    seen.add(selected)
                    hits.append({"rule": rule["name"], "atom_indices": list(selected),
                                 "context_indices": list(match)})
        return hits, protected

    def core(self, mol):
        # Enumerate perceived rings that contain an actual in-ring ester bond.
        # Never silently choose the largest among different eligible rings.
        query = Chem.MolFromSmarts("[CX3](=[OX1])-[OX2]")
        ester_pairs = {tuple(sorted((c, o))) for c, ox, o in mol.GetSubstructMatches(query)
                       if mol.GetBondBetweenAtoms(c, o).IsInRing()}
        candidates = set()
        for ring in mol.GetRingInfo().AtomRings():
            pairs = {tuple(sorted((ring[i], ring[(i + 1) % len(ring)]))) for i in range(len(ring))}
            if len(ring) >= self.min_ring and ester_pairs & pairs:
                candidates.add(frozenset(ring))
        if not candidates:
            raise PartitionError("no_unique_macrolactone_core:no_eligible_perceived_ring")
        if len(candidates) != 1:
            raise PartitionError(f"ambiguous_macrolactone_core:{len(candidates)}_rings")
        ring = set(next(iter(candidates)))
        core = set(ring)
        if self.config.get("protect_core_exocyclic_double_atoms", True):
            for a in ring:
                for bond in mol.GetAtomWithIdx(a).GetBonds():
                    other = bond.GetOtherAtomIdx(a)
                    if bond.GetBondType() == Chem.BondType.DOUBLE and other not in ring:
                        core.add(other)
        return ring, core


def partition_molecule(smiles, rules):
    mol = parse_molecule(smiles)
    ring, core = rules.core(mol)
    annotations, protected = rules.annotations(mol)
    ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=True, includeChirality=True))

    def order(atoms):
        return tuple(sorted(ranks[a] for a in atoms))

    brics = {tuple(sorted(pair)) for pair, labels in BRICS.FindBRICSBonds(mol)}
    nodes, leaves, cuts = [], [], []

    def make_node(atoms, parent_id, branch_id, kind, depth):
        node_id = f"N{len(nodes) + 1:03d}"
        node = {"node_id": node_id, "parent_id": parent_id, "branch_id": branch_id,
                "type": kind, "depth": depth, "atom_indices": sorted(atoms),
                "heavy_atom_count": len(atoms), "children": []}
        nodes.append(node)
        return node

    core_node = make_node(core, None, "CORE", "core", 0)
    core_node["stop_reason"] = "core_preserved"
    leaves.append(core_node)

    def split(node):
        atoms = set(node["atom_indices"])
        eligible = []
        if node["type"] != "bridge" and len(atoms) >= rules.long_branch:
            for a, b in brics - protected:
                if a not in atoms or b not in atoms:
                    continue
                parts = components(mol, atoms, [(a, b)])
                if len(parts) != 2 or min(map(len, parts)) < rules.min_child:
                    continue
                parts.sort(key=order)
                key = (abs(len(parts[0]) - len(parts[1])), tuple(sorted((ranks[a], ranks[b]))))
                eligible.append((key, (a, b), parts))
        if not eligible:
            node["stop_reason"] = ("bridge_preserved" if node["type"] == "bridge" else
                                   "below_long_threshold" if len(atoms) < rules.long_branch else
                                   "no_legal_brics_cut")
            leaves.append(node)
            return
        _, cut, parts = min(eligible, key=lambda entry: entry[0])
        node["cut_bond"] = list(cut)
        cuts.append(list(cut))
        # Both sides recurse; no fragment count truncation.
        for part in parts:
            child = make_node(part, node["node_id"], node["branch_id"], "brics_leaf", node["depth"] + 1)
            node["children"].append(child["node_id"])
            split(child)

    branches = sorted(components(mol, set(range(mol.GetNumAtoms())) - core), key=order)
    for i, atoms in enumerate(branches, 1):
        attachments = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()
                       if ((b.GetBeginAtomIdx() in atoms and b.GetEndAtomIdx() in core) or
                           (b.GetEndAtomIdx() in atoms and b.GetBeginAtomIdx() in core))]
        kind = "bridge" if len(attachments) > 1 else "branch" if attachments else "disconnected_component"
        node = make_node(atoms, None, f"B{i:03d}", kind, 1)
        node["core_attachment_bonds"] = [list(p) for p in attachments]
        if kind == "disconnected_component":
            node["stop_reason"] = "disconnected_component_preserved"
            leaves.append(node)
        else:
            split(node)

    fragments, owner = [], {}
    for i, node in enumerate(leaves, 1):
        fid = f"F{i:03d}"
        for a in node["atom_indices"]:
            owner[a] = fid
        fragments.append({**node, "fragment_id": fid,
                          "fragment_smiles": Chem.MolFragmentToSmiles(mol, atomsToUse=node["atom_indices"],
                                                                       canonical=True, isomericSmiles=True)})
    for hit in annotations:
        hit["fragment_ids"] = sorted({owner[a] for a in hit["atom_indices"]})
        hit["crosses_fragments"] = len(hit["fragment_ids"]) > 1
    for f in fragments:
        f["annotations"] = sorted({h["rule"] for h in annotations if f["fragment_id"] in h["fragment_ids"]})
    connections = []
    cut_set = {tuple(x) for x in cuts}
    for bond in mol.GetBonds():
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if owner[a] != owner[b]:
            connections.append({"atoms": [a, b], "fragments": [owner[a], owner[b]],
                                "bond_type": str(bond.GetBondType()), "bond_stereo": int(bond.GetStereo()),
                                "reason": "brics" if tuple(sorted((a, b))) in cut_set else "core_boundary"})
    result = {"smiles": smiles, "canonical_smiles": Chem.MolToSmiles(mol),
              "atom_order_sha256": atom_order_hash(mol), "atom_count": mol.GetNumAtoms(),
              "macrocycle_atoms": sorted(ring), "core_atoms": sorted(core),
              "fragments": fragments, "nodes": nodes, "connections": connections,
              "annotations": annotations, "protected_bonds": [list(p) for p in sorted(protected)],
              "brics_cuts": cuts}
    validate_partition(result, rules)
    return result


def validate_partition(result, rules=None):
    mol = parse_molecule(result["smiles"])
    if atom_order_hash(mol) != result["atom_order_sha256"] or mol.GetNumAtoms() != result["atom_count"]:
        raise PartitionError("atom_order_mismatch")
    all_atoms = [a for f in result["fragments"] for a in f["atom_indices"]]
    if Counter(all_atoms) != Counter(range(mol.GetNumAtoms())):
        raise PartitionError("partition_must_cover_each_atom_exactly_once")
    ids = [f["fragment_id"] for f in result["fragments"]]
    if len(ids) != len(set(ids)):
        raise PartitionError("duplicate_fragment_id")
    owner = {}
    for f in result["fragments"]:
        atoms = f["atom_indices"]
        if not atoms or len(components(mol, atoms)) != 1:
            raise PartitionError("disconnected_or_empty_fragment")
        if rules and f["type"] == "brics_leaf" and len(atoms) < rules.min_child:
            raise PartitionError("undersized_brics_fragment")
        owner.update({a: f["fragment_id"] for a in atoms})
    expected = {tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))) for b in mol.GetBonds()
                if owner[b.GetBeginAtomIdx()] != owner[b.GetEndAtomIdx()]}
    recorded = {tuple(sorted(c["atoms"])) for c in result["connections"]}
    if expected != recorded or len(recorded) != len(result["connections"]):
        raise PartitionError("connection_reconstruction_mismatch")
    for c in result["connections"]:
        a, b = c["atoms"]
        if c["fragments"] != [owner[a], owner[b]] or c["bond_type"] != str(mol.GetBondBetweenAtoms(a, b).GetBondType()):
            raise PartitionError("invalid_connection_record")
    cuts = {tuple(sorted(p)) for p in result["brics_cuts"]}
    legal = {tuple(sorted(pair)) for pair, labels in BRICS.FindBRICSBonds(mol)}
    if not cuts <= legal or cuts & {tuple(p) for p in result["protected_bonds"]}:
        raise PartitionError("illegal_or_protected_brics_cut")
    return True
