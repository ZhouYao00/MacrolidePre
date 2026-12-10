"""Output formats and SVG depiction; chemical decisions stay in partition.py."""
import colorsys
import csv
import json
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D


def write_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def write_csv(path, rows, empty_columns=()):
    fields = list(dict.fromkeys(k for row in rows for k in row)) or list(empty_columns)
    with Path(path).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
                             for k, v in row.items()})


def write_partitions(out, records):
    with (out / "partitions.jsonl").open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    fragments, connections, statuses = [], [], []
    for record in records:
        identity = {key: record[key] for key in ("input_index", "name", "smiles")}
        statuses.append({**identity, "partition_status": record["status"], "error": record.get("error", ""),
                         "fragment_count": len(record.get("partition", {}).get("fragments", []))})
        if record["status"] == "ok":
            fragments.extend({**identity, **f} for f in record["partition"]["fragments"])
            connections.extend({**identity, **c} for c in record["partition"]["connections"])
    write_csv(out / "fragments.csv", fragments, ["input_index", "name", "fragment_id", "atom_indices"])
    write_csv(out / "fragment_connections.csv", connections, ["input_index", "atoms", "fragments", "bond_type"])
    write_csv(out / "molecule_status.csv", statuses, ["input_index", "name", "partition_status", "error"])


def draw_partition(out, record, contributions=None):
    # Separate 2D depiction molecule, never used for SCAGE features or prediction.
    mol = Chem.MolFromSmiles(record["smiles"])
    rdDepictor.Compute2DCoords(mol)
    fragments = record["partition"]["fragments"]
    atom_colors, owner = {}, {}
    for i, fragment in enumerate(fragments):
        fid = fragment["fragment_id"]
        if contributions is None:
            color = colorsys.hsv_to_rgb((i * 0.61803398875) % 1, 0.35, 0.98)
            note = fid
        else:
            value = contributions[fid]
            # Fixed [-1,1] probability-difference scale across molecules.
            amount = min(1.0, abs(value))
            color = (1.0, 1 - amount, 1 - amount) if value >= 0 else (1 - amount, 1 - amount, 1.0)
            note = f"{fid}:{value:+.3f}"
        for a in fragment["atom_indices"]:
            atom_colors[a] = color
            owner[a] = fid
        mol.GetAtomWithIdx(min(fragment["atom_indices"])).SetProp("atomNote", note)
    bonds, bond_colors = [], {}
    for bond in mol.GetBonds():
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if owner[a] == owner[b]:
            bonds.append(bond.GetIdx())
            bond_colors[bond.GetIdx()] = atom_colors[a]
    drawer = rdMolDraw2D.MolDraw2DSVG(1400, 1000)
    drawer.drawOptions().addAtomIndices = True
    legend = ("Full disjoint partition; labels=fragment IDs; numbers=0-based atom indices" if contributions is None
              else "Delta probability: full - masked; red positive / blue negative; fixed scale [-1,1]; NOT additive")
    rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol, legend=legend, highlightAtoms=list(atom_colors),
                                     highlightAtomColors=atom_colors, highlightBonds=bonds,
                                     highlightBondColors=bond_colors)
    drawer.FinishDrawing()
    suffix = "partition" if contributions is None else "contribution"
    path = out / "figures" / f"{record['input_index']:06d}_{suffix}.svg"
    path.parent.mkdir(exist_ok=True)
    path.write_text(drawer.GetDrawingText(), encoding="utf-8")
    return path
