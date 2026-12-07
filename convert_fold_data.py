import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

from rdkit import Chem


def convert(source, output):
    output.mkdir(parents=True, exist_ok=False)
    groups = defaultdict(list)
    for sp in ["train", "valid", "test"]:
        with (source / (sp + ".csv")).open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        for i, r in enumerate(rows):
            mol = Chem.MolFromSmiles(r["SMILES"])
            if mol is None:
                raise ValueError("Invalid SMILES in the source CSV")
            key = (
                Chem.MolToSmiles(mol, isomericSmiles=True),
                "".join(r["Target Sequence"].split()).upper(),
            )
            groups[key].append((int(r["Label"]), sp, i))
    conflicts = {k: v for k, v in groups.items() if len({x[0] for x in v}) > 1}
    by_label = {
        y: sorted(k for k, v in groups.items() if k not in conflicts and v[0][0] == y)
        for y in [0, 1]
    }
    splits = {s: [] for s in ["train", "valid", "test"]}
    rng = random.Random(42)
    for y, keys in by_label.items():
        rng.shuffle(keys)
        n = len(keys)
        a = int(0.7 * n)
        b = a + int(0.1 * n)
        for sp, kk in [("train", keys[:a]), ("valid", keys[a:b]), ("test", keys[b:])]:
            splits[sp].extend((s, p, y) for s, p in kk)
    for sp, rows in splits.items():
        rng.shuffle(rows)
        d = output / sp
        d.mkdir()
        for name, header, values in [
            (
                "samples",
                ["smiles", "sequence", "interactions"],
                ((i, i, y) for i, (s, p, y) in enumerate(rows)),
            ),
            ("smiles", ["index", "smiles"], ((i, s) for i, (s, p, y) in enumerate(rows))),
            ("sequence", ["index", "sequence"], ((i, p) for i, (s, p, y) in enumerate(rows))),
        ]:
            with (d / (name + ".csv")).open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(header)
                w.writerows(values)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Convert a raw dataset fold to intermediate REFLECT-DTI CSVs."
    )
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    convert(args.source, args.output)
