import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from rdkit import Chem
from sklearn.model_selection import train_test_split

from convert_fold_data import convert

SPLITS = ("train", "valid", "test")
SEED = 20261112
CONFIGS = Path(__file__).with_name("configs.json")


def load(dataset, source):
    records, original_sets = {}, {}
    canonical_cache = {}
    shared_tables = all((source / name).is_file() for name in ("smiles.csv", "sequence.csv"))
    for split in SPLITS:
        base = source / split
        entity_dir = source if shared_tables else base
        with (entity_dir / "smiles.csv").open(newline="") as f:
            drugs = [x["smiles"] for x in csv.DictReader(f)]
        with (entity_dir / "sequence.csv").open(newline="") as f:
            proteins = [x["sequence"] for x in csv.DictReader(f)]
        with (base / "samples.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        original_sets[split] = set()
        for rownum, row in enumerate(rows, start=1):
            di, pi, label = int(row["smiles"]), int(row["sequence"]), int(row["interactions"])
            if not (0 <= di < len(drugs) and 0 <= pi < len(proteins)) or label not in [0, 1]:
                raise ValueError(f"Invalid index/label: {dataset}/{split}/{rownum}")
            raw_d, raw_p = drugs[di], proteins[pi]
            if raw_d not in canonical_cache:
                mol = Chem.MolFromSmiles(raw_d.strip())
                if mol is None:
                    raise ValueError(f"Invalid SMILES: {dataset}/{split}/{rownum}")
                canonical_cache[raw_d] = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
            drug = canonical_cache[raw_d]
            protein = "".join(raw_p.split()).upper()
            if not drug or not protein:
                raise ValueError(f"Empty normalized identity: {dataset}/{split}/{rownum}")
            key = (drug, protein)
            if records.setdefault(key, label) != label:
                raise ValueError(f"Conflicting labels: {dataset}/{split}/{rownum}")
            original_sets[split].add(key)
    return records, original_sets


def divide(keys, records, fraction):
    keys = sorted(keys)
    a, b = train_test_split(
        np.arange(len(keys)),
        test_size=fraction,
        random_state=SEED,
        shuffle=True,
        stratify=[records[k] for k in keys],
    )
    return (sorted((keys[i] for i in a)), sorted((keys[i] for i in b)))


def make_split(dataset, records, original_sets):
    if dataset == "bindingdb":
        pool, test = divide(records, records, 0.2)
        train, valid = divide(pool, records, 0.125)
        strategy = "global canonical unique pairs, stratified 70/10/20"
    else:
        test = sorted(original_sets["test"])
        pool = sorted((original_sets["train"] | original_sets["valid"]) - set(test))
        ratio = 8 if dataset == "human" else 7
        train, valid = divide(pool, records, 1 / (ratio + 1))
        strategy = f"test-priority; remaining unique pairs stratified train:valid={ratio}:1"
    return dict(train=train, valid=valid, test=test), strategy


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def write_dataset(dataset, source, output):
    output.mkdir(parents=True, exist_ok=False)
    records, original = load(dataset, source)
    groups, strategy = make_split(dataset, records, original)
    drugs = sorted({d for d, _ in records})
    proteins = sorted({p for _, p in records})
    di = {d: i for i, d in enumerate(drugs)}
    pi = {p: i for i, p in enumerate(proteins)}
    write_csv(output / "smiles.csv", ["index", "smiles"], enumerate(drugs))
    write_csv(output / "sequence.csv", ["index", "sequence"], enumerate(proteins))
    for split, pairs in groups.items():
        folder = output / split
        folder.mkdir()
        write_csv(
            folder / "samples.csv",
            ["smiles", "sequence", "interactions"],
            ((di[d], pi[p], records[d, p]) for d, p in pairs),
        )
    print(json.dumps({"strategy": strategy, "rows": {s: len(v) for s, v in groups.items()}}))


def main():
    datasets = tuple(json.loads(CONFIGS.read_text(encoding="utf-8")))
    parser = argparse.ArgumentParser(description="Prepare the downloaded REFLECT-DTI data.")
    parser.add_argument("--dataset", choices=datasets, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="Default: data/<dataset>")
    args = parser.parse_args()
    output = args.output if args.output is not None else Path("data") / args.dataset
    if args.dataset in {"davis", "drugbank"} and (args.source / "train.csv").is_file():
        with TemporaryDirectory(prefix="reflect-dti-") as tmp:
            intermediate = Path(tmp) / "converted"
            convert(args.source, intermediate)
            write_dataset(args.dataset, intermediate, output)
    else:
        write_dataset(args.dataset, args.source, output)


if __name__ == "__main__":
    main()
