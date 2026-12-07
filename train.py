import argparse
import json
from pathlib import Path

import torch

from evaluation import apply_train_statistics
from training import train_model
from gnn_model import TwoViewGNN
from gnn_support import build_graph, metrics

CONFIGS = Path(__file__).with_name("configs.json")
ESM_MODEL = "esm2_t12_35M_UR50D"


def dataset_config(name):
    cfg = json.loads(CONFIGS.read_text(encoding="utf-8"))[name]
    cfg.update(
        dataset=name,
        epochs=200,
        batch_size=128,
        hidden_dims=[512, 256, 128],
        projection_dim=128,
        relation_loss_weight=0.5,
        relation_temperature=0.07,
        floor_fraction=0.5,
        label_smoothing=0.05,
        graph_hidden=128,
        dropedge=0.1,
        esm_model=ESM_MODEL,
    )
    return cfg


def save_json(path, value):
    with path.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def load_split(root, split, device, feature_cache):
    from data import DrugTargetDataset

    return DrugTargetDataset(
        str(root),
        split=split,
        feature_device=str(device),
        feature_cache=feature_cache,
    )


def create_model(graph, train_pairs, query_pairs, cfg, dim, device):
    net = TwoViewGNN(
        graph,
        hidden=cfg["graph_hidden"],
        dropedge=cfg["dropedge"],
        input_dim=dim,
        hidden_dims=cfg["hidden_dims"],
        dropout_rate=cfg["dropout"],
        projection_dim=cfg["projection_dim"],
        relation_temperature=cfg["relation_temperature"],
    ).to(device)
    net.train_pairs = train_pairs.to(device)
    net.query_pairs = query_pairs.to(device)
    return net


def pairs(ds):
    return set(zip(ds.smiles_strings, ds.sequence_strings))


def evaluate_test(net, train, valid, test, stats, cfg, device):
    if pairs(train) & pairs(test) or pairs(valid) & pairs(test):
        raise ValueError("Test pairs overlap a development split")
    test.features = apply_train_statistics(test.features, stats)
    _, _, qp = build_graph(train, test)
    net.query_pairs = qp.to(device)
    scores = metrics(net, test, cfg["batch_size"])
    return {**scores, "rows": len(test)}


def execute(a):
    a.output.mkdir(parents=True, exist_ok=False)
    cfg = dataset_config(a.dataset)
    device = torch.device(a.device)
    feature_device = torch.device(a.feature_device or a.device)
    if a.weights_cache is not None:
        torch.hub.set_dir(str(a.weights_cache))
    train = load_split(a.data_root, "train", feature_device, a.feature_cache)
    valid = load_split(a.data_root, "valid", feature_device, a.feature_cache)
    stats = train.features.mean(0), train.features.std(0, unbiased=False)
    train.features = apply_train_statistics(train.features, stats)
    valid.features = apply_train_statistics(valid.features, stats)
    train_pairs_set = pairs(train)
    if len(train_pairs_set) != len(train) or train_pairs_set & pairs(valid):
        raise ValueError("Repeated training pairs or train/validation overlap")
    graph, train_pairs, valid_pairs = build_graph(train, valid)
    net = create_model(graph, train_pairs, valid_pairs, cfg, train.features.shape[1], device)
    later_rows = max(2, len(train) // 2)
    schedule = [1.0] * 5 + [later_rows / len(train)] * (cfg["epochs"] - 5)
    save_json(a.output / "config.json", cfg)
    state, epoch, history = train_model(net, train, valid, cfg, schedule)
    torch.save(
        dict(model_state_dict=state, best_epoch=epoch, mean=stats[0], std=stats[1], config=cfg),
        a.output / "best_val.pt",
    )
    val = metrics(net, valid, cfg["batch_size"])
    save_json(a.output / "history.json", history)
    save_json(a.output / "validation.json", dict(**val, best_epoch=epoch))
    test = load_split(a.data_root, "test", feature_device, a.feature_cache)
    scores = evaluate_test(net, train, valid, test, stats, cfg, device)
    save_json(a.output / "test.json", dict(**scores, dataset=cfg["dataset"], best_epoch=epoch))
    print(json.dumps(scores, allow_nan=False))


def main():
    p = argparse.ArgumentParser(
        description="Train REFLECT-DTI and evaluate its validation-selected model on the test set."
    )
    p.add_argument(
        "--dataset", required=True, choices=tuple(json.loads(CONFIGS.read_text(encoding="utf-8")))
    )
    p.add_argument(
        "--data-root",
        type=Path,
        required=True,
        help="Path to the dataset directory containing train, valid and test",
    )
    p.add_argument(
        "--feature-cache", type=Path, required=True, help="Path to a writable ESM-2 feature cache"
    )
    p.add_argument(
        "--weights-cache",
        type=Path,
        help="Path to a PyTorch Hub directory; put existing weights in its checkpoints folder",
    )
    p.add_argument("--output", type=Path, required=True, help="Path to a new run directory")
    p.add_argument("--device", default="cpu")
    p.add_argument("--feature-device", help="Device for ESM-2; defaults to --device")
    a = p.parse_args()
    execute(a)


if __name__ == "__main__":
    main()
