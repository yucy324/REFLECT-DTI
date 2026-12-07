import copy
import numpy as np
import torch
from torch.nn import functional as F
from gnn_support import metrics
from dual_replay import DualReplayQueue
from relations import (
    TrainRelationLedger,
    SupportCurriculum,
    symmetric_multi_positive_loss,
    detached_relation_residual,
)


def batch_ranges(n, batch):
    ends = list(range(batch, n, batch)) + [n]
    if len(ends) > 1 and n - ends[-2] == 1:
        ends.pop(-2)
    start = 0
    for end in ends:
        yield start, end
        start = end


def train_model(net, train, valid, cfg, schedule):
    _, drug = np.unique(train.smiles_strings, return_inverse=True)
    _, protein = np.unique(train.sequence_strings, return_inverse=True)
    labels = train.labels.numpy()
    ledger = TrainRelationLedger(drug, protein, labels)
    sampler = SupportCurriculum(
        drug, protein, labels, floor_fraction=cfg.get("floor_fraction", 0.5)
    )
    queue = DualReplayQueue(ledger, capacity=128)
    optimizer = torch.optim.Adam(
        net.parameters(), lr=cfg["learning_rate"], weight_decay=cfg.get("weight_decay", 0.0)
    )
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cfg["epochs"], eta_min=cfg["learning_rate"] * 0.01
        )
        if cfg.get("cosine_lr", False)
        else None
    )
    best_auc, best_epoch, best_state = -float("inf"), 0, None
    history = []
    batch = cfg["batch_size"]
    device = next(net.parameters()).device
    train_features = train.features.to(device)
    train_labels = train.labels.to(device)
    for epoch in range(cfg["epochs"]):
        count = max(2, int(round(schedule[epoch] * len(train))))
        selected, _, weights = sampler.sample_epoch(sample_count=count)
        selected_gpu = torch.as_tensor(selected, dtype=torch.long, device=device)
        weights_gpu = torch.as_tensor(weights, dtype=train_features.dtype, device=device)
        losses = []
        net.train()
        for start, end in batch_ranges(count, batch):
            idx = selected[start:end]
            gpu_idx = selected_gpu[start : start + len(idx)]
            x, y = train_features[gpu_idx], train_labels[gpu_idx]
            out = net(x, net.train_pairs[gpu_idx])
            per_row = F.cross_entropy(out["logits"], y, reduction="none")
            smoothed_per_row = F.cross_entropy(
                out["logits"], y, reduction="none", label_smoothing=0.05
            )
            ce = (smoothed_per_row * weights_gpu[start : start + len(idx)]).mean()
            replay = queue.sample(cfg.get("replay_count", 32), idx)
            all_idx = np.concatenate([idx, replay])
            if len(replay):
                replay_gpu = torch.as_tensor(replay, dtype=torch.long, device=device)
                rx = train_features[replay_gpu]
                replay_out = dict(
                    drug_embed=net.drug_projector(rx[:, : net.feature_dim]),
                    protein_embed=net.protein_projector(rx[:, net.feature_dim :]),
                )
                de = torch.cat([out["drug_embed"], replay_out["drug_embed"]])
                pe = torch.cat([out["protein_embed"], replay_out["protein_embed"]])
                sim = net.logit_scale.exp() * (de @ pe.T)
            else:
                sim = out["similarity"]
            pos, neg, _ = ledger.masks(drug[all_idx], protein[all_idx], device=device)
            cl = symmetric_multi_positive_loss(
                sim, pos, neg, drug_ids=drug[all_idx], protein_ids=protein[all_idx]
            )
            loss = ce + cfg["relation_loss_weight"] * cl
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            relation_residual = detached_relation_residual(
                sim, pos, neg, drug[all_idx], protein[all_idx]
            )[: len(idx)]
            feedback = (
                per_row.detach()
                + cfg.get("feedback_weight", cfg["relation_loss_weight"]) * relation_residual
            )
            probability = out["logits"].detach().softmax(1)[:, 1]
            packed = (
                torch.cat(
                    (
                        feedback,
                        probability,
                        loss.detach().reshape(1),
                    )
                )
                .cpu()
                .numpy()
            )
            size = len(idx)
            sampler.update(idx, packed[:size], packed[size : 2 * size])
            queue.push(idx)
            losses.append(float(packed[-1]))
        scores = metrics(net, valid, batch)
        train_loss = float(np.mean(losses))
        if not np.isfinite(train_loss):
            raise ValueError(f"Nonfinite training loss at epoch {epoch + 1}")
        history.append(dict(epoch=epoch + 1, loss=train_loss, validation=scores))
        if scheduler is not None:
            scheduler.step()
        print(
            f"Epoch {epoch + 1}/{cfg['epochs']} | loss {train_loss:.4f} "
            f"| val AUROC {scores['auc']:.4f} | AP {scores['aupr']:.4f} | F1 {scores['f1']:.4f}",
            flush=True,
        )
        if scores["auc"] > best_auc:
            best_auc, best_epoch = scores["auc"], epoch + 1
            best_state = copy.deepcopy(net.state_dict())
    net.load_state_dict(best_state)
    return (best_state, best_epoch, history)
