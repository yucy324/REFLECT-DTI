import numpy as np
import torch


class TrainRelationLedger:

    def __init__(self, drug_ids, protein_ids, labels):
        self.drugs = np.asarray(drug_ids)
        self.proteins = np.asarray(protein_ids)
        self.labels = np.asarray(labels, dtype=float)
        self.relations = {}
        for d, p, y in zip(self.drugs, self.proteins, self.labels):
            key = (d, p)
            old = self.relations.get(key, int(y))
            self.relations[key] = int(y) if old == y else -1

        self.drug_index = {}
        self.protein_index = {}
        for drug, protein in self.relations:
            if drug not in self.drug_index:
                self.drug_index[drug] = len(self.drug_index)
            if protein not in self.protein_index:
                self.protein_index[protein] = len(self.protein_index)
        self.protein_count = len(self.protein_index)
        keys = np.fromiter(
            (
                self.drug_index[d] * self.protein_count + self.protein_index[p]
                for d, p in self.relations
            ),
            dtype=np.int64,
            count=len(self.relations),
        )
        values = np.fromiter(self.relations.values(), dtype=np.int8, count=len(self.relations))
        order = np.argsort(keys)
        self.pair_keys = keys[order]
        self.pair_values = values[order]

    def masks(self, batch_drugs, batch_proteins, device=None):
        shape = (len(batch_drugs), len(batch_proteins))
        known = np.full(shape, -1, dtype=np.int8)
        if self.pair_keys.size and shape[0] and shape[1]:
            drugs = np.fromiter(
                (self.drug_index.get(d, -1) for d in batch_drugs), dtype=np.int64, count=shape[0]
            )
            proteins = np.fromiter(
                (self.protein_index.get(p, -1) for p in batch_proteins),
                dtype=np.int64,
                count=shape[1],
            )
            queries = drugs[:, None] * self.protein_count + proteins[None, :]
            positions = np.searchsorted(self.pair_keys, queries)
            valid = (
                (drugs[:, None] >= 0) & (proteins[None, :] >= 0) & (positions < len(self.pair_keys))
            )
            rows, cols = np.nonzero(valid)
            locations = positions[rows, cols]
            matched = self.pair_keys[locations] == queries[rows, cols]
            known[rows[matched], cols[matched]] = self.pair_values[locations[matched]]
        known = torch.as_tensor(known, device=device)
        return (known == 1, known == 0, known == -1)


def symmetric_multi_positive_loss(logits, positive, negative, drug_ids=None, protein_ids=None):
    for axis, ids in enumerate((drug_ids, protein_ids)):
        if ids is None:
            continue
        seen = set()
        keep = []
        for i, value in enumerate(ids):
            if value not in seen:
                seen.add(value)
                keep.append(i)
        index = torch.as_tensor(keep, device=logits.device, dtype=torch.long)
        logits = logits.index_select(axis, index)
        positive = positive.index_select(axis, index)
        negative = negative.index_select(axis, index)

    def directional(z, pos, neg):
        valid = pos.any(dim=1) & neg.any(dim=1)
        if not valid.any():
            return z.sum() * 0.0
        z, pos, neg = z[valid], pos[valid], neg[valid]
        denominator = torch.logsumexp(z.masked_fill(~(pos | neg), -torch.inf), dim=1)
        positive_mean = z.masked_fill(~pos, 0).sum(dim=1) / pos.sum(dim=1)
        return (denominator - positive_mean).mean()

    return 0.5 * (
        directional(logits, positive, negative) + directional(logits.T, positive.T, negative.T)
    )


def pseudo_cold_support(drugs, proteins, rng, folds=5):
    scores = np.zeros((2, len(drugs)), dtype=float)
    for axis, (entities, other) in enumerate(((drugs, proteins), (proteins, drugs))):
        unique = list(dict.fromkeys(entities))
        order = rng.permutation(len(unique))
        assignment = {unique[j]: k % folds for k, j in enumerate(order)}
        row_fold = np.array([assignment[v] for v in entities])
        for fold in range(folds):
            neighbors = {}
            for entity, counterpart, f in zip(entities, other, row_fold):
                if f != fold:
                    neighbors.setdefault(counterpart, set()).add(entity)
            held = np.flatnonzero(row_fold == fold)
            scores[axis, held] = [np.log1p(len(neighbors.get(other[i], ()))) for i in held]
    return scores.mean(axis=0)


class SupportCurriculum:

    def __init__(self, drug_ids, protein_ids, labels, folds=5, floor_fraction=0.5):
        self.ledger = TrainRelationLedger(drug_ids, protein_ids, labels)
        self.n = len(self.ledger.labels)
        self.floor_fraction = floor_fraction
        self.rng = np.random.default_rng()
        self.support = pseudo_cold_support(self.ledger.drugs, self.ledger.proteins, self.rng, folds)
        cuts = np.quantile(self.support, [1 / 3, 2 / 3])
        self.support_groups = np.searchsorted(cuts, self.support, side="left")
        self.strata = self.ledger.labels.astype(int) * 3 + self.support_groups
        self.groups = [np.flatnonzero(self.strata == s) for s in np.unique(self.strata)]
        self.loss_ema = np.zeros(self.n)
        self.confidence_ema = np.full(self.n, 0.5)
        self.instability_ema = np.zeros(self.n)
        self.seen = np.zeros(self.n, dtype=bool)
        self.consistent = np.array(
            [
                self.ledger.relations[d, p] != -1
                for d, p in zip(self.ledger.drugs, self.ledger.proteins)
            ]
        )
        self.quota = None

    def update(self, indices, losses, positive_probabilities, decay=0.9):
        indices = np.asarray(indices, dtype=int)
        losses, probs = np.asarray(losses, dtype=float), np.asarray(
            positive_probabilities, dtype=float
        )
        for i in np.unique(indices):
            mask = indices == i
            loss = losses[mask].mean()
            confidence = probs[mask].mean() if self.ledger.labels[i] else 1 - probs[mask].mean()
            if self.seen[i]:
                delta = abs(loss - self.loss_ema[i]) + abs(confidence - self.confidence_ema[i])
                self.instability_ema[i] = decay * self.instability_ema[i] + (1 - decay) * delta
                self.loss_ema[i] = decay * self.loss_ema[i] + (1 - decay) * loss
                self.confidence_ema[i] = decay * self.confidence_ema[i] + (1 - decay) * confidence
            else:
                self.loss_ema[i], self.confidence_ema[i] = loss, confidence
                self.seen[i] = True

    def sample_epoch(self, sample_count=None):
        rng = self.rng
        eligible = self.consistent & self.seen & (self.confidence_ema >= 0.5)
        priority = 1 + np.where(eligible, self.instability_ema, 0)
        k = len(self.groups)
        m = self.n if sample_count is None else int(sample_count)
        minimum = max(1, int(m * self.floor_fraction / k))
        quota = np.full(k, minimum, dtype=int)
        remaining = m - quota.sum()
        mass = np.array([priority[g].sum() for g in self.groups])
        allocation = remaining * mass / mass.sum()
        quota += np.floor(allocation).astype(int)
        order = np.argsort(-(allocation - np.floor(allocation)), kind="stable")
        quota[order[: m - quota.sum()]] += 1
        self.quota = {int(self.strata[g[0]]): int(q) for g, q in zip(self.groups, quota)}
        draws, probabilities = [], np.zeros(self.n)
        for g, q in zip(self.groups, quota):
            p = priority[g] / priority[g].sum()
            probabilities[g] = q / m * p
            draws.extend(rng.choice(g, size=q, replace=True, p=p))
        indices = np.asarray(draws, dtype=np.int64)
        rng.shuffle(indices)
        q = probabilities[indices]
        weights = np.minimum(1 / (self.n * q), 5.0)
        return (indices, q, weights)


@torch.no_grad()
def detached_relation_residual(logits, positive, negative, drug_ids, protein_ids):
    maps = []
    z, pos, neg = logits.detach(), positive, negative
    for axis, ids in enumerate((drug_ids, protein_ids)):
        unique, first, inverse = {}, [], []
        for i, value in enumerate(ids):
            if value not in unique:
                unique[value] = len(first)
                first.append(i)
            inverse.append(unique[value])
        index = torch.as_tensor(first, dtype=torch.long, device=z.device)
        maps.append(torch.as_tensor(inverse, dtype=torch.long, device=z.device))
        z, pos, neg = (t.index_select(axis, index) for t in (z, pos, neg))

    def directional(scores, p, n):
        valid = p.any(dim=1) & n.any(dim=1)
        residual = scores.new_zeros(scores.shape[0])
        if valid.any():
            scores, p, n = scores[valid], p[valid], n[valid]
            denominator = torch.logsumexp(scores.masked_fill(~(p | n), -torch.inf), dim=1)
            positive_mean = scores.masked_fill(~p, 0).sum(dim=1) / p.sum(dim=1)
            residual[valid] = denominator - positive_mean
        return residual

    row = directional(z, pos, neg)
    column = directional(z.T, pos.T, neg.T)
    return 0.5 * (row[maps[0]] + column[maps[1]])
