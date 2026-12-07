from collections import Counter, deque
import numpy as np


class DualReplayQueue:

    def __init__(self, ledger, capacity=128):
        self.ledger = ledger
        self.rows = {0: deque(maxlen=capacity), 1: deque(maxlen=capacity)}
        self.rng = np.random.default_rng()
        for i, (d, p) in enumerate(zip(ledger.drugs, ledger.proteins)):
            label = ledger.relations[d, p]
            if label in self.rows and len(self.rows[label]) < capacity:
                self.rows[label].append(i)

    def push(self, train_row_indices):
        for i in train_row_indices:
            d, p = self.ledger.drugs[i], self.ledger.proteins[i]
            label = self.ledger.relations[d, p]
            if label not in self.rows:
                continue
            rows = self.rows[label]
            if int(i) in rows:
                rows.remove(int(i))
            rows.append(int(i))

    def sample(self, count, batch_indices):
        indices = batch_indices
        labels = {
            self.ledger.relations[self.ledger.drugs[i], self.ledger.proteins[i]] for i in indices
        }
        if 1 in labels and 0 not in labels:
            label = 0
        elif 0 in labels and 1 not in labels:
            label = 1
        else:
            label = int(self.rng.random() < 0.5)
        candidates = list(self.rows[label])
        selected, drugs, proteins = [], Counter(), Counter()
        while candidates and len(selected) < count:
            i = min(
                candidates,
                key=lambda j: drugs[self.ledger.drugs[j]] + proteins[self.ledger.proteins[j]],
            )
            selected.append(i)
            drugs[self.ledger.drugs[i]] += 1
            proteins[self.ledger.proteins[i]] += 1
            candidates.remove(i)
        return np.asarray(selected, dtype=np.int64)
