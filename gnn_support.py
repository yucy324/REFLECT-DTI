import numpy as np
import torch
from torch import nn
import evaluation as core


def build_graph(train, query):
    dnames, first_d, d = np.unique(train.smiles_strings, return_index=True, return_inverse=True)
    pnames, first_p, p = np.unique(train.sequence_strings, return_index=True, return_inverse=True)
    dm, pm = dict(zip(dnames, range(len(dnames)))), dict(zip(pnames, range(len(pnames))))
    query_drugs = np.array([dm.get(x, -1) for x in query.smiles_strings])
    query_proteins = np.array([pm.get(x, -1) for x in query.sequence_strings])
    pairs = np.stack((d, p), 1)
    positive = np.unique(pairs[train.labels.numpy() == 1], axis=0)
    half = train.features.shape[1] // 2
    nf_d, nf_p = train.features[first_d, :half], train.features[first_p, half:]
    query_pairs = np.stack((query_drugs, query_proteins), 1)
    graph = dict(
        node_drug=nf_d,
        node_protein=nf_p,
        edge_drug=torch.tensor(positive[:, 0]),
        edge_protein=torch.tensor(positive[:, 1]),
    )
    return (graph, torch.tensor(pairs), torch.tensor(query_pairs))


def metrics(net, dataset, batch):
    net.eval()

    class Adapter(nn.Module):

        def __init__(self):
            super().__init__()
            self.inner = net
            self.cursor = 0

        def forward(self, x):
            start = self.cursor
            self.cursor += len(x)
            return self.inner(x, net.query_pairs[start : self.cursor], views=views)

    with torch.no_grad():
        views = net.views(net.query_pairs, net.eval_edge_keep)
        adapter = Adapter()
        result = core.metrics(adapter, dataset, batch)
    return result
