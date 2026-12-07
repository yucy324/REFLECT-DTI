import torch
from torch import nn
from connected_model import ConnectedDrugTargetNN


class TwoViewGNN(ConnectedDrugTargetNN):

    def __init__(self, graph, hidden=128, dropedge=0.1, **kwargs):
        super().__init__(**kwargs)
        self.dropedge = dropedge
        for name, value in graph.items():
            self.register_buffer(name, value)
        self.drug_input = nn.Linear(self.feature_dim, hidden)
        self.protein_input = nn.Linear(self.feature_dim, hidden)
        self.drug_self = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(2)])
        self.protein_self = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(2)])
        self.drug_message = nn.ModuleList([nn.Linear(hidden, hidden, bias=False) for _ in range(2)])
        self.protein_message = nn.ModuleList(
            [nn.Linear(hidden, hidden, bias=False) for _ in range(2)]
        )
        self.graph_head = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1)
        )
        nn.init.zeros_(self.graph_head[-1].weight)
        nn.init.zeros_(self.graph_head[-1].bias)
        self.register_buffer("eval_edge_keep", self.draw_edge_views())

    def edge_mask(self, query):
        code = self.edge_drug * self.node_protein.shape[0] + self.edge_protein
        valid = (query >= 0).all(1)
        qcode = query[valid, 0] * self.node_protein.shape[0] + query[valid, 1]
        return ~torch.isin(code, qcode)

    def draw_edge_views(self):
        return (
            torch.rand((2, self.edge_drug.numel()), device=self.edge_drug.device) >= self.dropedge
        )

    def views(self, query, edge_keep):
        allowed = self.edge_mask(query)
        views = []
        for sampled_keep in edge_keep:
            keep = allowed & sampled_keep
            ed, ep = self.edge_drug[keep], self.edge_protein[keep]
            dd = torch.bincount(ed, minlength=len(self.node_drug)).to(self.node_drug.dtype)
            pd = torch.bincount(ep, minlength=len(self.node_protein)).to(self.node_protein.dtype)
            d, p = (
                self.drug_input(self.node_drug).relu(),
                self.protein_input(self.node_protein).relu(),
            )
            for layer in range(2):
                dm, pm = torch.zeros_like(d), torch.zeros_like(p)
                dm.index_add_(0, ed, p[ep])
                pm.index_add_(0, ep, d[ed])
                nd = (
                    self.drug_self[layer](d)
                    + self.drug_message[layer](dm / dd.clamp_min(1)[:, None])
                ).relu()
                next_protein = (
                    self.protein_self[layer](p)
                    + self.protein_message[layer](pm / pd.clamp_min(1)[:, None])
                ).relu()
                d, p = nd, next_protein
            views.append((d, p, dd, pd))
        return views

    def forward(self, x, pair_ids, views=None):
        out = super().forward(x)
        if views is None:
            views = self.views(pair_ids, self.draw_edge_views())
        known = (pair_ids >= 0).all(1)
        di, pi = pair_ids[:, 0].clamp_min(0), pair_ids[:, 1].clamp_min(0)
        corrections, support = [], []
        for d, p, dd, pd in views:
            pair = torch.cat((d[di] * p[pi], (d[di] - p[pi]).abs()), 1)
            corrections.append(self.graph_head(pair).squeeze(1))
            support.append(torch.minimum(dd[di], pd[pi]) * known)
        correction = (corrections[0] + corrections[1]) * 0.5
        supported = (support[0] > 0) & (support[1] > 0)
        correction = supported.to(x.dtype) * correction
        out["logits"] = out["logits"] + torch.stack((-correction * 0.5, correction * 0.5), 1)
        return out
