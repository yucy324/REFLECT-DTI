import torch
from torch import nn
from model import DrugTargetPredictor


class ConnectedDrugTargetNN(DrugTargetPredictor):

    def __init__(
        self,
        input_dim=1024,
        hidden_dims=(512, 256, 128),
        dropout_rate=0.2,
        projection_dim=128,
        relation_temperature=0.07,
    ):
        super().__init__(
            input_dim=input_dim,
            hidden_dims=hidden_dims,
            dropout_rate=dropout_rate,
            projection_dim=projection_dim,
            relation_temperature=relation_temperature,
        )
        self.relation_head = nn.Sequential(
            nn.LayerNorm(2 * projection_dim),
            nn.Linear(2 * projection_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, 2),
        )
        nn.init.zeros_(self.relation_head[-1].weight)
        nn.init.zeros_(self.relation_head[-1].bias)

    def forward(self, x):
        outputs = super().forward(x)
        drug, protein = outputs["drug_embed"], outputs["protein_embed"]
        pair_features = torch.cat((drug * protein, (drug - protein).abs()), dim=1)
        outputs["logits"] = outputs["logits"] + self.relation_head(pair_features)
        return outputs
