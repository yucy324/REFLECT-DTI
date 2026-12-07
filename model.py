import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class ModalityProjector(nn.Module):

    def __init__(self, input_dim, projection_dim):
        super().__init__()
        self.projector = nn.Sequential(
            nn.Linear(input_dim, projection_dim * 2),
            nn.BatchNorm1d(projection_dim * 2),
            nn.ReLU(),
            nn.Linear(projection_dim * 2, projection_dim),
        )

    def forward(self, x):
        projected = self.projector(x)
        return F.normalize(projected, dim=1)


class DrugTargetPredictor(nn.Module):

    def __init__(
        self,
        input_dim=1024,
        hidden_dims=(512, 256, 128),
        dropout_rate=0.2,
        projection_dim=128,
        relation_temperature=0.07,
    ):
        super(DrugTargetPredictor, self).__init__()
        self.input_dim = input_dim
        self.feature_dim = input_dim // 2
        self.drug_projector = ModalityProjector(self.feature_dim, projection_dim)
        self.protein_projector = ModalityProjector(self.feature_dim, projection_dim)
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / relation_temperature))
        layers = []
        layers.append(nn.Linear(input_dim, hidden_dims[0]))
        layers.append(nn.BatchNorm1d(hidden_dims[0]))
        layers.append(nn.ReLU())
        layers.append(nn.Dropout(dropout_rate))
        for i in range(len(hidden_dims) - 1):
            layers.append(nn.Linear(hidden_dims[i], hidden_dims[i + 1]))
            layers.append(nn.BatchNorm1d(hidden_dims[i + 1]))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
        layers.append(nn.Linear(hidden_dims[-1], 2))
        self.classifier = nn.Sequential(*layers)

    def forward(self, x):
        drug_features = x[:, : self.feature_dim]
        target_features = x[:, self.feature_dim :]
        combined_features = torch.cat([drug_features, target_features], dim=1)
        drug_embed = self.drug_projector(drug_features)
        protein_embed = self.protein_projector(target_features)
        logit_scale = self.logit_scale.exp()
        similarity = logit_scale * (drug_embed @ protein_embed.t())
        logits = self.classifier(combined_features)
        return {
            "logits": logits,
            "similarity": similarity,
            "drug_embed": drug_embed,
            "protein_embed": protein_embed,
            "combined_features": combined_features,
        }
