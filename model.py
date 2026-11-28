import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GraphNorm, global_mean_pool


class GNNMLPFusion(nn.Module):
    def __init__(
        self,
        gene_count,
        gnn_hidden=32,
        mlp_hidden=64,
        fusion_hidden=64,
        heads=8,
        dropout=0.3,
    ):
        super().__init__()
        if gnn_hidden % heads:
            raise ValueError("gnn_hidden must be divisible by the number of attention heads.")

        self.gat1 = GATConv(3, gnn_hidden // heads, heads=heads, dropout=dropout, edge_dim=1)
        self.norm1 = GraphNorm(gnn_hidden)
        self.gat2 = GATConv(
            gnn_hidden, gnn_hidden // 2, heads=1, dropout=dropout, edge_dim=1
        )
        self.norm2 = GraphNorm(gnn_hidden // 2)
        self.mlp = nn.Sequential(
            nn.Linear(gene_count, mlp_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, mlp_hidden // 2),
            nn.ReLU(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(gnn_hidden // 2 + mlp_hidden // 2, fusion_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden, 2),
        )
        self.dropout = dropout

    def forward(self, x, edge_index, edge_attr, batch, mlp_x):
        x = self.gat1(x, edge_index, edge_attr=edge_attr)
        x = F.elu(self.norm1(x))
        x = F.dropout(x, p=self.dropout, training=self.training)

        x = self.gat2(x, edge_index, edge_attr=edge_attr)
        x = F.elu(self.norm2(x))
        x = F.dropout(x, p=self.dropout, training=self.training)

        graph_features = global_mean_pool(x, batch)
        sample_features = self.mlp(mlp_x)
        return self.classifier(torch.cat((graph_features, sample_features), dim=1))


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, label_smoothing=0.05):
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, logits, targets):
        log_probabilities = F.log_softmax(logits, dim=1)
        probabilities = log_probabilities.exp()
        target_distribution = torch.full_like(
            logits, self.label_smoothing / (logits.shape[1] - 1)
        )
        target_distribution.scatter_(
            1, targets.view(-1, 1), 1.0 - self.label_smoothing
        )
        cross_entropy = -(target_distribution * log_probabilities).sum(dim=1)
        target_probability = (target_distribution * probabilities).sum(dim=1)
        return (((1.0 - target_probability) ** self.gamma) * cross_entropy).mean()
