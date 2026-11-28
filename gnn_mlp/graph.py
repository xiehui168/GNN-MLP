import numpy as np
import torch
from torch_geometric.data import Data


def build_correlation_graph(training_features):
    """Build a directed, fully connected graph from training-fold correlations."""
    correlation = np.corrcoef(np.asarray(training_features, dtype=np.float64), rowvar=False)
    correlation = np.nan_to_num(correlation, nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(correlation, 0.0)

    source, target = np.where(~np.eye(correlation.shape[0], dtype=bool))
    edge_index = torch.tensor(np.vstack([source, target]), dtype=torch.long)
    edge_attr = torch.tensor(np.abs(correlation[source, target]), dtype=torch.float32).view(-1, 1)
    return edge_index, edge_attr


def enhance_node_features(features):
    values = np.asarray(features, dtype=np.float32)
    log_values = np.log1p(values)
    mean = values.mean()
    std = values.std()
    z_values = (values - mean) / (std + 1e-6)
    return np.column_stack((values, log_values, z_values)).astype(np.float32)


def build_sample_graph(features, label, edge_index, edge_attr, add_noise=False, noise_std=0.005):
    node_features = torch.from_numpy(enhance_node_features(features))
    if add_noise and noise_std > 0:
        node_features = node_features + torch.randn_like(node_features) * noise_std

    return Data(
        x=node_features,
        edge_index=edge_index,
        edge_attr=edge_attr,
        mlp_x=torch.as_tensor(features, dtype=torch.float32).view(1, -1),
        y=torch.tensor([int(label)], dtype=torch.long),
    )
