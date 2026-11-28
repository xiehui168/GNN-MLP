import random

import numpy as np
import torch
import torch.optim as optim
from sklearn.model_selection import StratifiedGroupKFold

from .data import load_dataset, prepare_fold_data
from .evaluation import save_fold_results
from .graph import build_correlation_graph
from .model import FocalLoss, GNNMLPFusion
from .train import train_fold


def run(config):
    random.seed(config.random_state)
    np.random.seed(config.random_state)
    torch.manual_seed(config.random_state)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.random_state)

    config.output_dir.mkdir(parents=True, exist_ok=True)
    model_dir = config.output_dir / "models"
    plot_dir = config.output_dir / "plots"
    model_dir.mkdir(exist_ok=True)
    plot_dir.mkdir(exist_ok=True)

    dataset = load_dataset(config.clinical_path, config.mrna_path, config.genes)
    splitter = StratifiedGroupKFold(
        n_splits=config.n_splits,
        shuffle=True,
        random_state=config.random_state,
    )
    fold_results = []

    for fold_number, (train_indices, validation_indices) in enumerate(
        splitter.split(dataset.features, dataset.labels, groups=dataset.patient_ids),
        start=1,
    ):
        print(f"\n===== Fold {fold_number}/{config.n_splits} =====")
        fold_data = prepare_fold_data(
            dataset.features,
            dataset.labels,
            train_indices,
            validation_indices,
            config.random_state + fold_number,
        )
        edge_index, edge_attr = build_correlation_graph(
            fold_data.train_features_before_oversampling
        )

        model = GNNMLPFusion(
            gene_count=len(config.genes),
            gnn_hidden=config.gnn_hidden,
            mlp_hidden=config.mlp_hidden,
            fusion_hidden=config.fusion_hidden,
            heads=config.attention_heads,
            dropout=config.dropout,
        ).to(config.device)
        optimizer = optim.AdamW(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        result = train_fold(
            model=model,
            train_features=fold_data.train_features,
            train_labels=fold_data.train_labels,
            validation_features=fold_data.validation_features,
            validation_labels=fold_data.validation_labels,
            edge_index=edge_index,
            edge_attr=edge_attr,
            criterion=FocalLoss(
                gamma=config.focal_gamma,
                label_smoothing=config.label_smoothing,
            ),
            optimizer=optimizer,
            config=config,
            fold_number=fold_number,
            model_dir=model_dir,
        )
        result["validation_indices"] = validation_indices
        fold_results.append(result)

    save_fold_results(
        fold_results,
        dataset.sample_ids,
        dataset.patient_ids,
        config.output_dir,
    )
    print(f"\nAll outputs saved to: {config.output_dir}")
