from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch_geometric.loader import DataLoader

from .graph import build_sample_graph


def _make_loader(
    features,
    labels,
    edge_index,
    edge_attr,
    batch_size,
    shuffle,
    add_noise=False,
    noise_std=0.0,
):
    dataset = [
        build_sample_graph(
            row,
            label,
            edge_index,
            edge_attr,
            add_noise=add_noise,
            noise_std=noise_std,
        )
        for row, label in zip(features, labels)
    ]
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def _predict(model, loader, device, criterion=None):
    probabilities, predictions, labels = [], [], []
    total_loss = 0.0
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            mlp_x = batch.mlp_x.view(batch.num_graphs, -1)
            logits = model(
                x=batch.x,
                edge_index=batch.edge_index,
                edge_attr=batch.edge_attr,
                batch=batch.batch,
                mlp_x=mlp_x,
            )
            if criterion is not None:
                total_loss += criterion(logits, batch.y).item() * batch.num_graphs
            probabilities.extend(F.softmax(logits, dim=1)[:, 1].cpu().numpy())
            predictions.extend(logits.argmax(dim=1).cpu().numpy())
            labels.extend(batch.y.cpu().numpy())
    mean_loss = total_loss / len(loader.dataset) if criterion is not None else None
    return np.asarray(labels), np.asarray(probabilities), np.asarray(predictions), mean_loss


def train_fold(
    model,
    train_features,
    train_labels,
    validation_features,
    validation_labels,
    edge_index,
    edge_attr,
    criterion,
    optimizer,
    config,
    fold_number,
    model_dir: Path,
):
    train_loader = _make_loader(
        train_features,
        train_labels,
        edge_index,
        edge_attr,
        config.batch_size,
        shuffle=True,
        add_noise=True,
        noise_std=config.feature_noise,
    )
    validation_loader = _make_loader(
        validation_features,
        validation_labels,
        edge_index,
        edge_attr,
        config.batch_size,
        shuffle=False,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2
    )
    model_path = model_dir / f"fold_{fold_number}_best.pt"
    best_auc = -np.inf
    patience = 0
    train_losses, validation_losses, validation_aucs = [], [], []

    for epoch in range(1, config.max_epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            batch = batch.to(config.device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(
                x=batch.x,
                edge_index=batch.edge_index,
                edge_attr=batch.edge_attr,
                batch=batch.batch,
                mlp_x=batch.mlp_x.view(batch.num_graphs, -1),
            )
            loss = criterion(logits, batch.y)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss in fold {fold_number}.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item() * batch.num_graphs

        train_loss = total_loss / len(train_loader.dataset)
        model.eval()
        y_true, y_probability, _, validation_loss = _predict(
            model, validation_loader, config.device, criterion
        )
        validation_auc = roc_auc_score(y_true, y_probability)
        train_losses.append(train_loss)
        validation_losses.append(validation_loss)
        validation_aucs.append(validation_auc)
        scheduler.step(epoch)

        if validation_auc > best_auc:
            best_auc = validation_auc
            patience = 0
            torch.save(model.state_dict(), model_path)
        else:
            patience += 1
            if patience >= config.early_stopping_patience:
                break

        if epoch == 1 or epoch % 100 == 0:
            print(
                f"Fold {fold_number} | epoch {epoch} | "
                f"train loss {train_loss:.4f} | validation AUC {validation_auc:.4f}"
            )

    if not model_path.exists():
        raise RuntimeError(f"No best checkpoint was written for fold {fold_number}.")
    model.load_state_dict(torch.load(model_path, map_location=config.device))
    model.eval()
    y_true, y_probability, y_prediction, _ = _predict(
        model, validation_loader, config.device
    )
    return {
        "model": model,
        "y_true": y_true,
        "y_probability": y_probability,
        "y_prediction": y_prediction,
        "train_losses": train_losses,
        "validation_losses": validation_losses,
        "validation_aucs": validation_aucs,
    }
