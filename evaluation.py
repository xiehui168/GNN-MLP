from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def _metrics(y_true, y_probability, y_prediction):
    return {
        "accuracy": accuracy_score(y_true, y_prediction),
        "precision": precision_score(y_true, y_prediction, zero_division=0),
        "recall": recall_score(y_true, y_prediction, zero_division=0),
        "f1": f1_score(y_true, y_prediction, zero_division=0),
        "auc": roc_auc_score(y_true, y_probability),
        "brier_score": brier_score_loss(y_true, y_probability),
    }


def _plot_training_curve(train_losses, validation_losses, validation_aucs, path):
    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(train_losses, label="Train loss")
    axes[0].plot(validation_losses, label="Validation loss")
    axes[0].set(xlabel="Epoch", ylabel="Loss", title="Training and validation loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[1].plot(validation_aucs, color="darkorange", label="Validation AUC")
    axes[1].set(xlabel="Epoch", ylabel="AUC", title="Validation AUC")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)


def _plot_roc(y_true, y_probability, path, title):
    false_positive_rate, true_positive_rate, _ = roc_curve(y_true, y_probability)
    auc = roc_auc_score(y_true, y_probability)
    figure, axis = plt.subplots(figsize=(7, 6))
    axis.plot(false_positive_rate, true_positive_rate, label=f"AUC = {auc:.3f}")
    axis.plot([0, 1], [0, 1], "k--", label="Chance")
    axis.set(xlabel="False positive rate", ylabel="True positive rate", title=title)
    axis.legend()
    axis.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)


def _plot_confusion(y_true, y_prediction, path, title):
    figure, axis = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        confusion_matrix(y_true, y_prediction, labels=[0, 1]),
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Normal", "Tumor"],
        yticklabels=["Normal", "Tumor"],
        ax=axis,
    )
    axis.set(xlabel="Predicted", ylabel="Actual", title=title)
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)


def _plot_calibration(y_true, y_probability, path, title):
    positive_fraction, mean_probability = calibration_curve(
        y_true, y_probability, n_bins=10, strategy="uniform"
    )
    figure, axis = plt.subplots(figsize=(6, 5))
    axis.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    axis.plot(mean_probability, positive_fraction, "s-", label="Model")
    axis.set(xlabel="Mean predicted probability", ylabel="Fraction of positives", title=title)
    axis.legend()
    axis.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)


def _plot_decision_curve(y_true, y_probability, path, title):
    y_true = np.asarray(y_true)
    y_probability = np.asarray(y_probability)
    thresholds = np.arange(0.01, 1.0, 0.01)
    prevalence = np.mean(y_true)
    net_benefits = []
    for threshold in thresholds:
        predicted_positive = y_probability >= threshold
        true_positive = np.sum((y_true == 1) & predicted_positive)
        false_positive = np.sum((y_true == 0) & predicted_positive)
        net_benefits.append(
            (true_positive - false_positive * threshold / (1 - threshold)) / len(y_true)
        )
    treat_all = prevalence - (1 - prevalence) * thresholds / (1 - thresholds)
    figure, axis = plt.subplots(figsize=(7, 6))
    axis.plot(thresholds, net_benefits, label="Model")
    axis.plot(thresholds, np.zeros_like(thresholds), "k--", label="Treat none")
    axis.plot(thresholds, treat_all, ":", label="Treat all")
    axis.set(xlabel="Threshold probability", ylabel="Net benefit", title=title)
    axis.legend()
    axis.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)


def save_fold_results(fold_results, sample_ids, patient_ids, output_dir: Path):
    rows = []
    prediction_rows = []
    all_true, all_probability, all_prediction = [], [], []

    for fold_number, result in enumerate(fold_results, start=1):
        y_true = result["y_true"]
        y_probability = result["y_probability"]
        y_prediction = result["y_prediction"]
        rows.append({"fold": fold_number, **_metrics(y_true, y_probability, y_prediction)})
        all_true.extend(y_true)
        all_probability.extend(y_probability)
        all_prediction.extend(y_prediction)

        for offset, index in enumerate(result["validation_indices"]):
            prediction_rows.append({
                "sample_id": sample_ids[index],
                "patient_id": patient_ids[index],
                "fold": fold_number,
                "true_label": int(y_true[offset]),
                "tumor_probability": float(y_probability[offset]),
                "predicted_label": int(y_prediction[offset]),
            })

        plot_dir = output_dir / "plots"
        _plot_training_curve(
            result["train_losses"],
            result["validation_losses"],
            result["validation_aucs"],
            plot_dir / f"training_fold_{fold_number}.png",
        )
        _plot_roc(y_true, y_probability, plot_dir / f"roc_fold_{fold_number}.png",
                  f"ROC - fold {fold_number}")
        _plot_confusion(y_true, y_prediction, plot_dir / f"confusion_fold_{fold_number}.png",
                        f"Confusion matrix - fold {fold_number}")
        _plot_calibration(y_true, y_probability, plot_dir / f"calibration_fold_{fold_number}.png",
                          f"Calibration - fold {fold_number}")
        _plot_decision_curve(y_true, y_probability, plot_dir / f"dca_fold_{fold_number}.png",
                             f"Decision curve - fold {fold_number}")

    metrics = pd.DataFrame(rows)
    metrics.to_csv(output_dir / "fold_metrics.csv", index=False)
    pd.DataFrame(prediction_rows).to_csv(output_dir / "predictions.csv", index=False)

    pooled = _metrics(
        np.asarray(all_true),
        np.asarray(all_probability),
        np.asarray(all_prediction),
    )
    pd.DataFrame([pooled]).to_csv(output_dir / "overall_metrics.csv", index=False)
    _plot_roc(all_true, all_probability, output_dir / "plots" / "roc_overall.png",
              "Overall out-of-fold ROC")
    _plot_confusion(all_true, all_prediction, output_dir / "plots" / "confusion_overall.png",
                    "Overall out-of-fold confusion matrix")
    _plot_calibration(all_true, all_probability, output_dir / "plots" / "calibration_overall.png",
                      "Overall out-of-fold calibration")
    _plot_decision_curve(all_true, all_probability, output_dir / "plots" / "dca_overall.png",
                         "Overall out-of-fold decision curve")
    print("Mean fold metrics:")
    print(metrics.drop(columns="fold").mean().round(4).to_string())
