from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import ADASYN
from sklearn.preprocessing import MinMaxScaler


@dataclass
class ExpressionDataset:
    sample_ids: np.ndarray
    patient_ids: np.ndarray
    features: np.ndarray
    labels: np.ndarray
    genes: tuple


@dataclass
class FoldData:
    train_features: np.ndarray
    train_labels: np.ndarray
    train_features_before_oversampling: np.ndarray
    validation_features: np.ndarray
    validation_labels: np.ndarray


def _patient_id(sample_id):
    parts = str(sample_id).split("-")
    if len(parts) < 3:
        raise ValueError(f"Invalid TCGA sample barcode: {sample_id}")
    return "-".join(parts[:3])


def load_dataset(clinical_path: Path, mrna_path: Path, genes) -> ExpressionDataset:
    clinical = pd.read_csv(clinical_path, sep="\t", dtype={"id": str})
    if "id" not in clinical.columns:
        raise ValueError(f"Clinical file must contain an 'id' column: {clinical_path}")
    clinical_ids = set(clinical["id"].dropna().astype(str))

    expression = pd.read_csv(mrna_path, sep="\t", index_col=0)
    missing_genes = [gene for gene in genes if gene not in expression.index]
    if missing_genes:
        raise ValueError(f"Required genes absent from mRNA file: {missing_genes}")

    selected_genes = expression.loc[expression.index.isin(genes)]
    duplicates = selected_genes.index[selected_genes.index.duplicated()].unique().tolist()
    if duplicates:
        raise ValueError(f"Duplicate required gene rows found in mRNA file: {duplicates}")

    expression = selected_genes.loc[list(genes)].apply(pd.to_numeric, errors="coerce")
    sample_ids = expression.columns.astype(str).to_numpy()
    patient_ids = np.asarray([_patient_id(sample_id) for sample_id in sample_ids])
    sample_types = np.asarray([
        sample_id.split("-")[3][:2] if len(sample_id.split("-")) > 3 else ""
        for sample_id in sample_ids
    ])

    # TCGA 01 = primary tumor; 11 = solid-tissue normal. Other sample types
    # (for example 02 = recurrent tumor) are excluded from this diagnosis task.
    valid_type = np.isin(sample_types, ["01", "11"])
    has_clinical_record = np.asarray([patient_id in clinical_ids for patient_id in patient_ids])
    keep = valid_type & has_clinical_record
    if not keep.any():
        raise ValueError("No matching TCGA 01/11 samples with clinical records were found.")

    selected = expression.loc[:, keep]
    labels = np.where(sample_types[keep] == "01", 1, 0).astype(np.int64)
    counts = np.bincount(labels, minlength=2)
    if np.any(counts < 2):
        raise ValueError(
            "Both sample classes need at least two records; "
            f"found normal={counts[0]}, tumor={counts[1]}."
        )

    print(
        f"Loaded {selected.shape[1]} clinical-matched samples across {len(genes)} genes "
        f"(normal={counts[0]}, primary tumor={counts[1]})."
    )
    return ExpressionDataset(
        sample_ids=sample_ids[keep],
        patient_ids=patient_ids[keep],
        features=selected.to_numpy(dtype=np.float32).T,
        labels=labels,
        genes=tuple(genes),
    )


def prepare_fold_data(features, labels, train_indices, validation_indices, random_state):
    train_raw = np.asarray(features[train_indices], dtype=np.float64)
    validation_raw = np.asarray(features[validation_indices], dtype=np.float64)
    train_labels = np.asarray(labels[train_indices], dtype=np.int64)
    validation_labels = np.asarray(labels[validation_indices], dtype=np.int64)

    finite_counts = np.isfinite(train_raw).sum(axis=0)
    if np.any(finite_counts == 0):
        missing_columns = np.flatnonzero(finite_counts == 0).tolist()
        raise ValueError(f"All training values are missing for feature columns {missing_columns}.")

    medians = np.nanmedian(np.where(np.isfinite(train_raw), train_raw, np.nan), axis=0)
    train_raw = np.where(np.isfinite(train_raw), train_raw, medians)
    validation_raw = np.where(np.isfinite(validation_raw), validation_raw, medians)
    if np.any(train_raw < 0) or np.any(validation_raw < 0):
        raise ValueError("Expression values must be non-negative for the log(1+x) node feature.")

    scaler = MinMaxScaler()
    train_scaled = scaler.fit_transform(train_raw).astype(np.float32)
    validation_scaled = scaler.transform(validation_raw).astype(np.float32)

    class_counts = np.bincount(train_labels, minlength=2)
    minority_count = int(class_counts.min())
    if minority_count < 2:
        raise ValueError("ADASYN needs at least two training examples in each class.")
    sampler = ADASYN(
        random_state=random_state,
        n_neighbors=min(3, minority_count - 1),
    )
    resampled_features, resampled_labels = sampler.fit_resample(train_scaled, train_labels)

    return FoldData(
        train_features=resampled_features.astype(np.float32),
        train_labels=resampled_labels.astype(np.int64),
        train_features_before_oversampling=train_scaled,
        validation_features=validation_scaled,
        validation_labels=validation_labels,
    )
