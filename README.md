# GNN-MLP
Liver cancer dual-branch GNN-MLP
# Liver cancer dual-branch GNN-MLP

This project rewrites the original single-file script into importable modules and
uses the provided TCGA clinical and mRNA expression tables.

## Data and labels

- `mRNA.txt` is read as genes in rows and TCGA samples in columns.
- The 11 genes listed in `gnn_mlp/config.py` are selected.
- TCGA sample type `01` is labeled tumor (`1`); type `11` is labeled normal (`0`).
- Other sample types are excluded. Samples without a matching clinical patient ID
  are also excluded.
- The clinical `status` column is survival status, not a tumor/normal diagnosis
  label, so it is deliberately not used as the classifier target.

## Method

The model retains the paper's three node features (expression, `log(1+x)`, and
within-sample z-score), two-layer weighted GAT branch, MLP branch, AdamW,
cosine warm restarts, smoothed focal loss, gradient clipping, Gaussian node
noise, and five-fold evaluation.

To prevent information leakage, missing-value imputation and MinMax scaling are
fit on each training fold only, ADASYN is applied only to training data, and the
Pearson gene-correlation graph is calculated from that fold's original training
samples. `StratifiedGroupKFold` keeps samples from the same patient in one fold.

## Run

Install PyTorch using the command appropriate for your CPU/CUDA setup, then
install the remaining dependencies (including `torch-geometric`) from
`requirements.txt`. From the project root run:

```powershell
python -m pip install -r requirements.txt
python -m gnn_mlp
```

Default input paths are `clinical.txt` and `mRNA.txt` in the project root.
Results, out-of-fold predictions, metrics, plots, and per-fold model checkpoints
are written to `gnn_mlp_results/`. Training settings and paths can be edited in
`gnn_mlp/config.py`.
