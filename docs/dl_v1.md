# IMB DL V1 and anomaly detection

IMB DL V1 is an additive candidate pipeline. It does not replace the existing Random Forest or XGBoost artifacts.

## Models

- `pytorch_classifier.pt`: supervised event classifier trained with cross-entropy, AdamW, ReduceLROnPlateau, validation loss, and early stopping.
- `autoencoder.pt`: reconstruction model trained only on rows labelled `benign`, `normal`, or `normal_network` when those labels exist. If no normal label exists, it falls back to the training partition and records that limitation in metadata.
- `pytorch_classifier.joblib` and `autoencoder.joblib`: registry-compatible adapters that load the PyTorch checkpoints and preserve preprocessing and feature schema.

The autoencoder threshold is the configured validation reconstruction-error quantile. It is selected from validation data, not test data. Threshold sensitivity still requires comparing multiple quantiles in a research run; the exported metadata records the selected quantile and threshold.

## Reproducible commands

### Dataset and storage

IMB DL V1 requires the labeled CICIDS2017 flow CSV, not the original PCAP files. UNB documents five capture days totaling approximately 51.1 GB of PCAP data, while the machine-learning CSV package is much smaller. The current project configuration expects a verified merged CSV at `data/raw/CICIDS2017_MachineLearningCSV.csv`. In practice, plan for approximately 1.5–3 GB of working space for the CSV archive, extracted files, optional merge, temporary processing, and outputs; reserve at least 8 GB to avoid running out of space. The actual archive and extracted sizes must be recorded in the dataset manifest.

Install the existing ML and PyTorch extras:

```powershell
python -m pip install -e ".[ml,rl,dev]"
```

Run a short CPU smoke experiment:

```powershell
python -m imb.ml.train_deep_learning --data-path data/cicids2017.csv --label-column Label --output-dir models/imb_dl_v1 --epochs 2 --batch-size 64 --device cpu --dataset-version documented-version
```

For Colab or a local CUDA installation, use `--device auto` and verify `torch.cuda.is_available()` before increasing epochs. Do not begin with a long run.

Compare the existing classical metadata with DL metadata:

```powershell
python -m imb.ml.compare_candidates --classical-metadata models/sentinel_ml_v1/metadata.json --deep-metadata models/imb_dl_v1/metadata.json --output reports/imb_model_comparison.json
```

The report deliberately has no automatic winner. It contains macro precision, recall, F1, false-positive rates, ROC-AUC/PR-AUC where defined, and inference timing. Use the untouched held-out test partition and document any threshold or model-selection decision.

## Registry integration

After reviewing held-out results, register candidates without changing the active model:

```powershell
python -m imb.ml.registry_cli --root models register models/imb_dl_v1/pytorch_classifier.joblib --model-name Sentinel --model-version dl-v1
python -m imb.ml.registry_cli --root models register models/imb_dl_v1/autoencoder.joblib --model-name Sentinel --model-version dl-v1
python -m imb.ml.registry_cli --root models list
```

Activation remains an explicit operator decision:

```powershell
python -m imb.ml.registry_cli --root models activate <validated-model-id>
```

Because the adapters expose `predict` and preserve the registered raw feature schema, the existing FastAPI detection service can load a selected classifier without changing the working classical pipeline. The autoencoder returns `0` for normal and `1` for anomaly and should be exposed as a distinct model version only after the team agrees on its API semantics.

No result in this document is a benchmark claim. Metrics are produced only by executing the training/evaluation commands on a documented dataset split.
