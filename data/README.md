# Sentinel ML datasets

Large datasets are intentionally kept outside Git. Place a verified CSV under `data/raw/` locally, record its official source, version/download date, label definition, and SHA-256, then pass the path to `imb.ml.train`.

Do not download or redistribute a dataset until its current terms have been reviewed for the intended commercial use.

## IMB DL V1 storage plan

The current training configuration uses the CICIDS2017 `MachineLearningCSV` package only. Do not download the full PCAP capture set for this project: it is unnecessary for the flow-feature pipeline and is approximately 51.1 GB according to the official UNB dataset page.

Expected working space for the derived CSV package is approximately 1.5–3 GB including the compressed download, extracted daily CSVs, an optional merged CSV, temporary processing files, and model outputs. Keep at least 8 GB free for a comfortable local or Colab run. Place the verified merged file at:

```text
data/raw/CICIDS2017_MachineLearningCSV.csv
```

The official package is commonly reported as roughly 224–230 MB compressed and roughly 0.9–1.1 GB extracted, depending on mirror and filesystem accounting. Verify the actual byte size and SHA-256 of the file you obtain; these estimates are not a substitute for a manifest.
