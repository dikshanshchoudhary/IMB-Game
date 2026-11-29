# IMB Sentinel ML V1

Sentinel ML V1 is a classical, supervised threat-detection pipeline. It is separate from the abstract pursuit-evasion simulator and does not connect to live networks. It trains Random Forest and XGBoost only after a real, documented CSV dataset is supplied.

## Dataset recommendation

Use [CICIDS2017](https://www.unb.ca/cic/datasets/ids-2017.html) first for a flow-based prototype. The official Canadian Institute for Cybersecurity release provides labeled flow CSVs, more than 80 flow features, a five-day capture window, and attack labels. Its official dataset page states that the data may be redistributed or mirrored with the required citation. This is a technical recommendation, not legal advice: obtain a current commercial-use review before product distribution.

[UNSW-NB15](https://research.unsw.edu.au/projects/unsw-nb15-dataset) is a strong comparison dataset with 49 generated features, nine attack categories, binary labels, and official train/test CSVs, but its official page grants free academic use and says commercial use should be agreed with the authors. [TON_IoT](https://research.unsw.edu.au/projects/toniot-datasets) is valuable for heterogeneous IoT/IIoT research and includes processed CSVs, timestamps, and ground-truth events, but the official page grants free academic use and requires contacting the author for commercial use. Those terms make both better secondary research datasets than the first commercial-oriented prototype.

## Leakage controls

- duplicate rows are removed before splitting;
- labels are normalized and the training-only label encoder is persisted;
- identifiers such as flow IDs and IP addresses are configurable drops;
- a group split is preferred when a session/host/event group exists;
- a timestamp split is preferred when a trustworthy event timestamp exists;
- only when neither exists does the pipeline use stratified row splitting, with an explicit warning;
- preprocessing is fit on training rows only through a scikit-learn pipeline;
- test data is used once for final model comparison.

## Colab / local training

Install the ML extra:

```bash
python -m pip install -e ".[dev,ml]"
```

After downloading the official CICIDS2017 flow CSV separately and verifying its manifest:

```bash
python -m imb.ml.train \
  --config configs/sentinel_ml_v1_cicids2017.yaml \
  --data-path data/raw/CICIDS2017_MachineLearningCSV.csv \
  --dataset-name CICIDS2017 \
  --dataset-version "2017 official release; record download date" \
  --label-column Label \
  --timestamp-column Timestamp \
  --drop-columns "Flow ID" "Src IP" "Dst IP" \
  --output-dir models/sentinel_ml_v1 \
  --seed 42
```

The YAML file can also be used alone after setting its `data_path` and recording the release version:

```bash
python -m imb.ml.train --config configs/sentinel_ml_v1_cicids2017.yaml
```

The command writes model pipelines, `label_encoder.joblib`, per-model confusion-matrix CSVs, `metadata.json`, `dataset_manifest.json`, and `comparison_report.json`. It does not write a report if the dataset is absent, empty, malformed, or has labels unseen during training. No performance result is claimed until this command is executed on a verified dataset.
