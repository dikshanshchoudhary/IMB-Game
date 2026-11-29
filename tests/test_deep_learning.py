from pathlib import Path

import numpy as np
import pandas as pd
import pytest

try:
    import torch
except (ImportError, OSError):
    pytest.skip("PyTorch is unavailable or its native DLL is blocked in this environment", allow_module_level=True)

from imb.ml.deep_learning import DeepLearningConfig, Autoencoder, MLPClassifier, resolve_device, train_candidates


def frames():
    values = np.arange(80, dtype=float).reshape(40, 2)
    labels = np.array(["benign", "attack"] * 20)
    frame = pd.DataFrame(values, columns=["bytes", "duration"])
    frame["Label"] = labels
    return frame.iloc[:24].reset_index(drop=True), frame.iloc[24:32].reset_index(drop=True), frame.iloc[32:].reset_index(drop=True)


def test_network_shapes_and_cpu_resolution():
    assert MLPClassifier(4, 3, 8).module(torch.zeros(2, 4)).shape == (2, 3)
    assert Autoencoder(4, 8, 2).module(torch.zeros(2, 4)).shape == (2, 4)
    assert resolve_device("cpu") == "cpu"


def test_dl_candidates_export_checkpoints_metadata_and_threshold(tmp_path: Path):
    train, validation, test = frames()
    metadata = train_candidates(train, validation, test, "Label", tmp_path, config=DeepLearningConfig(seed=7, epochs=2, batch_size=8, hidden_dim=8, latent_dim=3, patience=2, device="cpu"))
    assert metadata["device"] == "cpu"
    assert metadata["autoencoder"]["threshold"] >= 0
    assert (tmp_path / "pytorch_classifier.pt").exists()
    assert (tmp_path / "autoencoder.pt").exists()
    assert (tmp_path / "pytorch_classifier.joblib").exists()
    assert (tmp_path / "autoencoder.joblib").exists()
    assert metadata["models"]["pytorch_classifier"]["metrics"]["f1_macro"] >= 0
