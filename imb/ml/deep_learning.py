"""Additive PyTorch candidates for Sentinel ML V1.

The module trains a supervised classifier and a normal-only autoencoder. Both
fit preprocessing on the training partition only and export a PyTorch
checkpoint plus a registry-compatible inference adapter. Existing classical
artifacts are not modified.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
from time import perf_counter
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import LabelEncoder, label_binarize

from imb.ml.metrics import evaluate_predictions
from imb.ml.pipeline import build_preprocessor


@dataclass(frozen=True)
class DeepLearningConfig:
    seed: int = 42
    hidden_dim: int = 64
    latent_dim: int = 16
    batch_size: int = 64
    epochs: int = 30
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    patience: int = 5
    validation_fraction: float = 0.2
    threshold_quantile: float = 0.99
    device: str = "auto"


def _torch() -> Any:
    try:
        import torch
        from torch import nn
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("PyTorch is required for IMB DL V1; install the rl extra") from exc
    return torch, nn


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch, _ = _torch()
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str = "auto") -> str:
    torch, _ = _torch()
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return requested


class MLPClassifier:
    def __init__(self, input_dim: int, class_count: int, hidden_dim: int) -> None:
        _, nn = _torch()
        self.module = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Dropout(0.1), nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, class_count))


class Autoencoder:
    def __init__(self, input_dim: int, hidden_dim: int, latent_dim: int) -> None:
        _, nn = _torch()
        self.module = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, latent_dim), nn.ReLU(), nn.Linear(latent_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, input_dim))


class TorchClassifierAdapter:
    """Registry-compatible adapter whose weights are trained in PyTorch."""

    def __init__(self, preprocessor: Any, checkpoint_path: str, feature_columns: list[str], labels: list[str], hidden_dim: int) -> None:
        self.preprocessor = preprocessor
        self.checkpoint_path = checkpoint_path
        self.feature_columns = feature_columns
        self.labels = labels
        self.classes_ = np.asarray(labels)
        self.hidden_dim = hidden_dim
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is None:
            torch, _ = _torch()
            checkpoint = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
            model = MLPClassifier(checkpoint["input_dim"], checkpoint["class_count"], checkpoint["hidden_dim"]).module
            model.load_state_dict(checkpoint["state_dict"])
            model.eval()
            self._model = model
        return self._model

    def _frame(self, frame: pd.DataFrame) -> Any:
        torch, _ = _torch()
        transformed = self.preprocessor.transform(frame[self.feature_columns])
        return torch.tensor(transformed.toarray() if hasattr(transformed, "toarray") else transformed, dtype=torch.float32)

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        torch, _ = _torch()
        with torch.no_grad():
            indices = self._load()(self._frame(frame)).argmax(dim=1).cpu().numpy()
            return self.classes_[indices]

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        torch, _ = _torch()
        with torch.no_grad():
            return torch.softmax(self._load()(self._frame(frame)), dim=1).cpu().numpy()


class TorchAutoencoderAdapter:
    def __init__(self, preprocessor: Any, checkpoint_path: str, feature_columns: list[str], hidden_dim: int, latent_dim: int, threshold: float) -> None:
        self.preprocessor = preprocessor
        self.checkpoint_path = checkpoint_path
        self.feature_columns = feature_columns
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.threshold = threshold
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is None:
            torch, _ = _torch()
            checkpoint = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
            model = Autoencoder(checkpoint["input_dim"], checkpoint["hidden_dim"], checkpoint["latent_dim"]).module
            model.load_state_dict(checkpoint["state_dict"])
            model.eval()
            self._model = model
        return self._model

    def reconstruction_error(self, frame: pd.DataFrame) -> np.ndarray:
        torch, _ = _torch()
        transformed = self.preprocessor.transform(frame[self.feature_columns])
        values = torch.tensor(transformed.toarray() if hasattr(transformed, "toarray") else transformed, dtype=torch.float32)
        with torch.no_grad():
            return ((self._load()(values) - values) ** 2).mean(dim=1).cpu().numpy()

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return (self.reconstruction_error(frame) >= self.threshold).astype(int)


def _loader(values: Any, labels: Any, config: DeepLearningConfig, device: str) -> Any:
    torch, _ = _torch()
    return torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.tensor(values, dtype=torch.float32), torch.tensor(labels, dtype=torch.long)), batch_size=config.batch_size, shuffle=True, generator=torch.Generator().manual_seed(config.seed))


def _transform(preprocessor: Any, frame: pd.DataFrame, columns: list[str]) -> np.ndarray:
    values = preprocessor.transform(frame[columns])
    return values.toarray() if hasattr(values, "toarray") else np.asarray(values)


def _fit_classifier(x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray, y_val: np.ndarray, config: DeepLearningConfig, output: Path, labels: list[str], preprocessor: Any, columns: list[str], device: str) -> dict[str, Any]:
    torch, nn = _torch()
    model = MLPClassifier(x_train.shape[1], len(labels), config.hidden_dim).module.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=2, factor=0.5)
    criterion = nn.CrossEntropyLoss()
    train_loader = _loader(x_train, y_train, config, device)
    x_val_tensor, y_val_tensor = torch.tensor(x_val, dtype=torch.float32, device=device), torch.tensor(y_val, dtype=torch.long, device=device)
    best_loss, wait, history = float("inf"), 0, []
    checkpoint_path = output / "pytorch_classifier.pt"
    for epoch in range(config.epochs):
        model.train(); train_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad(); loss = criterion(model(batch_x), batch_y); loss.backward(); optimizer.step(); train_loss += float(loss.item()) * len(batch_x)
        model.eval()
        with torch.no_grad():
            validation_loss = float(criterion(model(x_val_tensor), y_val_tensor).item())
        scheduler.step(validation_loss)
        history.append({"epoch": epoch + 1, "train_loss": train_loss / max(1, len(x_train)), "validation_loss": validation_loss, "learning_rate": optimizer.param_groups[0]["lr"]})
        if validation_loss < best_loss - 1e-7:
            best_loss, wait = validation_loss, 0
            torch.save({"state_dict": model.cpu().state_dict(), "input_dim": x_train.shape[1], "class_count": len(labels), "hidden_dim": config.hidden_dim}, checkpoint_path)
            model.to(device)
        else:
            wait += 1
            if wait >= config.patience:
                break
    adapter = TorchClassifierAdapter(preprocessor, str(checkpoint_path), columns, labels, config.hidden_dim)
    joblib.dump(adapter, output / "pytorch_classifier.joblib")
    (output / "pytorch_classifier_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return {"status": "trained", "checkpoint": str(checkpoint_path), "adapter": str(output / "pytorch_classifier.joblib"), "epochs_completed": len(history), "best_validation_loss": best_loss}


def _fit_autoencoder(x_train: np.ndarray, x_val: np.ndarray, config: DeepLearningConfig, output: Path, preprocessor: Any, columns: list[str], device: str) -> dict[str, Any]:
    torch, nn = _torch()
    model = Autoencoder(x_train.shape[1], config.hidden_dim, config.latent_dim).module.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    train_loader = torch.utils.data.DataLoader(torch.tensor(x_train, dtype=torch.float32), batch_size=config.batch_size, shuffle=True, generator=torch.Generator().manual_seed(config.seed))
    x_val_tensor = torch.tensor(x_val, dtype=torch.float32, device=device)
    best_loss, wait, history = float("inf"), 0, []
    checkpoint_path = output / "autoencoder.pt"
    for epoch in range(config.epochs):
        model.train(); train_loss = 0.0
        for batch_x in train_loader:
            batch_x = batch_x.to(device); optimizer.zero_grad(); loss = nn.functional.mse_loss(model(batch_x), batch_x); loss.backward(); optimizer.step(); train_loss += float(loss.item()) * len(batch_x)
        model.eval()
        with torch.no_grad(): validation_loss = float(nn.functional.mse_loss(model(x_val_tensor), x_val_tensor).item())
        history.append({"epoch": epoch + 1, "train_loss": train_loss / max(1, len(x_train)), "validation_loss": validation_loss})
        if validation_loss < best_loss - 1e-7:
            best_loss, wait = validation_loss, 0
            torch.save({"state_dict": model.cpu().state_dict(), "input_dim": x_train.shape[1], "hidden_dim": config.hidden_dim, "latent_dim": config.latent_dim}, checkpoint_path); model.to(device)
        else:
            wait += 1
            if wait >= config.patience: break
    adapter = TorchAutoencoderAdapter(preprocessor, str(checkpoint_path), columns, config.hidden_dim, config.latent_dim, 0.0)
    # The threshold is selected from validation reconstruction errors below by the caller.
    joblib.dump(adapter, output / "autoencoder.joblib")
    (output / "autoencoder_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return {"status": "trained", "checkpoint": str(checkpoint_path), "adapter": str(output / "autoencoder.joblib"), "epochs_completed": len(history), "best_validation_loss": best_loss}


def _probability_metrics(y_true: np.ndarray, probabilities: np.ndarray, class_count: int) -> dict[str, float | None]:
    if class_count == 2:
        binary = (y_true == 1).astype(int)
        try:
            return {"roc_auc": float(roc_auc_score(binary, probabilities[:, 1])), "pr_auc": float(average_precision_score(binary, probabilities[:, 1]))}
        except ValueError:
            return {"roc_auc": None, "pr_auc": None}
    binary_true = label_binarize(y_true, classes=np.arange(class_count))
    try:
        roc = float(roc_auc_score(binary_true, probabilities, multi_class="ovr", average="macro"))
    except ValueError:
        roc = None
    try:
        pr = float(average_precision_score(binary_true, probabilities, average="macro"))
    except ValueError:
        pr = None
    return {"roc_auc": roc, "pr_auc": pr}


def train_candidates(train_frame: pd.DataFrame, validation_frame: pd.DataFrame, test_frame: pd.DataFrame, label_column: str, output_dir: str | Path, drop_columns: list[str] | tuple[str, ...] = (), config: DeepLearningConfig | None = None) -> dict[str, Any]:
    config = config or DeepLearningConfig(); seed_everything(config.seed); output = Path(output_dir); output.mkdir(parents=True, exist_ok=True); device = resolve_device(config.device)
    preprocessor, columns = build_preprocessor(train_frame, label_column, drop_columns, scale_numeric=True)
    preprocessor.fit(train_frame)
    encoder = LabelEncoder().fit(train_frame[label_column]); labels = encoder.classes_.tolist()
    x_train, x_val, x_test = (_transform(preprocessor, frame, columns) for frame in (train_frame, validation_frame, test_frame))
    y_train, y_val, y_test = (encoder.transform(frame[label_column]) for frame in (train_frame, validation_frame, test_frame))
    classifier = _fit_classifier(x_train, y_train, x_val, y_val, config, output, labels, preprocessor, columns, device)
    # Autoencoder learns only the training rows labelled benign/normal when such labels exist.
    normal_mask = train_frame[label_column].astype(str).str.lower().isin({"benign", "normal", "normal_network"}).to_numpy()
    normal_x = x_train[normal_mask] if normal_mask.any() else x_train
    auto = _fit_autoencoder(normal_x, x_val, config, output, preprocessor, columns, device)
    auto_adapter = joblib.load(output / "autoencoder.joblib")
    validation_errors = _reconstruction_error_from_array(output / "autoencoder.pt", x_val, config, device)
    threshold = float(np.quantile(validation_errors, config.threshold_quantile))
    auto_adapter.threshold = threshold; joblib.dump(auto_adapter, output / "autoencoder.joblib")
    classifier_adapter = joblib.load(output / "pytorch_classifier.joblib")
    started = perf_counter(); class_pred = encoder.inverse_transform(classifier_adapter.predict(test_frame)); classifier_seconds = perf_counter() - started
    classifier_probabilities = classifier_adapter.predict_proba(test_frame)
    classifier_metrics = {**evaluate_predictions(test_frame[label_column].to_numpy(), class_pred, classifier_seconds), **_probability_metrics(y_test, classifier_probabilities, len(labels))}
    started = perf_counter(); errors = auto_adapter.reconstruction_error(test_frame); anomaly_pred = np.where(errors >= threshold, "anomaly", "normal"); auto_seconds = perf_counter() - started
    anomaly_true = np.where(test_frame[label_column].astype(str).str.lower().isin({"benign", "normal", "normal_network"}), "normal", "anomaly")
    auto_metrics = evaluate_predictions(anomaly_true, anomaly_pred, auto_seconds)
    try: auto_metrics["roc_auc"] = float(roc_auc_score((anomaly_true == "anomaly").astype(int), errors))
    except ValueError: auto_metrics["roc_auc"] = None
    try: auto_metrics["pr_auc"] = float(average_precision_score((anomaly_true == "anomaly").astype(int), errors))
    except ValueError: auto_metrics["pr_auc"] = None
    metadata = {"project": "IMB DL V1", "device": device, "config": asdict(config), "label_column": label_column, "raw_feature_columns": columns, "feature_columns": columns, "labels": labels, "normal_training_rows": int(len(normal_x)), "models": {"pytorch_classifier": {**classifier, "metrics": classifier_metrics, "status": "trained"}, "autoencoder": {**auto, "threshold": threshold, "metrics": auto_metrics, "status": "trained"}}, "classifier": {**classifier, "metrics": classifier_metrics}, "autoencoder": {**auto, "threshold": threshold, "metrics": auto_metrics}}
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    return metadata


def _reconstruction_error_from_array(checkpoint_path: Path, values: np.ndarray, config: DeepLearningConfig, device: str) -> np.ndarray:
    torch, _ = _torch(); checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False); model = Autoencoder(checkpoint["input_dim"], checkpoint["hidden_dim"], checkpoint["latent_dim"]).module.to(device); model.load_state_dict(checkpoint["state_dict"]); model.eval(); tensor = torch.tensor(values, dtype=torch.float32, device=device)
    with torch.no_grad(): return ((model(tensor) - tensor) ** 2).mean(dim=1).cpu().numpy()
