"""Leakage-safe preprocessing and classical model factories."""

from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor(frame: pd.DataFrame, label_column: str, drop_columns: list[str] | tuple[str, ...] = (), scale_numeric: bool = True, select_k_best: int | str = "all") -> tuple[ColumnTransformer, list[str]]:
    ignored = {label_column, *drop_columns}
    features = frame.drop(columns=[column for column in ignored if column in frame.columns])
    numeric = list(features.select_dtypes(include=["number", "bool"]).columns)
    categorical = [column for column in features.columns if column not in numeric]
    numeric_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    transformers: list[tuple[str, Pipeline, list[str]]] = []
    if numeric:
        transformers.append(("numeric", Pipeline(numeric_steps), numeric))
    if categorical:
        transformers.append(("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical))
    if not transformers:
        raise ValueError("No usable feature columns remain after dropping the label and configured identifiers")
    steps: list[tuple[str, Any]] = [("preprocessor", ColumnTransformer(transformers=transformers))]
    if select_k_best != "all":
        steps.append(("feature_selection", SelectKBest(score_func=f_classif, k=int(select_k_best))))
    return Pipeline(steps), list(features.columns)


def model_factories(random_state: int = 42, n_jobs: int = -1) -> dict[str, Any]:
    factories: dict[str, Any] = {"random_forest": RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", random_state=random_state, n_jobs=n_jobs)}
    try:
        from xgboost import XGBClassifier
    except ImportError:
        factories["xgboost"] = None
    else:
        factories["xgboost"] = XGBClassifier(n_estimators=300, max_depth=8, learning_rate=0.08, subsample=0.85, colsample_bytree=0.85, tree_method="hist", eval_metric="mlogloss", random_state=random_state, n_jobs=n_jobs)
    return factories

