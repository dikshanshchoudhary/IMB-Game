"""Group- or time-aware splitting with an explicit fallback warning."""

import warnings

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split


def split_frame(frame: pd.DataFrame, label_column: str, *, group_column: str | None = None, timestamp_column: str | None = None, validation_size: float = 0.15, test_size: float = 0.20, random_state: int = 42) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    if group_column and group_column in frame.columns:
        groups = frame[group_column].astype(str)
        outer = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        train_val_idx, test_idx = next(outer.split(frame, frame[label_column], groups))
        train_val = frame.iloc[train_val_idx]
        test = frame.iloc[test_idx]
        inner = GroupShuffleSplit(n_splits=1, test_size=validation_size / (1 - test_size), random_state=random_state)
        train_idx, val_idx = next(inner.split(train_val, train_val[label_column], train_val[group_column].astype(str)))
        return train_val.iloc[train_idx], train_val.iloc[val_idx], test, "group"
    if timestamp_column and timestamp_column in frame.columns:
        ordered = frame.assign(_timestamp=pd.to_datetime(frame[timestamp_column], errors="coerce")).sort_values("_timestamp", kind="stable").drop(columns="_timestamp")
        first = int(len(ordered) * (1 - validation_size - test_size))
        second = int(len(ordered) * (1 - test_size))
        return ordered.iloc[:first], ordered.iloc[first:second], ordered.iloc[second:], "temporal"
    warnings.warn("No group_column or timestamp_column was supplied; using stratified row splitting. This is weaker against related-record leakage.", UserWarning, stacklevel=2)
    train_val, test = train_test_split(frame, test_size=test_size, random_state=random_state, stratify=frame[label_column])
    train, val = train_test_split(train_val, test_size=validation_size / (1 - test_size), random_state=random_state, stratify=train_val[label_column])
    return train, val, test, "stratified_row_fallback"

