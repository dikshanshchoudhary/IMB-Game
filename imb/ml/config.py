from dataclasses import dataclass, field


@dataclass(frozen=True)
class SentinelConfig:
    dataset_name: str
    dataset_version: str
    label_column: str
    data_path: str
    output_dir: str = "models/sentinel_ml_v1"
    group_column: str | None = None
    timestamp_column: str | None = None
    drop_columns: tuple[str, ...] = field(default_factory=tuple)
    validation_size: float = 0.15
    test_size: float = 0.20
    random_state: int = 42
    scale_numeric: bool = True
    select_k_best: int | str = "all"
    source_url: str = ""
    label_definition: str = ""

