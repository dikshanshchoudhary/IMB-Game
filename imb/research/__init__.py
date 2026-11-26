"""Stage 6 statistical evaluation and research reporting."""

from .evaluation import EvaluationConfig, ResearchResult, evaluate_policies
from .statistics import bootstrap_mean_ci, paired_permutation_test, wilson_interval

__all__ = ["EvaluationConfig", "ResearchResult", "evaluate_policies", "bootstrap_mean_ci", "paired_permutation_test", "wilson_interval"]
