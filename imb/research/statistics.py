"""Small, dependency-light statistical procedures for repeated-seed results."""

from itertools import product

import numpy as np


def bootstrap_mean_ci(values: list[float] | np.ndarray, confidence: float = 0.95, samples: int = 5000, seed: int = 0) -> tuple[float, float, float]:
    """Return mean and percentile bootstrap CI; values should be independent clusters.

    Stage 6 passes per-seed means here, so episodes from one seed are not treated
    as independent observations.
    """
    array = np.asarray(values, dtype=float)
    if array.size == 0 or not 0.0 < confidence < 1.0 or samples <= 0:
        raise ValueError("values, confidence, and samples must be valid")
    mean = float(array.mean())
    if array.size == 1:
        return mean, mean, mean
    rng = np.random.default_rng(seed)
    resamples = rng.choice(array, size=(samples, array.size), replace=True).mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    return mean, float(np.quantile(resamples, alpha)), float(np.quantile(resamples, 1.0 - alpha))


def wilson_interval(successes: int, trials: int, confidence: float = 0.95) -> tuple[float, float, float]:
    """Wilson score interval for a binomial proportion."""
    if trials <= 0 or successes < 0 or successes > trials:
        raise ValueError("invalid binomial counts")
    z = 1.959963984540054 if confidence == 0.95 else 1.0
    proportion = successes / trials
    denominator = 1.0 + z * z / trials
    center = (proportion + z * z / (2.0 * trials)) / denominator
    margin = z * np.sqrt(proportion * (1.0 - proportion) / trials + z * z / (4.0 * trials * trials)) / denominator
    return proportion, max(0.0, float(center - margin)), min(1.0, float(center + margin))


def paired_permutation_test(first: list[float] | np.ndarray, second: list[float] | np.ndarray, permutations: int = 10000, seed: int = 0) -> dict[str, float]:
    """Paired sign-flip test on matched seed-level observations.

    The null assumes exchangeability of the two methods within each matched
    seed. The returned p-value is two-sided and should not be read as causal.
    """
    left, right = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    if left.shape != right.shape or left.size == 0:
        raise ValueError("paired samples must have equal non-zero shape")
    differences = left - right
    observed = float(differences.mean())
    rng = np.random.default_rng(seed)
    if differences.size <= 12:
        signs = np.asarray(list(product([-1.0, 1.0], repeat=differences.size)))
        null_means = (signs * differences).mean(axis=1)
    else:
        signs = rng.choice([-1.0, 1.0], size=(permutations, differences.size))
        null_means = (signs * differences).mean(axis=1)
    p_value = float((np.abs(null_means) >= abs(observed)).mean())
    _, low, high = bootstrap_mean_ci(differences, samples=permutations, seed=seed + 1)
    return {"mean_difference": observed, "ci_low": low, "ci_high": high, "p_value": p_value, "n_seeds": int(differences.size)}
