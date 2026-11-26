import numpy as np

from imb.research.statistics import bootstrap_mean_ci, paired_permutation_test, wilson_interval


def test_bootstrap_is_reproducible_and_contains_mean():
    result = bootstrap_mean_ci([1.0, 2.0, 3.0], samples=500, seed=4)
    assert result == bootstrap_mean_ci([1.0, 2.0, 3.0], samples=500, seed=4)
    assert result[1] <= result[0] <= result[2]


def test_wilson_interval_is_bounded():
    _, low, high = wilson_interval(2, 5)
    assert 0.0 <= low <= high <= 1.0


def test_paired_permutation_detects_large_directional_difference():
    result = paired_permutation_test([10.0, 11.0, 12.0], [0.0, 1.0, 2.0])
    assert result["mean_difference"] == 10.0
    assert 0.0 <= result["p_value"] <= 1.0


def test_invalid_statistics_inputs_fail():
    import pytest
    with pytest.raises(ValueError):
        bootstrap_mean_ci([])
    with pytest.raises(ValueError):
        paired_permutation_test(np.ones(2), np.ones(3))
