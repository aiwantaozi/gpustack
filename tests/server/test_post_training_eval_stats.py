import math

import pytest

from gpustack.server.post_training_eval_stats import (
    binomial_upper_tail,
    newcombe_paired_interval,
    paired_binary_test,
    paired_bootstrap,
    sign_test,
    wilson_interval,
)


def _pairs(both, baseline_only, candidate_only, neither):
    baseline = (
        [True] * both
        + [True] * baseline_only
        + [False] * candidate_only
        + [False] * neither
    )
    candidate = (
        [True] * both
        + [False] * baseline_only
        + [True] * candidate_only
        + [False] * neither
    )
    return baseline, candidate


@pytest.mark.parametrize(
    'k, n, expected',
    [
        (8, 10, 56 / 1024),
        (10, 10, 1 / 1024),
        (0, 10, 1.0),
        (5, 10, 638 / 1024),
        (0, 0, 1.0),
        (3, 2, 0.0),
    ],
)
def test_binomial_upper_tail(k, n, expected):
    assert binomial_upper_tail(k, n) == pytest.approx(expected)


def test_wilson_interval_matches_reference_value():
    # Wilson 95% interval for 8/10 is [0.4902, 0.9433] (Newcombe 1998, Table I).
    low, high = wilson_interval(8, 10)
    assert low == pytest.approx(0.4902, abs=1e-4)
    assert high == pytest.approx(0.9433, abs=1e-4)


@pytest.mark.parametrize('successes, n', [(0, 5), (5, 5), (3, 7)])
def test_wilson_interval_bounded(successes, n):
    low, high = wilson_interval(successes, n)
    assert 0.0 <= low <= successes / n <= high <= 1.0


def test_wilson_interval_rejects_empty():
    with pytest.raises(ValueError):
        wilson_interval(0, 0)


def test_newcombe_paired_interval_matches_reference_value():
    # Newcombe (1998), Table II example a=36, b=12, c=2, d=0: method 10 gives
    # [0.0569, 0.3404] for p1 - p2 = (b - c) / n. Here the first model's
    # exclusive wins are passed as candidate_only so the sign matches.
    low, high = newcombe_paired_interval(36, 2, 12, 0)
    assert low == pytest.approx(0.0569, abs=1e-4)
    assert high == pytest.approx(0.3404, abs=1e-4)


def test_paired_binary_test_mcnemar_b2_c8():
    baseline, candidate = _pairs(both=30, baseline_only=2, candidate_only=8, neither=10)

    result = paired_binary_test(baseline, candidate)

    assert result['n'] == 50
    assert result['b'] == 2
    assert result['c'] == 8
    assert result['both'] == 30
    assert result['neither'] == 10
    assert result['p_value'] == pytest.approx(56 / 1024)
    assert result['diff'] == pytest.approx(6 / 50)
    assert result['baseline_rate'] == pytest.approx(32 / 50)
    assert result['candidate_rate'] == pytest.approx(38 / 50)
    low, high = result['ci95']
    assert low < result['diff'] < high
    assert -1.0 <= low and high <= 1.0


def test_paired_binary_test_candidate_worse_has_large_p_value():
    baseline, candidate = _pairs(both=5, baseline_only=8, candidate_only=2, neither=5)

    result = paired_binary_test(baseline, candidate)

    assert result['diff'] < 0
    assert result['p_value'] == pytest.approx(binomial_upper_tail(2, 10))
    assert result['p_value'] > 0.9


def test_paired_binary_test_is_antisymmetric():
    baseline, candidate = _pairs(both=12, baseline_only=3, candidate_only=7, neither=4)

    forward = paired_binary_test(baseline, candidate)
    reverse = paired_binary_test(candidate, baseline)

    assert reverse['diff'] == pytest.approx(-forward['diff'])
    assert reverse['ci95'][0] == pytest.approx(-forward['ci95'][1])
    assert reverse['ci95'][1] == pytest.approx(-forward['ci95'][0])


def test_paired_binary_test_identical_outcomes():
    baseline, candidate = _pairs(both=6, baseline_only=0, candidate_only=0, neither=4)

    result = paired_binary_test(baseline, candidate)

    assert result['diff'] == 0
    assert result['p_value'] == 1.0
    low, high = result['ci95']
    assert low < 0 < high


def test_paired_binary_test_empty():
    result = paired_binary_test([], [])

    assert result['n'] == 0
    assert result['diff'] is None
    assert result['ci95'] is None
    assert result['p_value'] is None


def test_paired_binary_test_length_mismatch():
    with pytest.raises(ValueError):
        paired_binary_test([True], [True, False])


def test_sign_test_counts_and_p_value():
    result = sign_test([0.5, 0.2, -0.1, 0.0, 0.3])

    assert result == {
        'wins': 3,
        'losses': 1,
        'ties': 1,
        'p_value': pytest.approx(binomial_upper_tail(3, 4)),
    }


def test_paired_bootstrap_is_reproducible_with_seed():
    diffs = [0.2, -0.1, 0.4, 0.0, 0.3, 0.1, -0.2, 0.5]

    first = paired_bootstrap(diffs, seed=7)
    second = paired_bootstrap(diffs, seed=7)

    assert first == second
    assert first['n'] == 8
    assert first['diff'] == pytest.approx(sum(diffs) / len(diffs))
    low, high = first['ci95']
    assert low <= first['diff'] <= high
    assert first['seed'] == 7
    assert 0 < first['p_value'] <= 1


def test_paired_bootstrap_all_positive_has_minimal_p_value():
    result = paired_bootstrap([0.1] * 20, seed=1, resamples=999)

    assert result['p_value'] == pytest.approx(1 / 1000)
    assert result['ci95'] == [pytest.approx(0.1), pytest.approx(0.1)]
    assert result['sign_test']['wins'] == 20


def test_paired_bootstrap_ci_covers_true_mean_for_symmetric_noise():
    diffs = [math.sin(i) for i in range(200)]

    result = paired_bootstrap(diffs, seed=3)

    low, high = result['ci95']
    assert low < 0 < high
    assert result['p_value'] > 0.05


def test_paired_bootstrap_empty():
    result = paired_bootstrap([], seed=1)

    assert result['n'] == 0
    assert result['diff'] is None
    assert result['ci95'] is None
    assert result['p_value'] is None
    assert result['sign_test']['p_value'] is None
