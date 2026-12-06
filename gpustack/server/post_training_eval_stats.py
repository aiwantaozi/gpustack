"""Paired statistics for comparing two models on the same evaluation samples.

Every function here is pure: it takes per-sample scores that are already aligned
(index ``i`` of both inputs refers to the same prompt) and returns a plain dict
that can be stored in a JSON summary. Callers are responsible for restricting
the inputs to samples that both models scored successfully.

Conventions shared by all results:

* ``diff`` is always ``candidate - baseline``; positive means the candidate is
  better.
* ``ci95`` is a ``[low, high]`` pair, or ``None`` when there are no pairs.
* ``p_value`` is one-sided for the alternative "candidate is better than
  baseline", or ``None`` when there are no pairs.
"""

import math
import random
from typing import Dict, List, Optional, Sequence, Tuple

Z_95 = 1.959963984540054
DEFAULT_BOOTSTRAP_RESAMPLES = 2000
DEFAULT_BOOTSTRAP_SEED = 20240531


def _round(value: Optional[float], digits: int = 6) -> Optional[float]:
    if value is None:
        return None
    return round(float(value), digits)


def binomial_upper_tail(k: int, n: int) -> float:
    """Return ``P(X >= k)`` for ``X ~ Binomial(n, 0.5)``.

    Args:
        k: Observed number of successes.
        n: Number of trials.

    Returns:
        The exact upper tail probability, clamped to ``[0, 1]``.
    """
    if n <= 0 or k <= 0:
        return 1.0
    if k > n:
        return 0.0
    tail = sum(math.comb(n, i) for i in range(k, n + 1))
    return min(1.0, tail / float(2**n))


def wilson_interval(successes: int, n: int, z: float = Z_95) -> Tuple[float, float]:
    """Wilson score interval for a binomial proportion.

    Args:
        successes: Number of successes.
        n: Number of trials; must be positive.
        z: Normal quantile for the confidence level.

    Returns:
        ``(low, high)`` bounds within ``[0, 1]``.
    """
    if n <= 0:
        raise ValueError('n must be positive')
    p = successes / n
    z2 = z * z
    denom = 1 + z2 / n
    center = (p + z2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def newcombe_paired_interval(
    both: int, baseline_only: int, candidate_only: int, neither: int, z: float = Z_95
) -> Tuple[float, float]:
    """Newcombe (1998, method 10) interval for a paired difference of proportions.

    The difference is ``p_candidate - p_baseline`` where both proportions are
    measured on the same ``n`` pairs. The interval combines the Wilson score
    intervals of the two marginal proportions and corrects for the correlation
    between them.

    Args:
        both: Pairs where both models are correct.
        baseline_only: Pairs where only the baseline is correct.
        candidate_only: Pairs where only the candidate is correct.
        neither: Pairs where neither model is correct.
        z: Normal quantile for the confidence level.

    Returns:
        ``(low, high)`` bounds within ``[-1, 1]``.
    """
    n = both + baseline_only + candidate_only + neither
    if n <= 0:
        raise ValueError('at least one pair is required')
    p_base = (both + baseline_only) / n
    p_cand = (both + candidate_only) / n
    l_base, u_base = wilson_interval(both + baseline_only, n, z)
    l_cand, u_cand = wilson_interval(both + candidate_only, n, z)

    row_base_ok = both + baseline_only
    row_base_bad = candidate_only + neither
    col_cand_ok = both + candidate_only
    col_cand_bad = baseline_only + neither
    denom = row_base_ok * row_base_bad * col_cand_ok * col_cand_bad
    phi = 0.0
    if denom > 0:
        phi = (both * neither - baseline_only * candidate_only) / math.sqrt(denom)

    diff = p_cand - p_base
    lower_radicand = (
        (p_cand - l_cand) ** 2
        - 2 * phi * (p_cand - l_cand) * (u_base - p_base)
        + (u_base - p_base) ** 2
    )
    upper_radicand = (
        (u_cand - p_cand) ** 2
        - 2 * phi * (u_cand - p_cand) * (p_base - l_base)
        + (p_base - l_base) ** 2
    )
    low = diff - math.sqrt(max(0.0, lower_radicand))
    high = diff + math.sqrt(max(0.0, upper_radicand))
    return max(-1.0, low), min(1.0, high)


def paired_binary_test(baseline: List[bool], candidate: List[bool]) -> Dict:
    """Compare two models' pass/fail outcomes on the same samples.

    Uses the exact McNemar test (a binomial test on the discordant pairs) for
    the one-sided alternative "candidate is better", and the Newcombe paired
    interval for the 95% confidence interval of the accuracy difference.

    Args:
        baseline: Per-sample pass/fail for the baseline model.
        candidate: Per-sample pass/fail for the candidate model, aligned with
            ``baseline``.

    Returns:
        A dict with ``method``, ``n`` (pairs), ``b`` (baseline-only correct),
        ``c`` (candidate-only correct), ``both``, ``neither``,
        ``baseline_rate``, ``candidate_rate``, ``diff`` (candidate minus
        baseline accuracy), ``ci95`` and ``p_value``.

    Raises:
        ValueError: If the two inputs differ in length.
    """
    if len(baseline) != len(candidate):
        raise ValueError('baseline and candidate must have the same length')
    n = len(baseline)
    both = baseline_only = candidate_only = neither = 0
    for base_ok, cand_ok in zip(baseline, candidate):
        if base_ok and cand_ok:
            both += 1
        elif base_ok:
            baseline_only += 1
        elif cand_ok:
            candidate_only += 1
        else:
            neither += 1
    result: Dict = {
        'method': 'mcnemar_exact_newcombe',
        'n': n,
        'b': baseline_only,
        'c': candidate_only,
        'both': both,
        'neither': neither,
        'baseline_rate': None,
        'candidate_rate': None,
        'diff': None,
        'ci95': None,
        'p_value': None,
    }
    if n == 0:
        return result
    low, high = newcombe_paired_interval(both, baseline_only, candidate_only, neither)
    result.update(
        {
            'baseline_rate': _round((both + baseline_only) / n),
            'candidate_rate': _round((both + candidate_only) / n),
            'diff': _round((candidate_only - baseline_only) / n),
            'ci95': [_round(low), _round(high)],
            'p_value': _round(
                binomial_upper_tail(candidate_only, baseline_only + candidate_only),
                10,
            ),
        }
    )
    return result


def sign_test(diffs: Sequence[float]) -> Dict:
    """One-sided exact sign test for "candidate is better" on paired diffs.

    Args:
        diffs: Per-sample ``candidate - baseline`` differences.

    Returns:
        A dict with ``wins``, ``losses``, ``ties`` and ``p_value``; ties are
        dropped from the test.
    """
    wins = sum(1 for d in diffs if d > 0)
    losses = sum(1 for d in diffs if d < 0)
    ties = len(diffs) - wins - losses
    p_value = None
    if diffs:
        p_value = _round(binomial_upper_tail(wins, wins + losses), 10)
    return {'wins': wins, 'losses': losses, 'ties': ties, 'p_value': p_value}


def paired_bootstrap(
    diffs: Sequence[float],
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
) -> Dict:
    """Percentile bootstrap of the mean paired difference.

    The resampling is driven by ``random.Random(seed)`` so a given input and
    seed always produce the same interval and p-value.

    Args:
        diffs: Per-sample ``candidate - baseline`` score differences.
        seed: Seed for the resampling generator.
        resamples: Number of bootstrap resamples.

    Returns:
        A dict with ``method``, ``n``, ``diff`` (mean difference), ``ci95``
        (2.5th and 97.5th percentiles of the resampled means), ``p_value``
        (one-sided, ``(1 + #{resampled mean <= 0}) / (resamples + 1)``),
        ``seed``, ``resamples`` and ``sign_test``.
    """
    values = [float(d) for d in diffs]
    n = len(values)
    result: Dict = {
        'method': 'paired_bootstrap',
        'n': n,
        'diff': None,
        'ci95': None,
        'p_value': None,
        'seed': seed,
        'resamples': resamples,
        'sign_test': sign_test(values),
    }
    if n == 0:
        return result
    mean = sum(values) / n
    if resamples <= 0:
        result['diff'] = _round(mean)
        return result
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(resamples))
    not_better = sum(1 for m in means if m <= 0)
    result.update(
        {
            'diff': _round(mean),
            'ci95': [
                _round(_percentile(means, 0.025)),
                _round(_percentile(means, 0.975)),
            ],
            'p_value': _round((1 + not_better) / (resamples + 1), 10),
        }
    )
    return result


def compare_paired_scores(
    baseline: Sequence[float],
    candidate: Sequence[float],
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> Dict:
    """Compare one metric between two models on samples both of them scored.

    Scores that are all exactly 0 or 1 are treated as pass/fail and use
    :func:`paired_binary_test`; any other scores use :func:`paired_bootstrap`
    with its embedded sign test.

    Args:
        baseline: Baseline scores, aligned with ``candidate``.
        candidate: Candidate scores for the same samples.
        seed: Bootstrap seed for continuous scores.

    Returns:
        A dict with ``kind`` (``binary`` or ``continuous``), ``method``,
        ``paired_cases``, ``baseline_mean``, ``candidate_mean``, ``diff``,
        ``ci95``, ``p_value``, ``wins``, ``losses``, ``ties`` and, for
        continuous scores, ``sign_test_p_value``.

    Raises:
        ValueError: If the two inputs differ in length.
    """
    if len(baseline) != len(candidate):
        raise ValueError('baseline and candidate must have the same length')
    n = len(baseline)
    means = {
        'baseline_mean': _round(sum(baseline) / n) if n else None,
        'candidate_mean': _round(sum(candidate) / n) if n else None,
    }
    if all(value in (0, 1) for value in (*baseline, *candidate)):
        test = paired_binary_test(
            [bool(value) for value in baseline], [bool(value) for value in candidate]
        )
        return {
            'kind': 'binary',
            'method': test['method'],
            'paired_cases': n,
            **means,
            'diff': test['diff'],
            'ci95': test['ci95'],
            'p_value': test['p_value'],
            'wins': test['c'],
            'losses': test['b'],
            'ties': test['both'] + test['neither'],
        }
    test = paired_bootstrap(
        [cand - base for base, cand in zip(baseline, candidate)], seed=seed
    )
    signs = test['sign_test']
    return {
        'kind': 'continuous',
        'method': test['method'],
        'paired_cases': n,
        **means,
        'diff': test['diff'],
        'ci95': test['ci95'],
        'p_value': test['p_value'],
        'sign_test_p_value': signs['p_value'],
        'wins': signs['wins'],
        'losses': signs['losses'],
        'ties': signs['ties'],
    }


def _percentile(sorted_values: List[float], q: float) -> float:
    """Linear-interpolated percentile of an already sorted list."""
    if not sorted_values:
        raise ValueError('sorted_values must not be empty')
    pos = (len(sorted_values) - 1) * q
    lower = math.floor(pos)
    upper = math.ceil(pos)
    if lower == upper:
        return sorted_values[int(pos)]
    weight = pos - lower
    return sorted_values[lower] * (1 - weight) + sorted_values[upper] * weight
