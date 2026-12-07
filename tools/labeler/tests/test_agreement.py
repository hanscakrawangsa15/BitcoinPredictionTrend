import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import agreement

NAN = np.nan


def test_identical_raters_give_alpha_one():
    m = np.array([[0, 0], [1, 1], [2, 2], [3, 3]], float)
    assert agreement.alpha(m, "interval") == pytest.approx(1.0)


def test_constant_shift_hand_computed_interval_alpha():
    # A=[1,2,3,4], B=[2,3,4,5]: Do = 1, De = 192/56 -> alpha = 1 - 56/192
    m = np.array([[1, 2], [2, 3], [3, 4], [4, 5]], float)
    assert agreement.alpha(m, "interval") == pytest.approx(1 - 56 / 192)


def test_units_with_a_single_rating_are_ignored_and_missing_is_allowed():
    m = np.array([[1, 2, NAN], [2, 3, NAN], [3, 4, NAN], [4, 5, NAN], [9, NAN, NAN]], float)
    assert agreement.alpha(m, "interval") == pytest.approx(1 - 56 / 192)


def _alpha_by_coincidence_matrix(m, metric):
    """Pembanding independen: definisi Krippendorff lewat matriks koinsiden, tanpa rumus jumlah tertutup."""
    import itertools
    from collections import Counter
    co = Counter()
    for r in m:
        v = [x for x in r if x == x]
        for i, j in itertools.permutations(range(len(v)), 2) if len(v) >= 2 else []:
            co[(v[i], v[j])] += 1 / (len(v) - 1)
    n = sum(co.values())
    nc = Counter()
    for (x, _), w in co.items():
        nc[x] += w
    d = (lambda x, y: float(x != y)) if metric == "nominal" else (lambda x, y: float(x - y) ** 2)
    do = sum(w * d(x, y) for (x, y), w in co.items()) / n
    de = sum(nc[x] * nc[y] * d(x, y) for x in nc for y in nc) / (n * (n - 1))
    return 1 - do / de


@pytest.mark.parametrize("metric", ["interval", "nominal"])
def test_alpha_matches_independent_coincidence_matrix_with_missing_values(metric):
    rng = np.random.RandomState(3)
    m = rng.randint(-4, 5, size=(40, 3)).astype(float)
    m[rng.rand(40, 3) < 0.3] = np.nan
    assert agreement.alpha(m, metric) == pytest.approx(_alpha_by_coincidence_matrix(m, metric))


def test_no_variation_or_too_little_data_returns_nan():
    assert np.isnan(agreement.alpha(np.array([[1, 1], [1, 1]], float), "interval"))
    assert np.isnan(agreement.alpha(np.array([[1, NAN], [2, NAN]], float), "interval"))


def test_bootstrap_ci_brackets_estimate_and_is_reproducible():
    rng = np.random.RandomState(0)
    base = rng.randint(-5, 6, size=60).astype(float)
    m = np.c_[base, base + rng.randint(-2, 3, size=60)]
    est = agreement.alpha(m, "interval")
    lo, hi = agreement.alpha_ci(m, "interval", n_boot=300, seed=1)
    assert lo <= est <= hi and (lo, hi) == agreement.alpha_ci(m, "interval", n_boot=300, seed=1)


def test_to3_matches_dead_zone_used_elsewhere():
    assert agreement.to3(np.array([0.5, -0.5, 1, -1, 5, NAN])).tolist()[:5] == [0, 0, 1, -1, 1]


def test_three_rater_lines_report_each_pool_and_skip_missing_raters():
    gold = {i: v for i, v in enumerate([-3, -1, 0, 2, 4, 6, 1, -2, 3, 5, -4, 2])}
    blind = {i: v + 1 for i, v in gold.items()}
    guest = {i: v - 1 for i, v in gold.items() if i < 10}
    lines = agreement.three_rater_lines(gold, blind, {"ABCDEFGH": guest}, n_boot=50)
    text = "\n".join(lines)
    assert "Anda (asli) + tamu" in text and "Anda (asli) + Anda (buta)" in text and "semua penilai" in text
    assert "alpha" in text and "3 kelas" in text
    assert agreement.three_rater_lines(gold, {}, {}, n_boot=10) == []                   # tanpa tamu: tidak ada baris


def test_pool_with_fewer_than_ten_shared_items_is_not_reported():
    gold = {i: float(i) for i in range(12)}
    assert agreement.three_rater_lines(gold, {}, {"ABCDEFGH": {0: 1.0, 1: 2.0, 2: 3.0}}, n_boot=10) == []
