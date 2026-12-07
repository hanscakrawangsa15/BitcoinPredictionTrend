"""Kesepakatan antar penilai: Krippendorff alpha (boleh banyak penilai dan nilai hilang), dengan selang bootstrap per judul.

Matriks: satu baris per judul, satu kolom per penilai, NaN bila penilai tidak menilai judul itu.
Metrik interval (selisih kuadrat) dipakai untuk skala -10..+10; metrik nominal dipakai untuk 3 kelas (negatif / netral / positif).
"""
import numpy as np

DEAD = 1.0       # netral = |nilai| < 1, sama dengan analisis lain di proyek ini


def to3(v):
    v = np.asarray(v, float)
    return np.where(np.isnan(v), np.nan, np.where(v >= DEAD, 1.0, np.where(v <= -DEAD, -1.0, 0.0)))


def alpha(matrix, metric="interval"):
    """alpha = 1 - Do/De. Hanya judul dengan >= 2 penilaian yang ikut. Mengembalikan NaN bila tak ada variasi atau data terlalu sedikit."""
    m = np.asarray(matrix, float)
    units = [r[~np.isnan(r)] for r in m]
    units = [u for u in units if len(u) >= 2]
    n = sum(len(u) for u in units)
    if n < 2:
        return float("nan")

    def pair_sum(v):                                    # jumlah delta^2 atas pasangan berurutan i != j
        if metric == "interval":
            return 2 * len(v) * float((v ** 2).sum()) - 2 * float(v.sum()) ** 2
        _, cnt = np.unique(v, return_counts=True)
        return len(v) ** 2 - float((cnt ** 2).sum())

    do = sum(pair_sum(u) / (len(u) - 1) for u in units) / n
    de = pair_sum(np.concatenate(units)) / (n * (n - 1))
    return float("nan") if de == 0 else 1.0 - do / de


def alpha_ci(matrix, metric="interval", n_boot=2000, seed=0):
    """Selang 95% persentil; judul diambil ulang dengan pengembalian."""
    m = np.asarray(matrix, float)
    rng = np.random.RandomState(seed)
    vals = [alpha(m[rng.randint(0, len(m), len(m))], metric) for _ in range(n_boot)]
    vals = [v for v in vals if v == v]
    return (float("nan"), float("nan")) if len(vals) < 10 else tuple(np.percentile(vals, [2.5, 97.5]))


def _matrix(columns):
    """columns: {nama: {row_id: nilai}} -> (matriks, daftar row_id); hanya judul yang dinilai >= 2 penilai."""
    ids = sorted({i for col in columns.values() for i in col})
    m = np.array([[col.get(i, np.nan) for col in columns.values()] for i in ids], float).reshape(len(ids), len(columns))
    keep = (~np.isnan(m)).sum(axis=1) >= 2
    return m[keep], [i for i, k in zip(ids, keep) if k]


def three_rater_lines(gold, blind, guests, n_boot=2000):
    """Baris laporan: gold (label asli Anda), blind (label buta Anda), guests {kode: {row_id: nilai}}; semuanya {row_id: nilai}."""
    if not guests:
        return []
    f = lambda x: "–" if x != x else f"{x:.2f}".replace(".", ",")
    pools = [("Anda (asli) + tamu", {"asli": gold, **{k: v for k, v in guests.items()}})]
    if blind:
        pools.append(("Anda (asli) + Anda (buta)", {"asli": gold, "buta": blind}))
        pools.append(("semua penilai (Anda asli, Anda buta, tamu)", {"asli": gold, "buta": blind, **guests}))
    lines = ["Krippendorff alpha (selang 95% bootstrap per judul):"]
    for nama, cols in pools:
        m, ids = _matrix(cols)
        if len(ids) < 10:
            continue
        a, (lo, hi) = alpha(m, "interval"), alpha_ci(m, "interval", n_boot)
        a3, (lo3, hi3) = alpha(to3(m), "nominal"), alpha_ci(to3(m), "nominal", n_boot)
        lines.append(f"  {nama} ({len(cols)} penilai, {len(ids)} judul): alpha skala -10..+10 {f(a)} [{f(lo)}; {f(hi)}] | alpha 3 kelas {f(a3)} [{f(lo3)}; {f(hi3)}]")
    return lines if len(lines) > 1 else []
