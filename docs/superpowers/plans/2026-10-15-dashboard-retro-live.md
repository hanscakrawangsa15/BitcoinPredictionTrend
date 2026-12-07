# Dashboard Retrospektif dan Penjelasan Live — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Menambah halaman `/retrospektif` (ulang-putar periode uji dengan prediksi Model F, berita, kontribusi fitur, keandalan, dan narasi) serta panel penjelasan yang sama pada halaman Prediksi (live).

**Architecture:** Skrip `scripts/build_retro.py` menyusun ulang tabel notebook dari data scrap lokal, menjalankan model terekspor, memeriksa paritas dengan tabel notebook, lalu menulis JSON statis. Logika penjelasan murni ada di `app/explain.py` (dipakai skrip dan job harian). Frontend memakai modul panel bersama (`static/js/panels.js`) untuk halaman retrospektif dan live. Job harian menyimpan blok `explain` pada `latest.json`.

**Tech Stack:** Python 3.12, FastAPI, pandas, scikit-learn, Keras (model terekspor), anthropic (Claude Haiku 4.5), pytest + Playwright; frontend ES modules, lightweight-charts 4.2.0 (sudah ada).

**Spec:** `docs/superpowers/specs/2026-10-15-dashboard-retro-live-design.md` (melanjutkan `2026-10-15-bitcoin-web-design.md`).

Semua jalur relatif terhadap `/home/hans/Dokumen/Semester 7 Sisfor/Bitcoin Prediction/webapp` (selanjutnya `webapp/`) kecuali disebut lain. Repo git ada di `webapp/`. Aktifkan venv: `source .venv/bin/activate`. Ledger kemajuan: `webapp/.superpowers/sdd/progress.md` (tambahkan bagian baru untuk rencana ini).

## Global Constraints

- Python 3.12 di `webapp/.venv`; tidak menambah dependensi baru.
- Tabel disusun ulang **persis** seperti notebook (10): split kronologis 70/15/15 dengan `round`, rentang `2018-02-01..2026-04-30`, jendela 20 hari dibentuk **di dalam split uji**, RobustScaler terekspor + klip ±5, Fear & Greed hanya dibagi 100, keputusan `prob > THRESHOLD_OPTIMAL`.
- `news_sentiment` = rata-rata 3 skor prompt; NaN pada hari tanpa berita bersih; `ffill(limit=2)`; lalu 0.
- **Paritas wajib:** akurasi dan F1-weighted Model F hasil hitung ulang harus berada dalam 0,002 dari baris Model F di `content/ablation.json`; selain itu pembangunan berhenti dengan `ParityError` kecuali `--allow-mismatch` (dan hasilnya tercatat di `series.json` pada `parity.verified`).
- Kontribusi fitur: seluruh jendela satu fitur diganti median data latih; `Δ = 100 × (p − p_diganti)` (poin persentase).
- Narasi hanya memakai blok fakta; **tidak pernah** menampilkan teks LLM yang gagal validator; kegagalan 3 kali → template. Narasi wajib memuat kalimat "belum terbukti lebih baik dari tebakan acak" dan "bukan saran investasi".
- Halaman retrospektif selalu menampilkan label "Simulasi retrospektif: data uji, bukan prediksi masa depan".
- Teks UI Bahasa Indonesia; angka format `id-ID`; token warna CSS yang sudah ada (`--gold`, `--up`, `--down`); semua data tampil lewat `textContent` (tanpa `innerHTML`).
- Kunci API hanya dari environment; tes tidak boleh menyentuh jaringan atau Anthropic (klien tiruan).
- Cakupan: horizon 1 hari saja.

## Review Focus

Masukan yang tidak disebut spec tetapi paling mungkin merusak; tiap baris punya tes di task pemiliknya:

1. **Paritas gagal tidak boleh diam-diam menerbitkan data.** `build_outputs` melempar `ParityError` (angka kedua pihak dalam pesan) dan tidak menulis berkas. (Task 4, 5)
2. **Narasi LLM yang mengarang angka atau memberi saran beli/jual** tidak boleh sampai ke halaman. Validator menolak, template menggantikan. (Task 3)
3. **Hari tanpa berita** tampil jujur: tanpa skor yang dikarang, diberi keterangan forward-fill/0. (Task 4, 7)
4. **Parameter tanggal** pada `/api/retro/day/{date}` tidak boleh membaca berkas lain (path traversal) dan harus 404 untuk tanggal tak dikenal. (Task 6)
5. **Kegagalan penjelasan pada job harian** (LLM mati, statistik latih hilang) tidak boleh menggagalkan atau menunda prediksi harian. (Task 8)

---

### Task 1: Skor sentimen per prompt, log berita, dan hook opsional pada job

**Files:**
- Modify: `app/sentiment.py`, `app/store.py`, `app/jobs.py`
- Test: `tests/test_sentiment.py`, `tests/test_store.py`, `tests/test_jobs.py`

**Interfaces:**
- Produces: `sentiment.daily_sentiment_detail(client, headlines, sleep=time.sleep) -> dict | None` dengan kunci `pemahaman, detail, bullbear` (int) dan `mean` (float); `None` bila `headlines` kosong. `daily_sentiment` tetap mengembalikan rata-rata (atau `None`).
- Produces: `store.append_news(live_dir, day: date, titles: list, scores: dict | None)`, `store.read_news_entry(live_dir, day: date) -> {"titles": list, "scores": dict | None} | None` (berkas `news_log.json`, atomik).
- Produces: `jobs.Deps` mendapat dua field opsional di akhir: `score_detail: Callable[[list], dict | None] | None = None` dan `explainer: Callable[[dict], dict | None] | None = None`.
- `ensure_sentiment(live_dir, days, fetch_headlines, score, score_detail=None)`: bila `score_detail` ada, ia dipakai (bukan `score`), `raw = detail["mean"]`, dan `append_news(live_dir, day, heads[:5], detail)` dipanggil untuk hari yang punya berita.

- [ ] **Step 1: Tulis tes (gagal dulu)**

Tambahkan ke `tests/test_sentiment.py`:
```python
def test_daily_detail_returns_scores_and_mean():
    from app.sentiment import daily_sentiment_detail
    c = FakeClient(["6", "3", "0"])
    d = daily_sentiment_detail(c, ["Bitcoin rises"], sleep=no_sleep)
    assert d == {"pemahaman": 6, "detail": 3, "bullbear": 0, "mean": pytest.approx(3.0)}


def test_daily_detail_none_for_empty_headlines():
    from app.sentiment import daily_sentiment_detail
    c = FakeClient([])
    assert daily_sentiment_detail(c, [], sleep=no_sleep) is None and c.prompts == []
```

Tambahkan ke `tests/test_store.py`:
```python
def test_news_log_roundtrip(tmp_path):
    from app.store import append_news, read_news_entry
    scores = {"pemahaman": 1, "detail": 2, "bullbear": 3, "mean": 2.0}
    append_news(tmp_path, date(2026, 10, 14), ["a", "b"], scores)
    append_news(tmp_path, date(2026, 10, 13), ["c"], None)
    assert read_news_entry(tmp_path, date(2026, 10, 14)) == {"titles": ["a", "b"], "scores": scores}
    assert read_news_entry(tmp_path, date(2026, 10, 13))["scores"] is None
    assert read_news_entry(tmp_path, date(2026, 1, 1)) is None
```

Tambahkan ke `tests/test_jobs.py`:
```python
def test_score_detail_logs_titles_and_prompt_scores(tmp_path):
    from app.store import read_news_entry
    deps, calls = make_deps(tmp_path, headlines=lambda d: [f"t{i}" for i in range(7)])
    deps.score_detail = lambda h: {"pemahaman": 4, "detail": 2, "bullbear": 0, "mean": 2.0}
    latest = run_daily(deps)
    e = read_news_entry(deps.live_dir, date(2026, 10, 14))
    assert e["titles"] == ["t0", "t1", "t2", "t3", "t4"] and e["scores"]["mean"] == 2.0   # hanya 5 judul pertama
    assert calls["score"] == []                                                           # score tidak dipanggil bila score_detail ada
    assert latest["inputs"]["news_sentiment_raw"] == 2.0
```

Run: `pytest tests/test_sentiment.py tests/test_store.py tests/test_jobs.py -q` → Expected: 4 FAIL (impor/atribut belum ada).

- [ ] **Step 2: Implementasi**

`app/sentiment.py` — ganti `daily_sentiment` dengan:
```python
def daily_sentiment_detail(client, headlines: list, sleep=time.sleep):
    if not headlines:
        return None
    scores = {k: score_one(client, k, headlines, sleep) for k in KINDS}
    return {**scores, "mean": sum(scores.values()) / len(KINDS)}


def daily_sentiment(client, headlines: list, sleep=time.sleep):
    d = daily_sentiment_detail(client, headlines, sleep)
    return None if d is None else d["mean"]
```

`app/store.py` — tambahkan di akhir berkas:
```python
def _news_path(live_dir) -> Path:
    return Path(live_dir) / "news_log.json"


def append_news(live_dir, day: date, titles: list, scores) -> None:
    log = read_json(_news_path(live_dir), {})
    log[day.isoformat()] = {"titles": list(titles), "scores": scores}
    atomic_write_json(_news_path(live_dir), log)


def read_news_entry(live_dir, day: date):
    return read_json(_news_path(live_dir), {}).get(day.isoformat())
```

`app/jobs.py` — (a) impor: ubah baris impor store menjadi
```python
from .store import (append_news, append_sentiment, atomic_write_json, evaluate_history, frame_to_columns,
                    load_sentiment_log, read_json, upsert_history)
```
(b) tambahkan dua field di akhir `Deps`:
```python
    score_detail: Optional[Callable[[list], Optional[dict]]] = None
    explainer: Optional[Callable[[dict], Optional[dict]]] = None
```
(c) ganti `ensure_sentiment` seluruhnya:
```python
def ensure_sentiment(live_dir: Path, days: list, fetch_headlines, score, score_detail=None) -> pd.DataFrame:
    log = load_sentiment_log(live_dir)
    for day in days:
        ts = pd.Timestamp(day)
        if ts in log.index:
            continue
        heads = fetch_headlines(day)
        detail = score_detail(heads) if (score_detail and heads) else None
        if detail is not None:
            raw = detail["mean"]
        else:
            raw = score(heads) if heads else None
        append_sentiment(live_dir, day, raw, len(heads))
        if heads:
            append_news(live_dir, day, heads[:5], detail)
        log.loc[ts, "raw"] = np.nan if raw is None else raw
        log.loc[ts, "count"] = len(heads)
    return log.sort_index()
```
(d) di `run_daily`, ubah pemanggilan menjadi `sent = ensure_sentiment(live, days, deps.fetch_headlines, deps.score, deps.score_detail)`.

- [ ] **Step 3: Jalankan tes**

Run: `pytest -q -m "not e2e"` → Expected: semua PASS (tes lama tetap lolos karena field baru opsional).

- [ ] **Step 4: Commit**

```bash
git add -A && git commit -m "feat: skor sentimen per prompt, log berita, hook opsional pada job"
```

---

### Task 2: Inti penjelasan — kontribusi fitur, keandalan, fitur terformat, blok fakta

**Files:**
- Create: `app/explain.py`, `tests/test_explain.py`

**Interfaces:**
- Consumes: `app.inference.FEATURE_ORDER` (13 nama fitur), `app.config.CLIP_VAL`.
- Produces (di `app/explain.py`):
  - `FEATURE_LABELS: dict[str, str]`, `date_id(iso: str) -> str` ("16 Februari 2026"), `_id(x, d=0, sign=False) -> str` (format Indonesia).
  - `replacement_vector(stats, scaler=None) -> np.ndarray(13,) float32`: 12 nilai pertama = median latih dalam ruang terskala (0 bila `scaler=None`), ke-13 = median Fear & Greed terskala (`stats["quantiles"]["fear_greed_index_scaled"][50]`).
  - `contributions_batch(model, X, replace) -> np.ndarray (n, 13)` (poin persentase; `model.predict(X, verbose=0)` dipakai).
  - `rank_contributions(deltas_row) -> list[{"feature","label","delta_pp"}]` terurut turun menurut `|delta_pp|`.
  - `wilson(k, n, z=1.96) -> (lo, hi)` (`(0.0, 1.0)` bila `n == 0`).
  - `level_cuts(margins) -> [t1, t2]` (tersil), `level_of(margin, cuts) -> "rendah"|"sedang"|"tinggi"`.
  - `reliability_table(prob, threshold, correct, cuts=None) -> list[{"level","n","accuracy","ci_lo","ci_hi","includes_chance"}]` urutan rendah, sedang, tinggi.
  - `feature_rows(values: dict, stats) -> list[{"feature","label","value","value_text","percentile","category","outside_train_range"}]` (urutan `FEATURE_ORDER`).
  - `build_facts(rec, auc=None) -> dict` dan `facts_text(facts) -> str`. `rec` = dict dengan `date, target_date, prob, threshold, level, features, contributions`.
- Format `stats`: `{"quantiles": {fitur: [101 nilai mentah, persentil 0..100]}}`.

- [ ] **Step 1: Tulis tes (gagal dulu)**

`tests/test_explain.py`:
```python
import numpy as np
import pytest
from sklearn.preprocessing import RobustScaler

from app.explain import (FEATURE_LABELS, build_facts, contributions_batch, date_id, facts_text, feature_rows,
                         level_cuts, level_of, rank_contributions, reliability_table, replacement_vector, wilson)
from app.inference import FEATURE_ORDER


class OneFeatureModel:
    """prob = 0.5 + 0.1 * rata-rata fitur ke-j sepanjang jendela (hanya satu fitur berpengaruh)."""
    def __init__(self, j):
        self.j = j

    def predict(self, X, verbose=0):
        return (0.5 + 0.1 * X[:, :, self.j].mean(axis=1))[:, None]


def stats():
    return {"quantiles": {f: np.round(np.linspace(0, 10, 101), 6).tolist() for f in FEATURE_ORDER}}


def test_only_the_influential_feature_has_nonzero_delta():
    j = FEATURE_ORDER.index("RSI14")
    X = np.full((2, 20, 13), 2.0, dtype="float32")
    d = contributions_batch(OneFeatureModel(j), X, replacement_vector(stats()))
    assert d.shape == (2, 13)
    # p0 = 0.5 + 0.2 = 0.7; RSI14 diganti median (5.0 pada stats uji, tanpa scaler: 0) -> 0.5; delta = 20
    assert d[0, j] == pytest.approx(20.0, abs=1e-4)
    assert np.allclose(np.delete(d, j, axis=1), 0.0)


def test_replacement_vector_without_scaler_is_zero_plus_fg_median():
    rep = replacement_vector(stats())
    assert rep.shape == (13,) and rep[:12].tolist() == [0.0] * 12 and rep[12] == pytest.approx(5.0)


def test_replacement_vector_with_scaler_maps_train_median_to_zero():
    rng = np.random.default_rng(0)
    import pandas as pd
    cols = list(FEATURE_ORDER[:12])
    df = pd.DataFrame(rng.normal(3, 2, (301, 12)), columns=cols)
    sc = RobustScaler().fit(df)
    st = {"quantiles": {f: [float(np.median(df[f]))] * 101 for f in cols}}
    st["quantiles"]["fear_greed_index_scaled"] = [0.4] * 101
    rep = replacement_vector(st, sc)
    assert np.allclose(rep[:12], 0.0, atol=1e-6) and rep[12] == pytest.approx(0.4)


def test_rank_contributions_sorted_by_abs_with_labels():
    rows = rank_contributions(np.array([1.0, -5.0, 3.0] + [0.0] * 10))
    assert [r["feature"] for r in rows[:3]] == [FEATURE_ORDER[1], FEATURE_ORDER[2], FEATURE_ORDER[0]]
    assert rows[0]["delta_pp"] == -5.0 and rows[0]["label"] == FEATURE_LABELS[FEATURE_ORDER[1]]
    assert len(rows) == 13


def test_wilson_reference_values():
    lo, hi = wilson(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-3) and hi == pytest.approx(0.5962, abs=1e-3)
    assert wilson(0, 0) == (0.0, 1.0)
    assert wilson(10, 10)[1] == pytest.approx(1.0, abs=1e-9)


def test_levels_and_reliability_table():
    margins = np.array([0.01, 0.02, 0.05, 0.06, 0.09, 0.10])
    cuts = level_cuts(margins)
    assert level_of(0.01, cuts) == "rendah" and level_of(0.05, cuts) == "sedang" and level_of(0.10, cuts) == "tinggi"
    thr = 0.4557
    prob = thr + np.array([0.01, -0.02, 0.05, -0.06, 0.09, -0.10])
    correct = np.array([True, False, True, True, False, True])
    tab = reliability_table(prob, thr, correct)
    assert [r["level"] for r in tab] == ["rendah", "sedang", "tinggi"]
    assert [r["n"] for r in tab] == [2, 2, 2]
    for r in tab:
        assert r["ci_lo"] <= r["accuracy"] <= r["ci_hi"] and isinstance(r["includes_chance"], bool)


def test_feature_rows_percentile_category_and_outside_range():
    vals = {f: 5.0 for f in FEATURE_ORDER}
    vals["RSI14"], vals["MA7"], vals["Vol_7"] = 11.0, -1.0, 1.0
    rows = {r["feature"]: r for r in feature_rows(vals, stats())}
    assert rows["MA30"]["percentile"] == 50 and rows["MA30"]["category"] == "sedang"
    assert rows["RSI14"]["outside_train_range"] is True and rows["RSI14"]["percentile"] == 100
    assert rows["RSI14"]["category"] == "tinggi"
    assert rows["MA7"]["outside_train_range"] is True and rows["MA7"]["percentile"] == 0
    assert rows["MA7"]["category"] == "rendah" and rows["Vol_7"]["percentile"] == 10
    assert all(r["value_text"] for r in rows.values())


def _rec(prob=0.5193, thr=0.4557):
    vals = {f: 5.0 for f in FEATURE_ORDER}
    deltas = np.zeros(13)
    deltas[FEATURE_ORDER.index("Vol_30")], deltas[FEATURE_ORDER.index("RSI14")] = 3.24, -2.1
    deltas[FEATURE_ORDER.index("MACD")] = 1.05
    return {"date": "2026-02-16", "target_date": "2026-02-17", "prob": prob, "threshold": thr, "level": "tinggi",
            "features": feature_rows(vals, stats()), "contributions": rank_contributions(deltas)}


def test_build_facts_and_text_are_formatted_in_indonesian():
    f = build_facts(_rec(), auc=0.52)
    assert f["date_id"] == "16 Februari 2026" == date_id("2026-02-16") and f["target_id"] == "17 Februari 2026"
    assert f["prob"] == "0,5193" and f["threshold"] == "0,4557" and f["margin"] == "0,0636"
    assert f["direction"] == "NAIK" and f["auc"] == "0,5200"
    assert [t["label"] for t in f["top"]] == [FEATURE_LABELS["Vol_30"], FEATURE_LABELS["RSI14"], FEATURE_LABELS["MACD"]]
    assert f["top"][0]["delta"] == "+3,2" and f["top"][1]["delta"] == "-2,1"
    txt = facts_text(f)
    assert "probabilitas naik (skor model): 0,5193" in txt and "tingkat keyakinan: tinggi" in txt
    assert build_facts(_rec(prob=0.40))["direction"] == "TURUN"
```

Run: `pytest tests/test_explain.py -q` → Expected: FAIL (`ModuleNotFoundError: app.explain`).

- [ ] **Step 2: Implementasi bagian pertama `app/explain.py`**

```python
"""Penjelasan prediksi: kontribusi fitur lokal, keandalan historis, blok fakta, narasi dan validatornya."""
import math

import numpy as np

from . import config
from .inference import FEATURE_ORDER

FEATURE_LABELS = {
    "daily_return": "Return harian", "MA7": "Rata-rata harga 7 hari", "MA30": "Rata-rata harga 30 hari",
    "MA90": "Rata-rata harga 90 hari", "Vol_7": "Volatilitas 7 hari", "Vol_30": "Volatilitas 30 hari",
    "RSI14": "RSI 14 hari", "MACD": "MACD", "MACD_Signal": "Sinyal MACD", "MACD_Histogram": "Histogram MACD",
    "BB_width": "Lebar Bollinger", "news_sentiment": "Sentimen berita", "fear_greed_index_scaled": "Fear & Greed Index",
}
MONTHS = ["Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli", "Agustus", "September", "Oktober",
          "November", "Desember"]


def _id(x, d=0, sign=False) -> str:
    s = f"{x:+,.{d}f}" if sign else f"{x:,.{d}f}"
    return s.replace(",", "§").replace(".", ",").replace("§", ".")


def date_id(iso: str) -> str:
    y, m, d = iso.split("-")
    return f"{int(d)} {MONTHS[int(m) - 1]} {y}"


def format_value(feature: str, v: float) -> str:
    if feature == "daily_return":
        return _id(v * 100, 2, sign=True) + "%"
    if feature in ("MA7", "MA30", "MA90"):
        return "US$" + _id(v, 0)
    if feature in ("MACD", "MACD_Signal", "MACD_Histogram"):
        return "US$" + _id(v, 1, sign=True)
    if feature in ("Vol_7", "Vol_30"):
        return _id(v * 100, 2) + "%"
    if feature == "RSI14":
        return _id(v, 1)
    if feature == "BB_width":
        return _id(v * 100, 1) + "%"
    if feature == "news_sentiment":
        return _id(v, 2, sign=True)
    if feature == "fear_greed_index_scaled":
        return _id(v * 100, 0) + " dari 100"
    return _id(v, 2)


def replacement_vector(stats, scaler=None) -> np.ndarray:
    q = stats["quantiles"]
    fg = q["fear_greed_index_scaled"][50]
    if scaler is None:
        head = np.zeros(12)
    else:
        import pandas as pd
        cols = list(FEATURE_ORDER[:12])
        row = pd.DataFrame([{c: q[c][50] for c in cols}])[cols]
        head = np.clip(scaler.transform(row)[0], -config.CLIP_VAL, config.CLIP_VAL)
    return np.concatenate([head, [fg]]).astype("float32")


def contributions_batch(model, X, replace) -> np.ndarray:
    X = np.asarray(X, dtype="float32")
    n = len(X)
    p0 = np.asarray(model.predict(X, verbose=0)).reshape(n)
    out = np.zeros((n, X.shape[2]))
    for j in range(X.shape[2]):
        Xr = X.copy()
        Xr[:, :, j] = replace[j]
        pj = np.asarray(model.predict(Xr, verbose=0)).reshape(n)
        out[:, j] = 100.0 * (p0 - pj)
    return out


def rank_contributions(deltas_row) -> list:
    rows = [{"feature": f, "label": FEATURE_LABELS[f], "delta_pp": round(float(d), 3)}
            for f, d in zip(FEATURE_ORDER, deltas_row)]
    return sorted(rows, key=lambda r: abs(r["delta_pp"]), reverse=True)


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, c - h), min(1.0, c + h))


LEVELS = ("rendah", "sedang", "tinggi")


def level_cuts(margins):
    q = np.quantile(np.asarray(margins, dtype=float), [1 / 3, 2 / 3])
    return [float(q[0]), float(q[1])]


def level_of(margin, cuts) -> str:
    return LEVELS[0] if margin <= cuts[0] else LEVELS[1] if margin <= cuts[1] else LEVELS[2]


def reliability_table(prob, threshold, correct, cuts=None) -> list:
    prob, correct = np.asarray(prob, dtype=float), np.asarray(correct, dtype=bool)
    margins = np.abs(prob - threshold)
    cuts = cuts or level_cuts(margins)
    lv = np.array([level_of(m, cuts) for m in margins])
    out = []
    for name in LEVELS:
        mask = lv == name
        n, k = int(mask.sum()), int(correct[mask].sum())
        lo, hi = wilson(k, n)
        out.append({"level": name, "n": n, "accuracy": (k / n if n else None),
                    "ci_lo": lo, "ci_hi": hi, "includes_chance": bool(lo <= 0.5 <= hi)})
    return out


def feature_rows(values: dict, stats) -> list:
    rows = []
    for f in FEATURE_ORDER:
        q = np.asarray(stats["quantiles"][f], dtype=float)
        v = float(values[f])
        pct = int(np.clip(np.searchsorted(q, v, side="right") - 1, 0, 100))
        cat = "rendah" if pct < 33.3 else "tinggi" if pct > 66.7 else "sedang"
        rows.append({"feature": f, "label": FEATURE_LABELS[f], "value": v, "value_text": format_value(f, v),
                     "percentile": pct, "category": cat,
                     "outside_train_range": bool(v < q[0] or v > q[-1])})
    return rows


def build_facts(rec: dict, auc=None) -> dict:
    feats = {r["feature"]: r for r in rec["features"]}
    top = []
    for c in rec["contributions"][:3]:
        f = feats[c["feature"]]
        top.append({"label": c["label"], "value_text": f["value_text"], "percentile": int(f["percentile"]),
                    "category": f["category"], "delta": _id(c["delta_pp"], 1, sign=True)})
    prob, thr = rec["prob"], rec["threshold"]
    return {"date": rec["date"], "date_id": date_id(rec["date"]),
            "target": rec["target_date"], "target_id": date_id(rec["target_date"]),
            "prob": _id(prob, 4), "threshold": _id(thr, 4), "margin": _id(abs(prob - thr), 4),
            "direction": "NAIK" if prob > thr else "TURUN", "level": rec.get("level"),
            "auc": _id(auc, 4) if auc is not None else None, "top": top}


def facts_text(f: dict) -> str:
    lines = [f"tanggal: {f['date_id']}", f"tanggal target: {f['target_id']}",
             f"probabilitas naik (skor model): {f['prob']}", f"ambang keputusan: {f['threshold']}",
             f"selisih terhadap ambang: {f['margin']}", f"prediksi: {f['direction']}"]
    if f["level"]:
        lines.append(f"tingkat keyakinan: {f['level']}")
    if f["auc"]:
        lines.append(f"AUC uji historis: {f['auc']}")
    lines.append("fitur teratas yang paling memengaruhi skor:")
    for i, t in enumerate(f["top"], 1):
        lines.append(f"{i}. {t['label']}: nilai {t['value_text']}, persentil {t['percentile']} terhadap data latih, "
                     f"kategori {t['category']}, pengaruh {t['delta']} poin persentase")
    return "\n".join(lines)
```

- [ ] **Step 3: Jalankan tes dan commit**

Run: `pytest tests/test_explain.py -q` → Expected: PASS.
```bash
git add -A && git commit -m "feat: inti penjelasan (kontribusi fitur, keandalan Wilson, fitur terformat, blok fakta)"
```

---

### Task 3: Narasi LLM — validator, template, dan pembangkit dengan percobaan ulang

**Files:**
- Modify: `app/explain.py` (tambahkan di akhir)
- Create: `tests/test_narrative.py`

**Interfaces:**
- Consumes: `build_facts`, `facts_text` (Task 2).
- Produces: `validate(text: str, facts: dict) -> list[str]` (daftar nama pemeriksaan yang gagal; kosong = lulus; nama: `tanggal_valid, angka_valid, skor_disebut, label_benar, fitur_disebut, kata_terlarang, disclaimer, keterbatasan, ketidakpastian, panjang`); `template_narrative(facts) -> str` (selalu lulus `validate`); `generate_narrative(client, facts, retries=3) -> {"text","source": "llm"|"template","attempts","temperature"}`; `MODEL = "claude-haiku-4-5"`.
- `client.messages.create(**kwargs)` mengembalikan objek dengan `.content[0].text` (antarmuka anthropic).

- [ ] **Step 1: Tulis tes (gagal dulu)**

`tests/test_narrative.py`:
```python
import numpy as np
import pytest

from app.explain import (build_facts, feature_rows, generate_narrative, rank_contributions, template_narrative,
                         validate)
from app.inference import FEATURE_ORDER


def _facts():
    stats = {"quantiles": {f: np.round(np.linspace(0, 10, 101), 6).tolist() for f in FEATURE_ORDER}}
    deltas = np.zeros(13)
    deltas[FEATURE_ORDER.index("Vol_30")], deltas[FEATURE_ORDER.index("RSI14")] = 3.24, -2.1
    deltas[FEATURE_ORDER.index("MACD")] = 1.05
    rec = {"date": "2026-02-16", "target_date": "2026-02-17", "prob": 0.5193, "threshold": 0.4557, "level": "tinggi",
           "features": feature_rows({f: 5.0 for f in FEATURE_ORDER}, stats), "contributions": rank_contributions(deltas)}
    return build_facts(rec, auc=0.52)


FACTS = _facts()
GOOD = template_narrative(FACTS)


def test_template_passes_every_check_by_construction():
    assert validate(GOOD, FACTS) == []
    assert 40 <= len(GOOD.split()) <= 170
    assert "belum terbukti lebih baik dari tebakan acak" in GOOD.lower() and "bukan saran investasi" in GOOD.lower()


@pytest.mark.parametrize("mutate,expected", [
    (lambda t: t.replace("16 Februari 2026", "17 Maret 2026"), "tanggal_valid"),
    (lambda t: t + " Peluangnya 87%.", "angka_valid"),
    (lambda t: t.replace("0,5193", "nilai tertentu"), "skor_disebut"),
    (lambda t: t.replace("prediksinya naik", "prediksinya turun"), "label_benar"),
    (lambda t: t.replace("Volatilitas 30 hari", "satu hal").replace("RSI 14 hari", "hal lain"), "fitur_disebut"),
    (lambda t: t + " Sebaiknya beli sekarang.", "kata_terlarang"),
    (lambda t: t.replace("Ini bukan saran investasi.", ""), "disclaimer"),
    (lambda t: t.replace("belum terbukti lebih baik dari tebakan acak", "cukup baik"), "keterbatasan"),
    (lambda t: t.replace("tidak pasti dan bisa keliru", "perlu dibaca hati-hati"), "ketidakpastian"),
    (lambda t: "Terlalu pendek.", "panjang"),
    (lambda t: t + " " + "kata " * 200, "panjang"),
])
def test_each_validator_rule_catches_its_violation(mutate, expected):
    assert expected in validate(mutate(GOOD), FACTS)


def test_tidak_pasti_is_not_flagged_as_forbidden_word():
    assert "kata_terlarang" not in validate(GOOD, FACTS)       # "tidak pasti" boleh, "pasti" sendirian tidak


class _Resp:
    def __init__(self, text):
        self.content = [type("B", (), {"text": text})()]


class FakeLLM:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), []
        self.messages = self

    def create(self, **kw):
        self.calls.append(kw)
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return _Resp(r)


def test_generate_retries_with_feedback_then_succeeds():
    llm = FakeLLM(["Teks pendek.", GOOD])
    out = generate_narrative(llm, FACTS)
    assert out["source"] == "llm" and out["attempts"] == 2 and out["text"] == GOOD and out["temperature"] == 0.1
    assert llm.calls[0]["temperature"] == 0.1 and llm.calls[0]["model"] == "claude-haiku-4-5"
    assert "PERBAIKI" in llm.calls[1]["messages"][0]["content"] and "panjang" in llm.calls[1]["messages"][0]["content"]
    assert "0,5193" in llm.calls[0]["messages"][0]["content"]               # blok fakta dikirim


def test_generate_falls_back_to_template_after_three_invalid():
    llm = FakeLLM(["salah", "salah lagi", "tetap salah"])
    out = generate_narrative(llm, FACTS)
    assert out["source"] == "template" and out["text"] == template_narrative(FACTS) and len(llm.calls) == 3


def test_generate_retries_without_temperature_when_api_rejects_it():
    llm = FakeLLM([RuntimeError("`temperature` is not supported for this model"), GOOD])
    out = generate_narrative(llm, FACTS)
    assert out["source"] == "llm" and out["temperature"] is None
    assert "temperature" in llm.calls[0] and "temperature" not in llm.calls[1]


def test_generate_survives_api_errors_and_never_returns_unvalidated_text():
    llm = FakeLLM([RuntimeError("500"), RuntimeError("500"), RuntimeError("500")])
    out = generate_narrative(llm, FACTS)
    assert out["source"] == "template" and validate(out["text"], FACTS) == []
```

Run: `pytest tests/test_narrative.py -q` → Expected: FAIL (`ImportError`).

- [ ] **Step 2: Implementasi (tambahkan di akhir `app/explain.py`)**

```python
import re

MODEL = "claude-haiku-4-5"

_MONTHS_RE = "|".join(MONTHS)
_DATE_RE = re.compile(rf"\b\d{{1,2}} (?:{_MONTHS_RE}) \d{{4}}\b")
_ISO_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_NUM_RE = re.compile(r"\d[\d.,]*\d|\d")
_FORBIDDEN_RE = re.compile(
    r"\b(?:beli|membeli|jual|menjual|buy|sell|dijamin|garansi|rekomendasi|sebaiknya)\b|(?<!tidak )\bpasti\b", re.I)
_UNCERTAIN = ("tidak pasti", "ketidakpastian", "bisa keliru", "dapat keliru", "mungkin keliru")

NARRATIVE_PROMPT = """Anda menulis penjelasan singkat dalam Bahasa Indonesia untuk investor ritel tentang satu prediksi arah harga Bitcoin dari sebuah model penelitian.

ATURAN KETAT:
- Gunakan HANYA informasi pada BLOK FAKTA. Tulis angka persis seperti tertulis di sana (jangan membulatkan, jangan menghitung ulang, jangan menambah angka baru).
- Sebut tanggal, probabilitas (skor model), arah prediksi (naik atau turun), dan sedikitnya dua dari tiga fitur teratas.
- Jangan menyatakan sebab-akibat; fitur hanya "paling memengaruhi skor model".
- Jangan mengajak membeli atau menjual, dan jangan memakai kata beli, jual, pasti, dijamin, garansi, rekomendasi, sebaiknya.
- Wajib menulis kalimat persis: "Model belum terbukti lebih baik dari tebakan acak" dan kalimat persis: "Ini bukan saran investasi."
- Akui bahwa hasil ini tidak pasti dan bisa keliru.
- Panjang 60 sampai 140 kata, satu paragraf.

BLOK FAKTA:
{facts}
{feedback}
Tulis penjelasannya sekarang."""


def validate(text: str, facts: dict) -> list:
    failed = []
    low = text.lower()
    allowed_dates = {facts["date_id"], facts["target_id"]}
    allowed_iso = {facts["date"], facts["target"]}
    if any(m not in allowed_dates for m in _DATE_RE.findall(text)) or \
            any(m not in allowed_iso for m in _ISO_RE.findall(text)):
        failed.append("tanggal_valid")
    allowed_nums = set(_NUM_RE.findall(facts_text(facts)))
    if any(n not in allowed_nums for n in _NUM_RE.findall(text)):
        failed.append("angka_valid")
    if facts["prob"] not in text:
        failed.append("skor_disebut")
    m = re.search(r"prediksi\w*[^.]*?\b(naik|turun)\b", text, re.I | re.S)
    if not m or m.group(1).lower() != facts["direction"].lower():
        failed.append("label_benar")
    if sum(1 for t in facts["top"] if t["label"].lower() in low) < 2:
        failed.append("fitur_disebut")
    if _FORBIDDEN_RE.search(text):
        failed.append("kata_terlarang")
    if "bukan saran investasi" not in low:
        failed.append("disclaimer")
    if "belum terbukti lebih baik dari tebakan acak" not in low:
        failed.append("keterbatasan")
    if not any(u in low for u in _UNCERTAIN):
        failed.append("ketidakpastian")
    if not 40 <= len(text.split()) <= 170:
        failed.append("panjang")
    return failed


def _join(items: list) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + ", dan " + items[-1] if len(items) > 2 \
        else " dan ".join(items)


def template_narrative(f: dict) -> str:
    parts = [f"Pada {f['date_id']}, Model F memberi probabilitas naik {f['prob']} terhadap ambang keputusan "
             f"{f['threshold']}, sehingga prediksinya {f['direction'].lower()} untuk {f['target_id']}."]
    if f.get("level"):
        parts.append(f"Tingkat keyakinannya {f['level']}.")
    items = [f"{t['label']} ({t['delta']} poin persentase)" for t in f["top"]]
    if items:
        parts.append("Fitur yang paling memengaruhi skor adalah " + _join(items) + ".")
    parts.append("Model belum terbukti lebih baik dari tebakan acak pada data uji, sehingga hasil ini tidak pasti "
                 "dan bisa keliru. Ini bukan saran investasi.")
    return " ".join(parts)


def generate_narrative(client, facts: dict, retries: int = 3) -> dict:
    ftxt, feedback, temperature = facts_text(facts), "", 0.1
    for attempt in range(1, retries + 1):
        kw = {"model": MODEL, "max_tokens": 400,
              "messages": [{"role": "user", "content": NARRATIVE_PROMPT.format(facts=ftxt, feedback=feedback)}]}
        try:
            resp = client.messages.create(temperature=temperature, **kw) if temperature is not None \
                else client.messages.create(**kw)
        except Exception as e:  # noqa: BLE001
            if temperature is not None and "temperature" in str(e).lower():
                temperature = None            # API menolak suhu: lanjut dengan suhu bawaan, statusnya dicatat
                try:
                    resp = client.messages.create(**kw)
                except Exception:  # noqa: BLE001
                    continue
            else:
                continue
        text = resp.content[0].text.strip()
        failed = validate(text, facts)
        if not failed:
            return {"text": text, "source": "llm", "attempts": attempt, "temperature": temperature}
        feedback = "\nPERBAIKI: percobaan sebelumnya gagal pada pemeriksaan: " + ", ".join(failed) + "."
    return {"text": template_narrative(facts), "source": "template", "attempts": retries, "temperature": temperature}
```

- [ ] **Step 3: Jalankan tes dan commit**

Run: `pytest tests/test_narrative.py tests/test_explain.py -q` → Expected: PASS. Jika satu kasus mutasi di `test_each_validator_rule...` tidak menghasilkan nama pemeriksaan yang diharapkan, perbaiki regex validator (bukan tesnya), karena tiap aturan di spec memang harus menangkap pelanggarannya.
```bash
git add -A && git commit -m "feat: narasi penjelas dengan validator 10 pemeriksaan, template cadangan, percobaan ulang"
```

---

### Task 4: Pembangun retrospektif — tabel notebook, jendela uji, prediksi, dan cek paritas

**Files:**
- Create: `scripts/build_retro.py` (bagian logika), `tests/test_build_retro.py`
- Modify: `tests/factories.py` (tambah pembuat masukan sintetis)

**Interfaces:**
- Consumes: `app.features.compute_features`, `TECH_FEATURES`, `app.inference.FEATURE_ORDER`, `app.config`.
- Produces (di `scripts/build_retro.py`): `SENT3`, `NB_START`, `NB_END`; `ParityError`; `assemble_table(prices, sent3, news_days, fg) -> DataFrame` (kolom `date, close, 11 fitur, next_return, label, fear_greed_index, fear_greed_index_scaled, <3 prompt>, has_news, news_sentiment`); `split_table(df, start=NB_START, end=NB_END) -> (train, val, test)`; `scaled_matrix(df, scaler) -> ndarray (n,13)`; `predict_split(df_split, scaler, model, threshold, seq_len=20) -> (rows DataFrame, prob ndarray, W ndarray)` (jendela hanya di dalam `df_split`; `rows = df_split.iloc[seq_len-1:]`); `metrics(actual, pred) -> {"Accuracy","F1-Weighted"}`; `check_parity(got, expected, tol=0.002)`.
- Produces (di `tests/factories.py`): `SENT3_COLS`, `synthetic_retro_inputs(n_days=460, start="2025-01-01", seed=3) -> dict(prices, sent3, news, fg, start, end)`, `FakeRetroModel` (`predict(W, verbose=0)`: `0.3 + 0.4 * W[:, -1, 12]`), `fit_scaler(inputs) -> RobustScaler` (dilatih pada split latih hasil `assemble_table`+`split_table`).

- [ ] **Step 1: Pembuat masukan sintetis di `tests/factories.py`**

Tambahkan di akhir berkas:
```python
SENT3_COLS = ["news_sentiment_pemahaman", "news_sentiment_detail", "news_sentiment_bullbear"]


def synthetic_retro_inputs(n_days=460, start="2025-01-01", seed=3):
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, periods=n_days)
    close = 60000 * np.exp(np.cumsum(rng.normal(0.0005, 0.02, n_days)))
    prices = pd.DataFrame({"date": dates, "close": close})
    sent3 = pd.DataFrame({"date": dates, **{c: rng.integers(-5, 6, n_days).astype(float) for c in SENT3_COLS}})
    no_news = set(range(150, 153)) | set(range(5, n_days, 17))          # 3 hari berturut-turut + hari acak tanpa berita
    rows = [(d, f"judul {i}-{k}", "cryptocompare") for i, d in enumerate(dates) if i not in no_news for k in range(7)]
    news = pd.DataFrame(rows, columns=["date", "title", "source"])
    fg = pd.DataFrame({"date": dates, "fear_greed_index": rng.integers(10, 90, n_days).astype(float)})
    return {"prices": prices, "sent3": sent3, "news": news, "fg": fg, "no_news": no_news, "dates": dates,
            "start": dates[100], "end": dates[-2]}


class FakeRetroModel:
    """prob = 0.3 + 0.4 * (Fear&Greed terskala hari terakhir jendela): deterministik dan bergantung pada fitur ke-13."""
    def predict(self, W, verbose=0):
        return (0.3 + 0.4 * np.asarray(W)[:, -1, 12])[:, None]


def fit_scaler(inputs):
    from sklearn.preprocessing import RobustScaler
    from scripts.build_retro import assemble_table, split_table
    from app.features import TECH_FEATURES
    table = assemble_table(inputs["prices"], inputs["sent3"], set(pd.to_datetime(inputs["news"]["date"]).dt.normalize()),
                           inputs["fg"])
    train, _, _ = split_table(table, inputs["start"], inputs["end"])
    return RobustScaler().fit(train[TECH_FEATURES + ["news_sentiment"]])
```

- [ ] **Step 2: Tulis tes (gagal dulu)**

`tests/test_build_retro.py`:
```python
import numpy as np
import pandas as pd
import pytest

from app.features import TECH_FEATURES
from scripts.build_retro import (ParityError, assemble_table, check_parity, metrics, predict_split, scaled_matrix,
                                 split_table)
from tests.factories import FakeRetroModel, SENT3_COLS, fit_scaler, synthetic_retro_inputs

IN = synthetic_retro_inputs()
NEWS_DAYS = set(pd.to_datetime(IN["news"]["date"]).dt.normalize())


def table():
    return assemble_table(IN["prices"], IN["sent3"], NEWS_DAYS, IN["fg"])


def test_label_alignment_and_last_row_dropped():
    t = table()
    close = IN["prices"].set_index("date")["close"]
    for d in (t["date"].iloc[10], t["date"].iloc[-1]):
        assert t.loc[t["date"] == d, "label"].iloc[0] == int(close[d + pd.Timedelta(days=1)] > close[d])
    assert t["date"].max() == IN["dates"][-2]                       # hari terakhir tidak punya label


def test_news_sentiment_mean_ffill_two_days_then_zero():
    t = table().set_index("date")
    d = IN["dates"]
    mean = lambda i: IN["sent3"].iloc[i][SENT3_COLS].mean()
    assert t.loc[d[149], "news_sentiment"] == pytest.approx(mean(149))
    assert t.loc[d[150], "news_sentiment"] == pytest.approx(mean(149))      # ffill hari ke-1
    assert t.loc[d[151], "news_sentiment"] == pytest.approx(mean(149))      # ffill hari ke-2
    assert t.loc[d[152], "news_sentiment"] == 0.0                           # lebih dari 2 hari -> 0
    assert not t.loc[d[150], "has_news"] and t.loc[d[149], "has_news"]


def test_fear_greed_scaled_is_plain_division_by_100():
    t = table()
    assert np.allclose(t["fear_greed_index_scaled"] * 100, t["fear_greed_index"])


def test_split_sizes_follow_notebook_rounding():
    t = table()
    tr, va, te = split_table(t, IN["start"], IN["end"])
    n = len(tr) + len(va) + len(te)
    assert len(tr) == round(n * 0.70) and len(tr) + len(va) == round(n * 0.85)
    assert tr["date"].max() < va["date"].min() and va["date"].max() < te["date"].min()


def test_windows_stay_inside_the_test_split():
    t = table()
    tr, va, te = split_table(t, IN["start"], IN["end"])
    sc = fit_scaler(IN)
    rows, prob, W = predict_split(te, sc, FakeRetroModel(), 0.5)
    assert len(rows) == len(te) - 19 == len(prob) == len(W)
    assert rows["date"].iloc[0] == te["date"].iloc[19]                       # prediksi pertama = hari ke-20 split uji
    X = scaled_matrix(te, sc)
    assert np.allclose(W[0], X[:20]) and W.shape[1:] == (20, 13)
    assert rows["date"].min() > va["date"].max()                              # tidak ada jendela yang menyentuh val
    assert (rows["label"].to_numpy() == te["label"].iloc[19:].to_numpy()).all()


def test_scaled_matrix_clips_and_keeps_fear_greed_unscaled():
    t = table()
    t.loc[t.index[-1], "Vol_7"] = 1e9
    X = scaled_matrix(t, fit_scaler(IN))
    assert np.abs(X[:, :12]).max() <= 5.0 + 1e-9
    assert np.allclose(X[:, 12], t["fear_greed_index_scaled"].to_numpy())


def test_parity_pass_and_fail_messages():
    got = {"Accuracy": 0.5012, "F1-Weighted": 0.4994}
    check_parity(got, {"Accuracy": 0.5013, "F1-Weighted": 0.4990})            # dalam 0,002
    with pytest.raises(ParityError) as e:
        check_parity(got, {"Accuracy": 0.5500, "F1-Weighted": 0.4994})
    assert "0.5012" in str(e.value) and "0.5500" in str(e.value) and "Accuracy" in str(e.value)


def test_metrics_values():
    m = metrics(np.array([1, 0, 1, 1]), np.array([1, 0, 0, 1]))
    assert m["Accuracy"] == pytest.approx(0.75) and 0.0 <= m["F1-Weighted"] <= 1.0
```

Run: `pytest tests/test_build_retro.py -q` → Expected: FAIL (`ModuleNotFoundError: scripts.build_retro`).

- [ ] **Step 3: Implementasi bagian logika `scripts/build_retro.py`**

```python
"""Bangun data dashboard retrospektif dari data scrap lokal + model F terekspor.

Pemakaian: python -m scripts.build_retro [--allow-mismatch] [--narratives]
Meniru notebook (10): sel 2.1-2.3, 3.3, 4.1-4.4 (tabel, split 70/15/15, jendela 20 hari di dalam split).
"""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from app import config
from app.features import TECH_FEATURES, compute_features

SENT3 = ["news_sentiment_pemahaman", "news_sentiment_detail", "news_sentiment_bullbear"]
NB_START, NB_END = "2018-02-01", "2026-04-30"


class ParityError(RuntimeError):
    pass


def assemble_table(prices, sent3, news_days, fg) -> pd.DataFrame:
    df = compute_features(prices)
    df["next_return"] = df["close"].pct_change().shift(-1)
    df["label"] = (df["next_return"] > 0).astype(int)
    df = df.dropna(subset=TECH_FEATURES + ["next_return"]).reset_index(drop=True)

    g = fg.copy()
    g["date"] = pd.to_datetime(g["date"])
    df = df.merge(g[["date", "fear_greed_index"]], on="date", how="left")
    df["fear_greed_index"] = df["fear_greed_index"].ffill(limit=2).fillna(50)
    df["fear_greed_index_scaled"] = df["fear_greed_index"] / 100.0

    s = sent3.copy()
    s["date"] = pd.to_datetime(s["date"])
    df = df.merge(s[["date"] + SENT3], on="date", how="left")
    has_news = df["date"].isin(news_days).to_numpy()
    tmp = df[SENT3].copy()
    tmp.loc[~has_news, :] = np.nan                                  # hari tanpa berita bersih -> NaN (bukan 0)
    df["news_sentiment"] = tmp.mean(axis=1).ffill(limit=2).fillna(0)
    df["has_news"] = has_news
    return df


def split_table(df, start=NB_START, end=NB_END):
    d = df[(df["date"] >= pd.Timestamp(start)) & (df["date"] <= pd.Timestamp(end))].reset_index(drop=True)
    n = len(d)
    n_train, n_val_end = int(round(n * 0.70)), int(round(n * 0.85))
    return d.iloc[:n_train].copy(), d.iloc[n_train:n_val_end].copy(), d.iloc[n_val_end:].copy()


def scaled_matrix(df, scaler) -> np.ndarray:
    cols = TECH_FEATURES + ["news_sentiment"]
    scaled = np.clip(scaler.transform(df[cols]), -config.CLIP_VAL, config.CLIP_VAL)
    return np.hstack([scaled, df[["fear_greed_index_scaled"]].to_numpy()])


def predict_split(df_split, scaler, model, threshold, seq_len=config.SEQ_LEN):
    X = scaled_matrix(df_split, scaler)
    W = np.stack([X[i:i + seq_len] for i in range(len(X) - seq_len + 1)]).astype("float32")
    prob = np.asarray(model.predict(W, verbose=0)).ravel()
    return df_split.iloc[seq_len - 1:].reset_index(drop=True), prob, W


def metrics(actual, pred) -> dict:
    return {"Accuracy": float(accuracy_score(actual, pred)),
            "F1-Weighted": float(f1_score(actual, pred, average="weighted", zero_division=0))}


def check_parity(got: dict, expected: dict, tol: float = 0.002) -> None:
    bad = {k: (got[k], expected[k]) for k in ("Accuracy", "F1-Weighted") if abs(got[k] - expected[k]) > tol}
    if bad:
        raise ParityError("Hasil hitung ulang berbeda dari tabel notebook (toleransi %.3f): " % tol +
                          "; ".join(f"{k}: hitung ulang {a:.4f} vs notebook {b:.4f}" for k, (a, b) in bad.items()))
```
Catatan: `fit_scaler` pada `tests/factories.py` mengimpor `scripts.build_retro`; pastikan `scripts/__init__.py` ada (sudah).

- [ ] **Step 4: Jalankan tes dan commit**

Run: `pytest tests/test_build_retro.py -q` → Expected: PASS.
```bash
git add -A && git commit -m "feat: pembangun retrospektif (tabel notebook, jendela di dalam split uji, cek paritas)"
```

---

### Task 5: Keluaran retrospektif — series, berkas harian, statistik latih, narasi, CLI

**Files:**
- Modify: `scripts/build_retro.py` (tambahkan di akhir)
- Modify: `tests/test_build_retro.py` (tambahkan tes)

**Interfaces:**
- Consumes: Task 2–4.
- Produces: `train_stats(train_df) -> {"quantiles": {fitur: [101 nilai]}}`; `build_outputs(prices, sent3, news, fg, scaler, model, threshold, *, start=NB_START, end=NB_END, expected=None, allow_mismatch=False, tol=0.002) -> {"series","days","stats"}`; `write_outputs(out_dir, out)`; `fill_narratives(out_dir, client) -> int` (jumlah narasi baru; dapat dilanjutkan); `load_fear_greed_full(cache_path, http=None) -> DataFrame`; `main(argv=None)`.
- Skema `series.json`: `{"generated_at","threshold","auc","n","accuracy","level_cuts":[t1,t2],"parity":{"verified","got","expected","tolerance"},"date":[...],"close":[...],"prob":[...],"pred":[0|1],"actual":[0|1],"correct":[bool],"reliability":[...]}`.
- Skema `days/<YYYY-MM-DD>.json`: `{"date","target_date","close","prob","threshold","direction","actual","correct","level","margin","features":[13 baris],"contributions":[13 terurut],"headlines":[{"title","source"}x≤5],"sentiment":{"has_news","scores":{"pemahaman","detail","bullbear","mean"}|null,"used"},"narrative":null|{"text","source","attempts","temperature"}}`.

- [ ] **Step 1: Tulis tes (gagal dulu)**

Tambahkan ke `tests/test_build_retro.py`:
```python
import json

from scripts.build_retro import build_outputs, fill_narratives, write_outputs, train_stats
from tests.test_narrative import FakeLLM

THR = 0.5


def outputs(**kw):
    sc = fit_scaler(IN)
    return build_outputs(IN["prices"], IN["sent3"], IN["news"], IN["fg"], sc, FakeRetroModel(), THR,
                         start=IN["start"], end=IN["end"], allow_mismatch=True, **kw)


def test_build_outputs_series_days_and_reliability():
    out = outputs()
    s, days = out["series"], out["days"]
    n = len(s["date"])
    assert n == len(days) > 25 and len(s["prob"]) == len(s["pred"]) == len(s["actual"]) == len(s["correct"]) == n
    assert s["threshold"] == THR and 0.0 <= s["auc"] <= 1.0 and len(s["level_cuts"]) == 2
    assert [r["level"] for r in s["reliability"]] == ["rendah", "sedang", "tinggi"]
    assert sum(r["n"] for r in s["reliability"]) == n and s["parity"]["verified"] is False
    d = days[s["date"][5]]
    assert d["direction"] in ("NAIK", "TURUN") and d["actual"] in ("NAIK", "TURUN") and d["correct"] == (d["direction"] == d["actual"])
    assert d["target_date"] == (pd.Timestamp(d["date"]) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    assert len(d["features"]) == 13 and len(d["contributions"]) == 13 and d["narrative"] is None
    deltas = [abs(c["delta_pp"]) for c in d["contributions"]]
    assert deltas == sorted(deltas, reverse=True)
    firsts = [dd["contributions"][0] for dd in days.values()]                  # model uji hanya bergantung pada Fear & Greed
    assert all(f["feature"] == "fear_greed_index_scaled" or f["delta_pp"] == 0 for f in firsts)
    assert any(f["delta_pp"] != 0 for f in firsts)


def test_headlines_are_first_five_in_file_order_and_missing_news_is_honest():
    out = outputs()
    days = out["days"]
    no_news_dates = {pd.Timestamp(IN["dates"][i]) for i in IN["no_news"]}
    with_news = next(k for k in days if pd.Timestamp(k) not in no_news_dates)
    assert [h["title"] for h in days[with_news]["headlines"]] == \
        IN["news"][IN["news"]["date"] == pd.Timestamp(with_news)]["title"].head(5).tolist()
    assert days[with_news]["sentiment"]["has_news"] is True and days[with_news]["sentiment"]["scores"] is not None
    missing = next(k for k in days if pd.Timestamp(k) in no_news_dates)
    sent = days[missing]["sentiment"]
    assert sent["has_news"] is False and sent["scores"] is None and days[missing]["headlines"] == []


def test_parity_failure_raises_and_writes_nothing(tmp_path):
    sc = fit_scaler(IN)
    with pytest.raises(ParityError):
        build_outputs(IN["prices"], IN["sent3"], IN["news"], IN["fg"], sc, FakeRetroModel(), THR,
                      start=IN["start"], end=IN["end"], expected={"Accuracy": 0.99, "F1-Weighted": 0.99})
    with pytest.raises(ParityError):                                          # tanpa tabel notebook juga ditolak
        build_outputs(IN["prices"], IN["sent3"], IN["news"], IN["fg"], sc, FakeRetroModel(), THR,
                      start=IN["start"], end=IN["end"], expected=None)
    assert list(tmp_path.iterdir()) == []


def test_parity_verified_when_expected_matches():
    base = outputs()["series"]
    got = base["parity"]["got"]
    sc = fit_scaler(IN)
    out = build_outputs(IN["prices"], IN["sent3"], IN["news"], IN["fg"], sc, FakeRetroModel(), THR,
                        start=IN["start"], end=IN["end"], expected={k: round(v, 4) for k, v in got.items()})
    assert out["series"]["parity"]["verified"] is True


def test_train_stats_has_101_quantiles_for_13_features():
    t = table()
    tr, _, _ = split_table(t, IN["start"], IN["end"])
    st = train_stats(tr)
    assert len(st["quantiles"]) == 13 and all(len(v) == 101 for v in st["quantiles"].values())
    assert st["quantiles"]["RSI14"][0] == pytest.approx(tr["RSI14"].min())


def test_write_outputs_and_resumable_narratives(tmp_path):
    out = outputs()
    write_outputs(tmp_path, out)
    assert (tmp_path / "series.json").exists() and (tmp_path / "train_stats.json").exists()
    days = sorted((tmp_path / "days").glob("*.json"))
    assert len(days) == len(out["days"])
    from app.explain import build_facts, template_narrative
    first = json.loads(days[0].read_text())
    good = template_narrative(build_facts(first, auc=out["series"]["auc"]))
    llm = FakeLLM([good] * (3 * len(days)))       # hari selain pertama ditolak validator -> 3 percobaan lalu template
    assert fill_narratives(tmp_path, llm) == len(days)
    again = FakeLLM([])
    assert fill_narratives(tmp_path, again) == 0 and again.calls == []          # dapat dilanjutkan: tidak memanggil ulang
    data = json.loads(days[0].read_text())
    assert data["narrative"]["source"] == "llm" and "bukan saran investasi" in data["narrative"]["text"]
```
Catatan: balasan tiruan adalah narasi template hari pertama, sehingga hanya lulus validator untuk hari pertama; hari lain jatuh ke template (`source: "template"`). Yang diuji: jumlah narasi dibuat, sifat dapat-dilanjutkan (panggilan ulang = 0), dan isi `days[0]`.

Run: `pytest tests/test_build_retro.py -q` → Expected: FAIL (fungsi baru belum ada).

- [ ] **Step 2: Implementasi (tambahkan di akhir `scripts/build_retro.py`)**

```python
import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from sklearn.metrics import roc_auc_score

from app import explain
from app.inference import FEATURE_ORDER
from app.store import atomic_write_json, read_json


def train_stats(train_df) -> dict:
    qs = np.linspace(0, 100, 101)
    return {"quantiles": {f: [float(x) for x in np.percentile(train_df[f].to_numpy(dtype=float), qs)]
                          for f in FEATURE_ORDER}}


def build_outputs(prices, sent3, news, fg, scaler, model, threshold, *, start=NB_START, end=NB_END,
                  expected=None, allow_mismatch=False, tol=0.002) -> dict:
    news = news.assign(date=pd.to_datetime(news["date"]).dt.normalize())
    table = assemble_table(prices, sent3, set(news["date"]), fg)
    train, _val, test = split_table(table, start, end)
    rows, prob, W = predict_split(test, scaler, model, threshold)
    pred = (prob > threshold).astype(int)
    actual = rows["label"].to_numpy()
    got = metrics(actual, pred)

    parity = {"verified": False, "got": got, "expected": expected, "tolerance": tol}
    if expected is None:
        if not allow_mismatch:
            raise ParityError("Tabel notebook (content/ablation.json, baris Model F) tidak tersedia: "
                              "paritas tidak dapat diverifikasi.")
    else:
        try:
            check_parity(got, expected, tol)
            parity["verified"] = True
        except ParityError:
            if not allow_mismatch:
                raise

    stats = train_stats(train)
    deltas = explain.contributions_batch(model, W, explain.replacement_vector(stats, scaler))
    margins = np.abs(prob - threshold)
    cuts = explain.level_cuts(margins)
    correct = pred == actual
    by_date = {d: list(zip(g["title"], g["source"])) for d, g in news.groupby("date", sort=False)}
    names = {1: "NAIK", 0: "TURUN"}

    days = {}
    for i, r in rows.iterrows():
        iso = r["date"].strftime("%Y-%m-%d")
        values = {f: float(r[f]) for f in FEATURE_ORDER}
        has = bool(r["has_news"])
        scores = {k: float(r[c]) for k, c in zip(("pemahaman", "detail", "bullbear"), SENT3)}
        ok_scores = has and not any(np.isnan(v) for v in scores.values())
        days[iso] = {
            "date": iso, "target_date": (r["date"] + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
            "close": float(r["close"]), "prob": float(prob[i]), "threshold": float(threshold),
            "direction": names[int(pred[i])], "actual": names[int(actual[i])], "correct": bool(correct[i]),
            "level": explain.level_of(float(margins[i]), cuts), "margin": float(margins[i]),
            "features": explain.feature_rows(values, stats),
            "contributions": explain.rank_contributions(deltas[i]),
            "headlines": [{"title": t, "source": s} for t, s in by_date.get(r["date"], [])[:5]],
            "sentiment": {"has_news": has,
                          "scores": {**scores, "mean": float(np.mean(list(scores.values())))} if ok_scores else None,
                          "used": float(r["news_sentiment"])},
            "narrative": None,
        }
    both = len(np.unique(actual)) == 2
    series = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "threshold": float(threshold), "n": int(len(rows)), "accuracy": got["Accuracy"],
        "auc": float(roc_auc_score(actual, prob)) if both else None,
        "level_cuts": cuts, "parity": parity,
        "date": [d for d in days], "close": [round(float(x), 2) for x in rows["close"]],
        "prob": [round(float(x), 6) for x in prob], "pred": [int(x) for x in pred],
        "actual": [int(x) for x in actual], "correct": [bool(x) for x in correct],
        "reliability": explain.reliability_table(prob, threshold, correct, cuts),
    }
    return {"series": series, "days": days, "stats": stats}


def write_outputs(out_dir, out: dict) -> None:
    out_dir = Path(out_dir)
    (out_dir / "days").mkdir(parents=True, exist_ok=True)
    atomic_write_json(out_dir / "series.json", out["series"])
    atomic_write_json(out_dir / "train_stats.json", out["stats"])
    for iso, rec in out["days"].items():
        atomic_write_json(out_dir / "days" / f"{iso}.json", rec)


def fill_narratives(out_dir, client) -> int:
    out_dir = Path(out_dir)
    auc = read_json(out_dir / "series.json", {}).get("auc")
    made = 0
    for f in sorted((out_dir / "days").glob("*.json")):
        rec = read_json(f)
        if rec.get("narrative"):
            continue
        rec["narrative"] = explain.generate_narrative(client, explain.build_facts(rec, auc=auc))
        atomic_write_json(f, rec)
        made += 1
        print(f"narasi {rec['date']} ({rec['narrative']['source']})", flush=True)
    return made


def load_fear_greed_full(cache_path, http=None) -> pd.DataFrame:
    cache_path = Path(cache_path)
    if cache_path.exists():
        return pd.read_csv(cache_path, parse_dates=["date"])
    import httpx
    from app import sources
    with (http or httpx.Client(timeout=30, follow_redirects=True)) as c:
        df = sources.fetch_fear_greed(c, limit=0)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache_path, index=False)
    return df


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-mismatch", action="store_true", help="tetap tulis walau paritas gagal (ditandai verified=false)")
    ap.add_argument("--narratives", action="store_true", help="buat narasi (Claude Haiku) untuk hari yang belum punya")
    args = ap.parse_args(argv)
    from app import jobs
    from app.inference import Predictor
    from app.sources import read_price_tsv

    jobs._load_dotenv()
    data = config.ROOT / "data"
    out_dir = config.CONTENT_DIR / "retro"
    if not (out_dir / "series.json").exists() or not args.narratives:
        pred = Predictor.from_artifacts()                      # ArtifactsMissing -> pesan jelas
        abl = read_json(config.CONTENT_DIR / "ablation.json", [])
        row = next((r for r in abl if r.get("Model") == "F"), None)
        expected = {"Accuracy": row["Accuracy"], "F1-Weighted": row["F1-Weighted"]} if row else None
        out = build_outputs(read_price_tsv(config.SEED_PRICE_TSV), pd.read_csv(data / "sentiment_cache_new.csv"),
                            pd.read_csv(data / "news_bitcoin_clean.csv", usecols=["date", "title", "source"]),
                            load_fear_greed_full(config.WEBAPP / "data" / "cache" / "fear_greed_full.csv"),
                            pred.scaler, pred.models[1][0], pred.thresholds[1],
                            expected=expected, allow_mismatch=args.allow_mismatch)
        write_outputs(out_dir, out)
        p = out["series"]["parity"]
        print(f"ditulis: {out_dir} ({out['series']['n']} hari uji); paritas terverifikasi: {p['verified']} "
              f"(hitung ulang {p['got']}, notebook {p['expected']})")
    if args.narratives:
        import anthropic
        key = os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise SystemExit("ANTHROPIC_API_KEY belum diset (environment variable atau .env)")
        print("narasi baru:", fill_narratives(out_dir, anthropic.Anthropic(api_key=key)))


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: Jalankan tes dan commit**

Run: `pytest tests/test_build_retro.py -q` → Expected: PASS.
```bash
git add -A && git commit -m "feat: keluaran retrospektif (series, hari, statistik latih), narasi dapat dilanjutkan, CLI build_retro"
```

---

### Task 6: API retrospektif, rute halaman, dan data uji sintetis berskema nyata

**Files:**
- Modify: `app/main.py`, `tests/factories.py`, `tests/test_api.py`

**Interfaces:**
- Consumes: `scripts.build_retro.build_outputs/write_outputs`, `tests.factories.synthetic_retro_inputs/FakeRetroModel/fit_scaler` (Task 4–5), `app.explain` (Task 2–3).
- Produces: `GET /api/retro/series` (isi `content/retro/series.json`, 404 bila tidak ada); `GET /api/retro/day/{day}` (`day` harus cocok `^\d{4}-\d{2}-\d{2}$`, isi `content/retro/days/{day}.json`, 404 untuk selain itu); halaman `GET /retrospektif` dari `static/retrospektif.html`.
- Produces (tes): `tests.factories.seed_retro(content_dir) -> dict` (menulis `content/retro/` dari `build_outputs` dengan model tiruan; tiga hari pertama diberi narasi `source: "llm"`, sisanya `null`).

- [ ] **Step 1: Tulis tes (gagal dulu)**

Tambahkan ke `tests/factories.py`:
```python
def seed_retro(content_dir):
    """Tulis content/retro/ dengan skema nyata (dari build_outputs + model tiruan) untuk tes API dan e2e."""
    from pathlib import Path
    from app.explain import build_facts, template_narrative
    from scripts.build_retro import build_outputs, write_outputs
    inp = synthetic_retro_inputs()
    out = build_outputs(inp["prices"], inp["sent3"], inp["news"], inp["fg"], fit_scaler(inp), FakeRetroModel(), 0.5,
                        start=inp["start"], end=inp["end"], allow_mismatch=True)
    for k in list(out["days"])[:3]:
        rec = out["days"][k]
        rec["narrative"] = {"text": template_narrative(build_facts(rec, auc=out["series"]["auc"])),
                            "source": "llm", "attempts": 1, "temperature": 0.1}
    write_outputs(Path(content_dir) / "retro", out)
    return out
```

Tambahkan ke `tests/test_api.py`:
```python
def test_retro_series_and_day_endpoints(paths):
    from tests.factories import seed_retro
    live, content, static = paths
    seed_retro(content)
    c = TestClient(create_app(live, content, static, now=lambda: NOW))
    s = c.get("/api/retro/series").json()
    assert s["n"] == len(s["date"]) > 25 and [r["level"] for r in s["reliability"]] == ["rendah", "sedang", "tinggi"]
    day = c.get(f"/api/retro/day/{s['date'][0]}").json()
    assert day["date"] == s["date"][0] and len(day["contributions"]) == 13 and day["narrative"]["source"] == "llm"
    assert c.get(f"/api/retro/day/{s['date'][10]}").json()["narrative"] is None


def test_retro_day_rejects_bad_dates_and_traversal(paths):
    from tests.factories import seed_retro
    live, content, static = paths
    seed_retro(content)
    c = TestClient(create_app(live, content, static, now=lambda: NOW))
    assert c.get("/api/retro/day/2020-01-01").status_code == 404                       # format benar, tidak ada
    for bad in ("..%2F..%2Fseries", "abc", "2025-1-1", "2025-03-01.json", "..", "%2e%2e", "2025-03-01%2F..%2F..%2Fseries"):
        assert c.get(f"/api/retro/day/{bad}").status_code == 404, bad


def test_retro_missing_is_404_not_500(paths):
    live, content, static = paths
    c = TestClient(create_app(live, content, static, now=lambda: NOW))
    assert c.get("/api/retro/series").status_code == 404
    assert c.get("/api/retro/day/2025-03-01").status_code == 404


def test_retrospektif_page_route(paths):
    live, content, static = paths
    (static / "retrospektif.html").write_text("<h1>retro</h1>")
    r = TestClient(create_app(live, content, static, now=lambda: NOW)).get("/retrospektif")
    assert r.status_code == 200 and "retro" in r.text
```

Run: `pytest tests/test_api.py -q` → Expected: 4 FAIL (rute belum ada).

- [ ] **Step 2: Implementasi di `app/main.py`**

(a) Tambahkan konstanta setelah `NAME_RE`: `DAY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")`.
(b) Di dalam `create_app`, sebelum `@app.get("/api/research/{name}")`, tambahkan:
```python
    retro_dir = content_dir / "retro"

    @app.get("/api/retro/series")
    def retro_series():
        d = read_json(retro_dir / "series.json")
        if d is None:
            raise HTTPException(404, "Data retrospektif belum dibangun")
        return d

    @app.get("/api/retro/day/{day}")
    def retro_day(day: str):
        if not DAY_RE.match(day):
            raise HTTPException(404, "Tidak ditemukan")
        d = read_json(retro_dir / "days" / f"{day}.json")
        if d is None:
            raise HTTPException(404, "Tidak ditemukan")
        return d
```
(c) Tambahkan `("/retrospektif", "retrospektif.html")` ke daftar rute halaman (setelah `/latar-belakang`).

- [ ] **Step 3: Jalankan tes dan commit**

Run: `pytest -q -m "not e2e"` → Expected: PASS.
```bash
git add -A && git commit -m "feat: API retrospektif (series, hari), rute halaman, data uji sintetis berskema nyata"
```

---

### Task 7: Halaman `/retrospektif`, modul panel bersama, dan navigasi enam tautan

**Files:**
- Create: `static/retrospektif.html`, `static/js/panels.js`, `static/js/retro.js`, `tests/e2e/test_retro_page.py`
- Modify: `static/css/app.css` (tambahan), `static/index.html`, `static/latar-belakang.html`, `static/riset.html`, `static/metodologi.html`, `static/tentang.html` (navigasi), `tests/e2e/conftest.py`, `tests/e2e/test_new_pages.py`, `tests/e2e/test_resilience.py`

**Interfaces:**
- Produces (JS, `static/js/panels.js`): `renderNews(root, headlines, sentiment)`, `renderContrib(root, contributions)`, `renderReliability(root, reliability, series)`, `renderNarrative(root, narrative)`. Semuanya menghapus isi `root` lalu membangun DOM dengan `textContent`.
- Kontrak DOM `retrospektif.html`: `#retro-banner`, `#retro-empty` (hidden bawaan), `#retro-app`, `#parity-note`, `#day-slider`, `#day-prev`, `#day-next`, `#day-picker`, `#day-date`, `#day-close`, `#day-prob`, `#day-pred`, `#day-actual`, `#chart-retro-price`, `#chart-retro-prob`, `#panel-news`, `#panel-contrib`, `#panel-reliability`, `#panel-narrative`.
- Fixture e2e: `make_server(now, seed=True, chart_only=False, live_price=None, demo=False, retro=False, explain=True)` (`retro=True` memanggil `seed_retro`).

- [ ] **Step 1: Perbarui fixture dan tes navigasi (gagal dulu)**

`tests/e2e/conftest.py`: ubah impor menjadi `from tests.factories import seed_live_dir, seed_prices_only, seed_retro`, ubah tanda tangan `_make` menjadi `def _make(now, seed=True, chart_only=False, live_price=None, demo=False, retro=False, explain=True):`, ubah `seed_live_dir(live, content, demo=demo)` menjadi `seed_live_dir(live, content, demo=demo, explain=explain)`, dan sebelum `def fetch_live` tambahkan:
```python
        if retro:
            seed_retro(content)
```
(`seed_live_dir` menerima `explain` pada Task 8; sampai saat itu jangan melewatkannya: tambahkan argumen `explain` ke pemanggilan hanya pada Task 8 Step 3.)

`tests/e2e/test_new_pages.py`: ganti `NAV` dan daftar parameter:
```python
NAV = ["Prediksi", "Latar Belakang", "Retrospektif", "Riset", "Metodologi", "Tentang"]


@pytest.mark.parametrize("path", ["/", "/latar-belakang", "/retrospektif", "/riset", "/metodologi", "/tentang"])
def test_nav_has_six_links_on_every_page(page, server, path):
```
`tests/e2e/test_resilience.py`: ubah parameter `test_no_horizontal_scroll_on_phone` menjadi `["/", "/retrospektif", "/riset", "/metodologi"]`.

Buat `tests/e2e/test_retro_page.py`:
```python
import pytest

from tests.e2e.conftest import BASE_NOW, collect_errors

pytestmark = pytest.mark.e2e


def test_retro_page_updates_every_panel_on_date_change(page, make_server):
    url = make_server(BASE_NOW, retro=True)
    errs = collect_errors(page)
    page.goto(url + "/retrospektif")
    page.wait_for_selector("#panel-contrib .bar-row")
    banner = page.inner_text("#retro-banner")
    assert "Simulasi retrospektif" in banner and "bukan prediksi masa depan" in banner
    assert page.locator("#panel-contrib .bar-row").count() == 13
    assert page.locator("#panel-reliability tbody tr").count() == 3
    assert page.locator("#chart-retro-price canvas").count() >= 1 and page.locator("#chart-retro-prob canvas").count() >= 1
    assert "belum terverifikasi" in page.inner_text("#parity-note").lower()      # data uji sintetis memakai allow_mismatch

    page.locator("#day-slider").fill("0")
    page.wait_for_function("document.querySelector('#panel-narrative').textContent.includes('bukan saran investasi')")
    first = page.inner_text("#day-date")
    page.locator("#day-slider").fill("7")
    page.wait_for_function("(old) => document.getElementById('day-date').textContent !== old", arg=first)
    assert page.locator("#panel-contrib .bar-row").count() == 13
    assert "belum dibuat" in page.inner_text("#panel-narrative").lower()          # hari tanpa narasi: pesan jujur

    before = page.inner_text("#day-date")
    page.click("#day-next")
    page.wait_for_function("(old) => document.getElementById('day-date').textContent !== old", arg=before)
    before = page.inner_text("#day-date")
    page.click("#day-prev")
    page.wait_for_function("(old) => document.getElementById('day-date').textContent !== old", arg=before)
    assert [e for e in errs if "404" not in e] == []


def test_retro_page_shows_correct_or_wrong_mark_and_values(page, make_server):
    url = make_server(BASE_NOW, retro=True)
    page.goto(url + "/retrospektif")
    page.wait_for_selector("#day-pred:not(:text('—'))")
    assert page.inner_text("#day-pred") in ("NAIK", "TURUN") and page.inner_text("#day-actual") in ("NAIK", "TURUN")
    assert page.inner_text("#day-prob").replace(",", "").replace(".", "").isdigit() or "," in page.inner_text("#day-prob")
    assert ("✓" in page.inner_text("#day-actual")) or ("✗" in page.inner_text("#day-actual"))


def test_retro_page_is_honest_on_days_without_news(page, make_server):
    url = make_server(BASE_NOW, retro=True)
    page.goto(url + "/retrospektif")
    page.wait_for_selector("#day-slider")
    idx = page.evaluate("""async () => {
      const s = await (await fetch('/api/retro/series')).json();
      for (let i = 0; i < s.date.length; i++) {
        const d = await (await fetch('/api/retro/day/' + s.date[i])).json();
        if (!d.sentiment.has_news) return i;
      }
      return -1;
    }""")
    assert idx >= 0
    page.locator("#day-slider").fill(str(idx))
    page.wait_for_function("document.querySelector('#panel-news').textContent.includes('Tidak ada berita')")
    assert "forward-fill" in page.inner_text("#panel-news")
    assert page.locator("#panel-news li").count() == 0                          # tidak ada judul/skor yang dikarang


def test_retro_page_without_data_explains_how_to_build(page, make_server):
    url = make_server(BASE_NOW)
    page.goto(url + "/retrospektif")
    page.wait_for_selector("#retro-empty:not([hidden])")
    assert "build_retro" in page.inner_text("#retro-empty") and page.is_hidden("#retro-app")
```

Run: `pytest tests/e2e/test_new_pages.py tests/e2e/test_retro_page.py -q` → Expected: FAIL (halaman belum ada; tautan navigasi belum 6).

- [ ] **Step 2: CSS tambahan**

Tambahkan di akhir `static/css/app.css`:
```css
/* retrospektif dan panel penjelasan */
.banner.retro{border-color:var(--gold);background:color-mix(in srgb,var(--gold) 12%,transparent);color:var(--gold);font-weight:600}
.day-controls{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
.day-controls input[type=range]{flex:1 1 220px;accent-color:var(--gold)}
.day-controls input[type=date]{font:inherit;font-family:var(--mono);background:var(--surface-2);color:var(--text);border:1px solid var(--line);border-radius:10px;padding:6px 8px}
.day-summary{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px 18px;margin-top:14px}
.day-summary dt{color:var(--text-2);font-size:.8rem}
.day-summary dd{margin:2px 0 0;font-size:1.05rem}
.grid-2{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:18px}
.news-list{margin:0 0 10px;padding-left:1.1rem}
.news-list li{margin:4px 0}
.dv{position:relative;height:10px;border-radius:6px;background:var(--surface-2);overflow:hidden}
.dv>span{position:absolute;top:0;height:100%}
.dv>span.pos{left:50%;background:var(--up)}
.dv>span.neg{right:50%;background:var(--down)}
.dv::after{content:"";position:absolute;left:50%;top:0;width:1px;height:100%;background:var(--text-2)}
.narr{margin:0;padding:12px 14px;border-left:3px solid var(--gold);background:color-mix(in srgb,var(--gold) 7%,transparent);border-radius:0 10px 10px 0}
.small{font-size:.82rem}
.chart.mid{height:240px}
```

- [ ] **Step 3: `static/js/panels.js`**

```js
import { fmtNum } from "./common.js";

const el = (tag, text, cls) => {
  const e = document.createElement(tag);
  if (text !== undefined) e.textContent = text;
  if (cls) e.className = cls;
  return e;
};

export function renderNews(root, headlines, sentiment) {
  root.replaceChildren();
  if (headlines?.length) {
    const ul = el("ul", undefined, "news-list");
    headlines.forEach((h) => ul.append(el("li", h.title)));
    root.append(ul);
  } else {
    root.append(el("p", sentiment?.has_news === false
      ? "Tidak ada berita bersih pada hari ini: sentimen diisi dari forward-fill maksimal 2 hari, lalu 0."
      : "Tidak ada judul berita tersimpan untuk hari ini.", "muted"));
  }
  const s = sentiment?.scores;
  if (s) {
    root.append(el("p", `Skor prompt (−10…+10): pemahaman ${fmtNum(s.pemahaman, 0)} · detail ${fmtNum(s.detail, 0)} · ` +
      `bullbear ${fmtNum(s.bullbear, 0)} · rata-rata ${fmtNum(s.mean, 2)}`, "mono muted small"));
  }
  if (sentiment?.used != null) {
    root.append(el("p", `Nilai sentimen yang dipakai model: ${fmtNum(sentiment.used, 2)}`, "mono muted small"));
  }
}

export function renderContrib(root, contributions) {
  root.replaceChildren();
  const max = Math.max(...contributions.map((c) => Math.abs(c.delta_pp)), 1e-9);
  const wrap = el("div", undefined, "bars");
  contributions.forEach((c) => {
    const row = el("div", undefined, "bar-row");
    const bar = el("div", undefined, "dv");
    const fill = el("span", undefined, c.delta_pp >= 0 ? "pos" : "neg");
    fill.style.width = `${(Math.abs(c.delta_pp) / max) * 50}%`;
    bar.append(fill);
    row.append(el("span", c.label), bar, el("span", `${c.delta_pp >= 0 ? "+" : ""}${fmtNum(c.delta_pp, 1)}`, "mono"));
    wrap.append(row);
  });
  root.append(wrap, el("p", "Poin persentase perubahan probabilitas bila fitur itu diganti median data latih. Bukan sebab-akibat.",
    "muted small"));
}

export function renderReliability(root, reliability, series) {
  root.replaceChildren();
  const table = el("table"), head = el("tr");
  ["Tingkat keyakinan", "Hari", "Akurasi", "CI 95% (Wilson)", "Kesimpulan"].forEach((h, i) =>
    head.append(el("th", h, i >= 1 && i <= 3 ? "num" : "")));
  const thead = el("thead");
  thead.append(head);
  const tbody = el("tbody");
  reliability.forEach((r) => {
    const tr = el("tr");
    tr.append(el("td", r.level), el("td", String(r.n), "num mono"),
      el("td", r.accuracy == null ? "—" : `${fmtNum(r.accuracy * 100, 1)}%`, "num mono"),
      el("td", `${fmtNum(r.ci_lo * 100, 1)}–${fmtNum(r.ci_hi * 100, 1)}%`, "num mono"),
      el("td", r.includes_chance ? "memuat 50%: belum terbukti lebih baik dari tebakan acak" : "tidak memuat 50%"));
    tbody.append(tr);
  });
  table.append(thead, tbody);
  const wrap = el("div", undefined, "table-wrap");
  wrap.append(table);
  root.append(wrap);
  if (series) {
    root.append(el("p", `Periode uji: ${series.n} hari, akurasi ${fmtNum(series.accuracy * 100, 1)}%` +
      (series.auc != null ? `, AUC ${fmtNum(series.auc, 3)}` : "") +
      ". Interval yang memuat 50% berarti belum terbukti lebih baik dari tebakan acak.", "muted small"));
  }
}

export function renderNarrative(root, narrative) {
  root.replaceChildren();
  if (!narrative) {
    root.append(el("p", "Narasi belum dibuat untuk hari ini.", "muted"));
    return;
  }
  root.append(el("p", narrative.text, "narr"));
  root.append(el("p", narrative.source === "llm"
    ? "Ditulis oleh LLM dan lolos 10 pemeriksaan otomatis (angka, label, disclaimer, dan lain-lain)."
    : "Narasi template: keluaran LLM tidak lolos pemeriksaan otomatis, sehingga memakai template berbasis fakta.",
    "muted small"));
}
```

- [ ] **Step 4: `static/retrospektif.html`**

(Tautan navigasi di bawah akan diseragamkan oleh skrip pada Step 6.)
```html
<!doctype html>
<html lang="id" data-theme="dark">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Retrospektif — Bitcoin Trend</title>
  <meta name="description" content="Ulang-putar periode uji: prediksi Model F per hari beserta berita, kontribusi fitur, dan keandalan historisnya.">
  <link rel="preload" href="/static/fonts/Geist-Variable.woff2" as="font" type="font/woff2" crossorigin>
  <link rel="preload" href="/static/fonts/GeistMono-Variable.woff2" as="font" type="font/woff2" crossorigin>
  <link rel="stylesheet" href="/static/css/tokens.css">
  <link rel="stylesheet" href="/static/css/app.css">
  <script src="/static/vendor/lightweight-charts.standalone.production.js"></script>
</head>
<body class="page-retro no-webgl">
  <header class="topbar">
    <a class="brand" href="/">Bitcoin&nbsp;Trend</a>
    <nav aria-label="Utama"></nav>
    <button id="theme-toggle" class="icon-btn" type="button" aria-label="Ganti tema terang/gelap">◐</button>
  </header>
  <main>
    <h1 style="font-size:clamp(1.8rem,6vw,2.6rem);margin:24px 0 8px">Retrospektif</h1>
    <div id="retro-banner" class="banner retro" role="note">Simulasi retrospektif: data uji (2 Feb 2025 – 29 Apr 2026), bukan prediksi masa depan. Setiap hari menunjukkan apa yang diprediksi Model F dengan data hari itu dan apakah arahnya benar.</div>
    <div id="retro-empty" class="card" hidden>
      <h2>Data retrospektif belum dibangun</h2>
      <p>Jalankan di folder <code>webapp</code> (setelah artefak notebook (10) dipasang di <code>data/model_artifacts/</code>):</p>
      <p class="mono">python -m scripts.build_retro<br>python -m scripts.build_retro --narratives</p>
      <p class="muted">Perintah pertama menghitung ulang prediksi periode uji dan memeriksa kecocokannya dengan tabel notebook; yang kedua membuat narasi penjelas (butuh ANTHROPIC_API_KEY).</p>
    </div>
    <div id="retro-app" hidden>
      <p id="parity-note" class="muted small"></p>
      <section class="card" aria-labelledby="h-pick">
        <h2 id="h-pick">Pilih hari</h2>
        <div class="day-controls">
          <button id="day-prev" class="range" type="button" aria-label="Hari sebelumnya">◀</button>
          <input id="day-slider" type="range" min="0" max="0" value="0" aria-label="Hari uji">
          <button id="day-next" class="range" type="button" aria-label="Hari berikutnya">▶</button>
          <input id="day-picker" type="date" aria-label="Pilih tanggal">
        </div>
        <dl class="day-summary">
          <div><dt>Tanggal prediksi</dt><dd id="day-date" class="mono">—</dd></div>
          <div><dt>Penutupan</dt><dd id="day-close" class="mono">—</dd></div>
          <div><dt>Probabilitas naik</dt><dd id="day-prob" class="mono">—</dd></div>
          <div><dt>Prediksi</dt><dd id="day-pred" class="mono">—</dd></div>
          <div><dt>Kenyataan (hari berikutnya)</dt><dd id="day-actual" class="mono">—</dd></div>
        </dl>
      </section>
      <section class="card" aria-labelledby="h-rp">
        <h2 id="h-rp">Harga dan prediksi</h2>
        <p class="muted small">Panah menunjukkan arah prediksi; hijau bila benar, merah bila salah. Titik emas = hari terpilih.</p>
        <div id="chart-retro-price" class="chart mid"></div>
      </section>
      <section class="card" aria-labelledby="h-rb">
        <h2 id="h-rb">Probabilitas terhadap ambang keputusan</h2>
        <div id="chart-retro-prob" class="chart mid"></div>
      </section>
      <div class="grid-2">
        <section class="card" aria-labelledby="h-news"><h2 id="h-news">Berita dan sentimen hari itu</h2><div id="panel-news"></div></section>
        <section class="card" aria-labelledby="h-ct"><h2 id="h-ct">Kontribusi fitur</h2><div id="panel-contrib"></div></section>
        <section class="card" aria-labelledby="h-nr"><h2 id="h-nr">Penjelasan</h2><div id="panel-narrative"></div></section>
        <section class="card" aria-labelledby="h-rl"><h2 id="h-rl">Keandalan historis</h2><div id="panel-reliability"></div></section>
      </div>
    </div>
  </main>
  <footer class="footer"><p><strong>Bukan saran investasi.</strong> Hasil ini berasal dari penelitian tugas akhir; model belum terbukti lebih baik dari tebakan acak.</p><p>Grafik oleh <a href="https://www.tradingview.com/" rel="noopener">TradingView Lightweight Charts™</a>.</p></footer>
  <script type="module" src="/static/js/retro.js"></script>
</body>
</html>
```

- [ ] **Step 5: `static/js/retro.js`**

```js
import { $, cssVar, fmtDate, fmtNum, fmtUSD, getJSON, initTheme, markCapabilities } from "./common.js";
import { renderContrib, renderNarrative, renderNews, renderReliability } from "./panels.js";

initTheme();
markCapabilities();

const LC = window.LightweightCharts;
const state = { series: null, idx: 0, cache: new Map(), charts: null };
const nameOf = (v) => (v ? "NAIK" : "TURUN");

function chartOpts() {
  return {
    autoSize: true,
    layout: { background: { type: "solid", color: "transparent" }, textColor: cssVar("--text-2"), fontFamily: cssVar("--mono"), fontSize: 11 },
    grid: { vertLines: { color: cssVar("--line") }, horzLines: { color: cssVar("--line") } },
    rightPriceScale: { borderColor: cssVar("--line") }, timeScale: { borderColor: cssVar("--line"), rightOffset: 4 },
    handleScroll: { mouseWheel: false, pressedMouseMove: true, horzTouchDrag: true, vertTouchDrag: false },
    handleScale: { mouseWheel: false, pinch: true, axisPressedMouseMove: true },
  };
}

function buildCharts(s) {
  const gold = cssVar("--gold");
  const price = LC.createChart($("#chart-retro-price"), chartOpts());
  const area = price.addAreaSeries({ lineColor: gold, topColor: "rgba(230,192,104,0.25)", bottomColor: "rgba(230,192,104,0)", lineWidth: 2, priceLineVisible: false });
  area.setData(s.date.map((time, i) => ({ time, value: s.close[i] })));
  area.setMarkers(s.date.map((time, i) => ({
    time, position: s.pred[i] ? "belowBar" : "aboveBar", shape: s.pred[i] ? "arrowUp" : "arrowDown",
    color: cssVar(s.correct[i] ? "--up" : "--down"), text: "",
  })));
  const selPrice = price.addLineSeries({ lineVisible: false, lastValueVisible: false, priceLineVisible: false });

  const prob = LC.createChart($("#chart-retro-prob"), chartOpts());
  const line = prob.addLineSeries({ color: gold, lineWidth: 2, priceLineVisible: false, lastValueVisible: false });
  line.setData(s.date.map((time, i) => ({ time, value: s.prob[i] })));
  line.createPriceLine({ price: s.threshold, color: cssVar("--text-2"), lineStyle: LC.LineStyle.Dashed, axisLabelVisible: true, title: "ambang" });
  const selProb = prob.addLineSeries({ lineVisible: false, lastValueVisible: false, priceLineVisible: false });

  let syncing = false;
  [price, prob].forEach((c, k, arr) => c.timeScale().subscribeVisibleLogicalRangeChange((r) => {
    if (syncing || !r) return;
    syncing = true;
    arr.forEach((o) => { if (o !== c) o.timeScale().setVisibleLogicalRange(r); });
    syncing = false;
  }));
  price.timeScale().fitContent();
  state.charts = { price, prob, selPrice, selProb };
}

function markSelected(i) {
  const s = state.series, time = s.date[i];
  const marker = { time, position: "inBar", shape: "circle", color: cssVar("--gold"), size: 2, text: "" };
  state.charts.selPrice.setData([{ time, value: s.close[i] }]);
  state.charts.selPrice.setMarkers([marker]);
  state.charts.selProb.setData([{ time, value: s.prob[i] }]);
  state.charts.selProb.setMarkers([marker]);
}

async function loadDay(date) {
  if (!state.cache.has(date)) state.cache.set(date, await getJSON(`/api/retro/day/${date}`));
  return state.cache.get(date);
}

async function select(i) {
  const s = state.series;
  i = Math.max(0, Math.min(s.date.length - 1, i));
  state.idx = i;
  $("#day-slider").value = String(i);
  $("#day-picker").value = s.date[i];
  $("#day-date").textContent = fmtDate(s.date[i]);
  $("#day-close").textContent = fmtUSD(s.close[i]);
  $("#day-prob").textContent = fmtNum(s.prob[i], 4);
  const pred = $("#day-pred"), act = $("#day-actual");
  pred.textContent = nameOf(s.pred[i]);
  pred.className = "mono " + (s.pred[i] ? "chg up" : "chg down");
  act.textContent = `${nameOf(s.actual[i])} ${s.correct[i] ? "✓" : "✗"}`;
  act.className = "mono " + (s.correct[i] ? "chg up" : "chg down");
  markSelected(i);
  try {
    const d = await loadDay(s.date[i]);
    if (state.idx !== i) return;                                  // pengguna sudah pindah hari
    renderNews($("#panel-news"), d.headlines, d.sentiment);
    renderContrib($("#panel-contrib"), d.contributions);
    renderNarrative($("#panel-narrative"), d.narrative);
  } catch (e) {
    console.warn("Gagal memuat hari", s.date[i], e);
  }
}

async function main() {
  let s;
  try {
    s = await getJSON("/api/retro/series");
  } catch (e) {
    $("#retro-empty").hidden = false;
    return;
  }
  state.series = s;
  $("#retro-app").hidden = false;
  const p = s.parity;
  $("#parity-note").textContent = p.verified
    ? `Prediksi dihitung ulang dari model terekspor dan cocok dengan tabel notebook (akurasi ${fmtNum(p.got.Accuracy, 4)} vs ${fmtNum(p.expected.Accuracy, 4)}).`
    : "Paritas dengan tabel notebook belum terverifikasi: angka pada halaman ini belum boleh dianggap sama dengan hasil notebook.";
  const slider = $("#day-slider"), picker = $("#day-picker");
  slider.max = String(s.date.length - 1);
  picker.min = s.date[0];
  picker.max = s.date[s.date.length - 1];
  renderReliability($("#panel-reliability"), s.reliability, s);
  buildCharts(s);
  slider.addEventListener("input", () => select(Number(slider.value)));
  $("#day-prev").addEventListener("click", () => select(state.idx - 1));
  $("#day-next").addEventListener("click", () => select(state.idx + 1));
  picker.addEventListener("change", () => {
    const i = s.date.findIndex((d) => d >= picker.value);
    select(i < 0 ? s.date.length - 1 : i);
  });
  document.addEventListener("keydown", (e) => {
    if (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA") return;      // slider dan kalender menangani panah sendiri
    if (e.key === "ArrowLeft") select(state.idx - 1);
    if (e.key === "ArrowRight") select(state.idx + 1);
  });
  document.addEventListener("themechange", () => {
    const o = chartOpts();
    state.charts.price.applyOptions(o);
    state.charts.prob.applyOptions(o);
  });
  select(s.date.length - 1);
}

main();
```

- [ ] **Step 6: Seragamkan navigasi enam tautan pada semua halaman**

Jalankan dari `webapp/`:
```bash
python - <<'EOF'
import re
NAV = [("/", "Prediksi"), ("/latar-belakang", "Latar Belakang"), ("/retrospektif", "Retrospektif"),
       ("/riset", "Riset"), ("/metodologi", "Metodologi"), ("/tentang", "Tentang")]
pages = {"index.html": "/", "latar-belakang.html": "/latar-belakang", "retrospektif.html": "/retrospektif",
         "riset.html": "/riset", "metodologi.html": "/metodologi", "tentang.html": "/tentang"}
for f, cur in pages.items():
    p = "static/" + f
    s = open(p, encoding="utf-8").read()
    items = "".join(f'<a href="{h}"{chr(32) + "aria-current=" + chr(34) + "page" + chr(34) if h == cur else ""}>{t}</a>' for h, t in NAV)
    new = re.sub(r'<nav aria-label="Utama">.*?</nav>', lambda m: f'<nav aria-label="Utama">{items}</nav>', s, flags=re.S)
    assert items in new, f
    open(p, "w", encoding="utf-8").write(new)
print("ok")
EOF
grep -c 'href="/retrospektif"' static/*.html
```
Expected: setiap berkas HTML memuat tepat satu `href="/retrospektif"`.

- [ ] **Step 7: Jalankan tes**

Run: `pytest -q` → Expected: semua PASS (termasuk e2e navigasi enam tautan, retrospektif, dan tanpa gulir horizontal di `/retrospektif`). Bila nav enam tautan memunculkan gulir horizontal pada dokumen, pastikan `.topbar nav{overflow-x:auto}` tetap berlaku pada layar ≤760px (sudah ada) dan periksa elemen penyebabnya dengan `page.evaluate`.

- [ ] **Step 8: Verifikasi visual**

Jalankan server tes (skrip screenshot seperti sebelumnya) dengan `seed_retro` pada folder sementara; ambil tangkapan layar `/retrospektif` desktop dan 390px. Periksa: banner emas terlihat, grafik harga dan probabilitas selaras, titik emas pada hari terpilih, panel berita/kontribusi/narasi/keandalan terisi, label "belum terverifikasi" untuk data uji.

- [ ] **Step 9: Commit**

```bash
git add -A && git commit -m "feat: halaman retrospektif, modul panel bersama, navigasi enam tautan"
```

---

### Task 8: Penjelasan pada halaman live — job harian menyimpan blok `explain`, halaman menampilkannya

**Files:**
- Modify: `app/explain.py` (tambah `build_live_explain`), `app/jobs.py`, `static/index.html`, `static/js/predict.js`, `tests/factories.py`, `tests/e2e/conftest.py`, `tests/test_jobs.py`, `tests/e2e/test_predict_page.py`
- Create: `tests/test_explain_live.py`

**Interfaces:**
- Consumes: Task 1 (`score_detail`, `read_news_entry`, `Deps.explainer`), Task 2–3 (`explain`), Task 6 (`/api/retro/series`), Task 7 (`panels.js`).
- Produces: `explain.build_live_explain(*, predictor, frame, pred, news, as_of, stats, series=None, client=None) -> dict` dengan kunci `headlines` (`[{"title"}]`), `sentiment` (`{"has_news","scores","used"}`), `contributions`, `features`, `level`, `narrative` (`dict | None`). `predictor` perlu `models[1][0]`, `scaler`, `build_window(frame)`.
- `jobs.run_daily`: bila `deps.explainer` ada, dipanggil dengan `{"frame","preds","as_of","news"}` (`as_of` string ISO, `news` = `read_news_entry(...)` atau `None`); hasilnya disimpan di `latest["explain"]`. Pengecualian apa pun **ditelan** (dicetak) dan `explain` tidak ditulis; prediksi tetap ditulis.
- DOM halaman live: `#sec-explain` (hidden bawaan), `#live-news`, `#live-contrib`, `#live-narrative`, `#live-reliability`.

- [ ] **Step 1: Tulis tes (gagal dulu)**

`tests/test_explain_live.py`:
```python
import numpy as np
import pandas as pd
import pytest

from app.explain import build_live_explain
from app.inference import FEATURE_ORDER
from tests.factories import FakeRetroModel
from tests.test_narrative import FakeLLM


class FakePredictor:
    scaler = None
    models = {1: [FakeRetroModel()]}

    def build_window(self, frame):
        X = np.zeros((1, 20, 13), dtype="float32")
        X[0, :, 12] = 0.7                                       # Fear & Greed terskala 0,7 -> p = 0.3 + 0.28 = 0.58
        return X


def _frame():
    row = {f: 1.0 for f in FEATURE_ORDER}
    row["fear_greed_index_scaled"] = 0.7
    return pd.DataFrame([row])


def _stats():
    q = {f: np.round(np.linspace(0, 10, 101), 6).tolist() for f in FEATURE_ORDER}
    q["fear_greed_index_scaled"] = np.round(np.linspace(0, 1, 101), 6).tolist()      # median 0,5
    return {"quantiles": q}


NEWS = {"titles": ["Bitcoin naik", "ETF masuk"], "scores": {"pemahaman": 3, "detail": 2, "bullbear": 1, "mean": 2.0}}
PRED = {"prob": 0.58, "threshold": 0.4557, "direction": "NAIK"}
SERIES = {"level_cuts": [0.03, 0.08], "auc": 0.52}


def test_live_explain_block_without_llm():
    ex = build_live_explain(predictor=FakePredictor(), frame=_frame(), pred=PRED, news=NEWS, as_of="2026-10-14",
                            stats=_stats(), series=SERIES, client=None)
    assert [h["title"] for h in ex["headlines"]] == NEWS["titles"]
    assert ex["sentiment"] == {"has_news": True, "scores": NEWS["scores"], "used": 1.0}
    assert len(ex["contributions"]) == 13 and len(ex["features"]) == 13
    top = ex["contributions"][0]
    assert top["feature"] == "fear_greed_index_scaled" and top["delta_pp"] == pytest.approx(8.0, abs=1e-3)   # 100*(0.58-0.50)
    assert ex["level"] == "tinggi" and ex["narrative"] is None


def test_live_explain_without_news_and_with_llm_falls_back_to_template():
    ex = build_live_explain(predictor=FakePredictor(), frame=_frame(), pred=PRED, news=None, as_of="2026-10-14",
                            stats=_stats(), series=None, client=FakeLLM(["salah"] * 3))
    assert ex["headlines"] == [] and ex["sentiment"]["has_news"] is False and ex["sentiment"]["scores"] is None
    assert ex["level"] is None
    assert ex["narrative"]["source"] == "template" and "bukan saran investasi" in ex["narrative"]["text"]
```

Tambahkan ke `tests/test_jobs.py`:
```python
def test_explainer_result_is_stored_with_context(tmp_path):
    deps, _ = make_deps(tmp_path)
    deps.score_detail = lambda h: {"pemahaman": 1, "detail": 1, "bullbear": 1, "mean": 1.0}
    seen = {}

    def explainer(ctx):
        seen.update(ctx)
        return {"narrative": None, "contributions": []}

    deps.explainer = explainer
    latest = run_daily(deps)
    assert latest["explain"] == {"narrative": None, "contributions": []}
    assert seen["as_of"] == "2026-10-14" and 1 in seen["preds"] and "frame" in seen
    assert seen["news"]["titles"] and seen["news"]["scores"]["mean"] == 1.0
    assert read_json(deps.live_dir / "latest.json")["explain"] == latest["explain"]


def test_explainer_failure_never_blocks_the_prediction(tmp_path):
    deps, _ = make_deps(tmp_path)

    def boom(ctx):
        raise RuntimeError("llm mati")

    deps.explainer = boom
    latest = run_daily(deps)
    assert "explain" not in latest and latest["as_of"] == "2026-10-14"
    assert read_json(deps.live_dir / "latest.json")["as_of"] == "2026-10-14"           # prediksi tetap tertulis
```

Tambahkan ke `tests/e2e/test_predict_page.py`:
```python
def test_live_explain_panels_render_from_latest(page, make_server):
    url = make_server(BASE_NOW, retro=True)
    errs = collect_errors(page)
    page.goto(url + "/")
    page.wait_for_selector("#sec-explain:not([hidden])")
    assert page.locator("#live-news li").count() == 3
    assert page.locator("#live-contrib .bar-row").count() == 13
    assert "bukan saran investasi" in page.inner_text("#live-narrative")
    page.wait_for_selector("#live-reliability tbody tr")
    assert page.locator("#live-reliability tbody tr").count() == 3
    assert [e for e in errs if "404" not in e] == []


def test_live_explain_reliability_explains_when_retro_not_built(page, make_server):
    url = make_server(BASE_NOW)
    page.goto(url + "/")
    page.wait_for_selector("#sec-explain:not([hidden])")
    page.wait_for_function("document.querySelector('#live-reliability').textContent.length > 0")
    assert "build_retro" in page.inner_text("#live-reliability")


def test_live_explain_section_hidden_without_block(page, make_server):
    url = make_server(BASE_NOW, explain=False)
    page.goto(url + "/")
    page.wait_for_selector("#prediction-direction:not(:text('—'))")
    page.wait_for_timeout(500)
    assert page.is_hidden("#sec-explain")
```

Run: `pytest tests/test_explain_live.py tests/test_jobs.py -q` → Expected: FAIL (fungsi/hook belum ada).

- [ ] **Step 2: Implementasi backend**

Tambahkan di akhir `app/explain.py`:
```python
def build_live_explain(*, predictor, frame, pred, news, as_of, stats, series=None, client=None) -> dict:
    from datetime import date, timedelta
    X = predictor.build_window(frame)
    deltas = contributions_batch(predictor.models[1][0], X, replacement_vector(stats, predictor.scaler))[0]
    last = frame.iloc[-1]
    values = {f: float(last[f]) for f in FEATURE_ORDER}
    feats, contrib = feature_rows(values, stats), rank_contributions(deltas)
    prob, thr = pred["prob"], pred["threshold"]
    level = level_of(abs(prob - thr), series["level_cuts"]) if series else None
    rec = {"date": as_of, "target_date": (date.fromisoformat(as_of) + timedelta(days=1)).isoformat(),
           "prob": prob, "threshold": thr, "level": level, "features": feats, "contributions": contrib}
    narrative = generate_narrative(client, build_facts(rec, auc=(series or {}).get("auc"))) if client else None
    titles = (news or {}).get("titles", [])
    return {"headlines": [{"title": t} for t in titles],
            "sentiment": {"has_news": bool(titles), "scores": (news or {}).get("scores"),
                          "used": values["news_sentiment"]},
            "contributions": contrib, "features": feats, "level": level, "narrative": narrative}
```

`app/jobs.py` — (a) tambahkan `read_news_entry` ke impor dari `.store`; (b) di `run_daily`, tepat setelah blok `latest = {...}` dan sebelum `entry = ...`, sisipkan:
```python
    if deps.explainer is not None:
        try:
            explained = deps.explainer({"frame": frame, "preds": preds, "as_of": as_of.isoformat(),
                                        "news": read_news_entry(live, as_of)})
            if explained is not None:
                latest["explain"] = explained
        except Exception as e:  # noqa: BLE001 - penjelasan opsional; prediksi harian tidak boleh gagal karenanya
            print(f"[explain] dilewati: {e}", flush=True)
```
(c) di `make_real_deps` (cabang non-`prices_only`), setelah `predictor=Predictor.from_artifacts()` dipindah ke variabel, bangun dan teruskan hook. Ganti blok `return Deps(...)` terakhir menjadi:
```python
    from . import explain
    from .sentiment import daily_sentiment_detail
    pred = Predictor.from_artifacts()
    retro = config.CONTENT_DIR / "retro"
    stats, series = read_json(retro / "train_stats.json"), read_json(retro / "series.json")
    explainer = None
    if stats:
        explainer = lambda ctx: explain.build_live_explain(  # noqa: E731
            predictor=pred, frame=ctx["frame"], pred=ctx["preds"][1], news=ctx["news"], as_of=ctx["as_of"],
            stats=stats, series=series, client=llm)
    return Deps(
        live_dir=config.LIVE_DIR, seed_tsv=config.SEED_PRICE_TSV,
        fetch_prices=lambda start: sources.fetch_prices(http, start),
        fetch_fear_greed=lambda: sources.fetch_fear_greed(http, limit=60),
        fetch_headlines=(patient if patient_mode else (lambda f: f))(lambda day: sources.fetch_headlines(http, day)),
        score=lambda heads: daily_sentiment(llm, heads),
        predictor=pred, now=lambda: datetime.now(timezone.utc),
        score_detail=lambda heads: daily_sentiment_detail(llm, heads), explainer=explainer,
    )
```
(`explainer` bernilai `None` bila `train_stats.json` belum ada, yaitu sebelum `build_retro` dijalankan; job tetap berjalan tanpa blok `explain`.)

- [ ] **Step 3: Data uji live, fixture, dan halaman**

`tests/factories.py`: ubah tanda tangan `seed_live_dir(live_dir, content_dir, as_of=date(2026, 10, 14), demo=False, explain=True)` dan di dalam dict `latest.json`, setelah kunci `horizons`, tambahkan `**({"explain": _explain_block()} if explain else {})`. Tambahkan fungsi:
```python
def _explain_block():
    from app.explain import build_facts, feature_rows, rank_contributions, template_narrative
    from app.inference import FEATURE_ORDER
    stats = {"quantiles": {f: np.round(np.linspace(0, 10, 101), 6).tolist() for f in FEATURE_ORDER}}
    deltas = np.linspace(-3, 3, 13)
    feats, contrib = feature_rows({f: 5.0 for f in FEATURE_ORDER}, stats), rank_contributions(deltas)
    rec = {"date": "2026-10-14", "target_date": "2026-10-15", "prob": 0.52, "threshold": 0.4557, "level": "tinggi",
           "features": feats, "contributions": contrib}
    return {"headlines": [{"title": f"Judul berita {i}"} for i in range(3)],
            "sentiment": {"has_news": True, "scores": {"pemahaman": 3, "detail": 2, "bullbear": 1, "mean": 2.0}, "used": 1.67},
            "contributions": contrib, "features": feats, "level": "tinggi",
            "narrative": {"text": template_narrative(build_facts(rec, auc=0.52)), "source": "llm",
                          "attempts": 1, "temperature": 0.1}}
```
`tests/e2e/conftest.py`: ubah pemanggilan menjadi `seed_live_dir(live, content, demo=demo, explain=explain)`.

`static/index.html`: tambahkan, tepat sebelum `<section class="card" id="sec-hist"`:
```html
    <section class="card" id="sec-explain" aria-labelledby="h-explain" hidden>
      <h2 id="h-explain">Dari mana prediksi ini datang</h2>
      <div class="grid-2">
        <div><h3 class="small muted">Berita dan sentimen hari ini</h3><div id="live-news"></div></div>
        <div><h3 class="small muted">Kontribusi fitur</h3><div id="live-contrib"></div></div>
        <div><h3 class="small muted">Penjelasan</h3><div id="live-narrative"></div></div>
        <div><h3 class="small muted">Keandalan historis (periode uji)</h3><div id="live-reliability"></div></div>
      </div>
    </section>
```
`static/js/predict.js`: (a) tambahkan impor `import { renderContrib, renderNarrative, renderNews, renderReliability } from "./panels.js";`; (b) tambahkan fungsi sebelum `async function main()`:
```javascript
async function renderExplain() {
  const ex = state.latest?.explain;
  if (!ex) return;
  $("#sec-explain").hidden = false;
  renderNews($("#live-news"), ex.headlines, ex.sentiment);
  renderContrib($("#live-contrib"), ex.contributions);
  renderNarrative($("#live-narrative"), ex.narrative);
  try {
    const series = await getJSON("/api/retro/series");
    renderReliability($("#live-reliability"), series.reliability, series);
  } catch {
    const p = document.createElement("p");
    p.className = "muted";
    p.textContent = "Keandalan historis belum tersedia: jalankan python -m scripts.build_retro.";
    $("#live-reliability").replaceChildren(p);
  }
}
```
(c) di `main()`, setelah `select(state.selected);` tambahkan `renderExplain();`.

- [ ] **Step 4: Jalankan tes**

Run: `pytest -q` dua kali berturut-turut → Expected: semua PASS.

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat: panel penjelasan pada halaman live (job menyimpan blok explain, kegagalan tidak memblokir prediksi)"
```

---

### Task 9: Dokumentasi, verifikasi tampilan, dan pembangunan data asli (bila artefak ada)

**Files:**
- Modify: `README.md`, `.superpowers/sdd/progress.md`

- [ ] **Step 1: README**

Tambahkan sebelum bagian "## Tampilan demo":
````markdown
## Dashboard retrospektif
Setelah artefak notebook (10) terpasang di `data/model_artifacts/` (lihat "Ekspor artefak"):
```bash
python -m scripts.build_retro              # hitung ulang prediksi periode uji + cek paritas dengan tabel notebook
python -m scripts.build_retro --narratives # narasi Claude Haiku per hari (butuh ANTHROPIC_API_KEY; dapat dilanjutkan)
```
Skrip berhenti dengan pesan bila akurasi/F1 hasil hitung ulang berbeda lebih dari 0,002 dari baris Model F di `content/ablation.json`
(`--allow-mismatch` tetap menulis, tetapi halaman menandai paritas "belum terverifikasi"). Hasilnya di `content/retro/` dan tampil di `/retrospektif`.
Job harian (`python -m app.jobs`) menyimpan blok `explain` (berita, kontribusi fitur, narasi) pada `latest.json` bila `content/retro/train_stats.json` ada.
````

- [ ] **Step 2: Suite penuh dan pemeriksaan visual**

Run: `pytest -q` dua kali → Expected: PASS, tanpa flake. Ambil tangkapan layar `/retrospektif` dan halaman live (data sintetis dari `seed_retro` + `seed_live_dir`) desktop dan 390px; periksa label retrospektif, panel terisi, tidak ada gulir horizontal.

- [ ] **Step 3: Pembangunan data asli (hanya bila artefak notebook (10) sudah ada)**

```bash
ls ../data/model_artifacts/threshold_beku.json ../data/model_artifacts/models/model_F.keras ../data/model_artifacts/scaler.pkl
python -m scripts.build_retro
```
Expected bila artefak ada: baris `ditulis: .../content/retro (… hari uji); paritas terverifikasi: True (hitung ulang {...}, notebook {...})`. **Bila paritas gagal, JANGAN melonggarkan toleransi**: laporkan angka kedua pihak ke pengguna beserta kemungkinan penyebab (nondeterminisme GPU, cache sentimen, urutan judul).
Expected bila artefak belum ada: pesan `Artefak model belum lengkap …` (perilaku yang benar); catat di laporan akhir bahwa data retrospektif asli belum dibangun dan perlu `web_export` dari pengguna.

- [ ] **Step 4: Ledger dan commit**

Tambahkan ke `.superpowers/sdd/progress.md` ringkasan hasil, lalu:
```bash
git add -A && git commit -m "docs: README dashboard retrospektif dan langkah build_retro"
```

---

## Self-Review (diisi pembuat rencana)

**Cakupan spec:** tujuan dan kriteria (Task 4–5, 7, 8); data dan skrip pembangun, paritas, statistik latih (Task 4–5); penjelasan: kontribusi, keandalan, fakta, narasi, validator 10 pemeriksaan, template (Task 2–3); antarmuka retrospektif enam panel dan pemilih tanggal (Task 7); panel pada halaman live + blok `explain` dari job (Task 8); API retro dan validasi tanggal (Task 6); penanganan galat — data belum dibangun, narasi kosong, hari tanpa berita, paritas gagal, kunci hilang (Task 5, 7, 8; kunci hilang memakai perilaku `make_real_deps` yang ada); pengujian dan verifikasi akhir (Task 9). Cakupan horizon 1 hari saja sesuai spec.

**Konsistensi tipe:** skema `day`/`explain` (`headlines`, `sentiment`, `contributions`, `features`, `level`, `narrative`) sama pada `build_outputs`, `build_live_explain`, `factories._explain_block`, `panels.js`, dan `retro.js`. `series.json` dipakai konsisten oleh `reliability_table`, API, `renderReliability`, dan `build_live_explain` (`level_cuts`, `auc`). `Deps` menambah `score_detail` dan `explainer` opsional sehingga tes lama tidak berubah.

**Risiko yang tidak dapat diverifikasi sebelum eksekusi:** kecocokan paritas pada data asli (bergantung pada artefak ekspor notebook (10) dari pengguna); urutan lima judul pertama per hari (urutan berkas vs urutan notebook yang diurutkan tidak stabil); reproduksi persis join sentimen pada notebook (diasumsikan left-merge menurut tanggal); biaya dan waktu `--narratives`.
