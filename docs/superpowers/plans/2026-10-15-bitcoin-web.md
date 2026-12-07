# Website Prediksi Tren Bitcoin — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Membangun website (FastAPI + three.js) yang menampilkan prediksi tren Bitcoin harian (1 hari dan multi-horizon) yang diperbarui otomatis, plus hasil riset tugas akhir.

**Architecture:** Satu servis FastAPI. Job harian (`app/jobs.py`) mengambil harga (Coin Metrics), Fear & Greed (alternative.me), dan berita (GDELT), menghitung sentimen (Claude Haiku, rata-rata 3 prompt), menjalankan Model F, lalu menulis JSON snapshot. API dan halaman statis hanya membaca JSON, tanpa memanggil model atau LLM per kunjungan. Hasil riset diekspor sekali dari output notebook ke `content/*.json`.

**Tech Stack:** Python 3.12, FastAPI, httpx, pandas, scikit-learn, TensorFlow/Keras 3, anthropic SDK, pytest, pytest-playwright; frontend: HTML/ES modules, three.js 0.170.0, lightweight-charts 4.2.0, Geist Variable + Geist Mono Variable (self-hosted).

**Spec:** `docs/superpowers/specs/2026-10-15-bitcoin-web-design.md`

Semua jalur relatif terhadap `/home/hans/Dokumen/Semester 7 Sisfor/Bitcoin Prediction` (selanjutnya `ROOT`). Kode web ada di `ROOT/webapp/` (repo git baru di dalamnya; `ROOT` sendiri bukan repo git).

## Global Constraints

- Python 3.12 di venv `webapp/.venv` (venv `ROOT/.venv` memakai Python 3.14 dan tidak cocok untuk TensorFlow).
- `SEQ_LEN = 20`, `CLIP_VAL = 5.0`; Fear & Greed hanya dibagi 100 (BUKAN lewat RobustScaler); RobustScaler hanya untuk 11 fitur teknikal + `news_sentiment`.
- Urutan 13 fitur: `TECH_FEATURES` (11) + `news_sentiment` + `fear_greed_index_scaled`.
- `news_sentiment` = rata-rata 3 prompt (`pemahaman`, `detail`, `bullbear`), model `claude-haiku-4-5`, `max_tokens=5`, skor dijepit -10..10; maksimal 5 judul per hari; hari tanpa berita = NaN lalu `ffill(limit=2)` lalu 0.
- Sentimen gagal (setelah 3 percobaan) → job gagal, `latest.json` lama TIDAK ditimpa. Tidak ada nilai tebakan.
- Horizon: `[1, 3, 5, 7, 15, 20, 25, 30, 35]`; seed multi-horizon `[47, 123, 2024]`; threshold H>1 = ambang Youden validasi Model C (rata-rata probabilitas 3 seed).
- Teks UI berbahasa Indonesia; angka diformat `id-ID`. Label bukti untuk horizon yang tidak signifikan, kata demi kata: **"Belum terbukti lebih baik dari tebakan acak"**.
- Font: `Geist` dan `Geist Mono` variable, self-host woff2, `font-display: swap`. Angka memakai `font-variant-numeric: tabular-nums`.
- Warna (token CSS): latar `#0d0c0a`, emas `#e6c068`, naik `#35c08a`, turun `#ef6a5e`. Naik/turun selalu disertai panah.
- three.js dipin `0.170.0`, lightweight-charts `4.2.0`, keduanya di-self-host di `static/vendor/` (tanpa CDN saat runtime).
- `prefers-reduced-motion` mematikan animasi; tanpa WebGL halaman tetap menampilkan semua data. Semua info penting ada di DOM.
- `ANTHROPIC_API_KEY` hanya dari environment variable (atau `.env` yang di-gitignore). Tidak pernah dikirim ke frontend atau di-commit.
- Disclaimer "bukan saran investasi" tampil di footer setiap halaman.

## Review Focus

Masukan yang tidak disebut spec tetapi paling mungkin merusak pengalaman pengguna; tiap baris punya tes di task pemiliknya:

1. **Scaler dilatih dengan kolom sentimen berbeda** (mis. `news_sentiment_detail`, seperti artefak lokal 23 Sep) → harus gagal dengan pesan jelas, bukan memprediksi diam-diam salah. (Task 6)
2. **Baris harga hari berjalan yang belum selesai** muncul dari API harga → harus dibuang; `as_of` selalu hari penuh terakhir. (Task 7)
3. **Hari tanpa berita (akhir pekan/GDELT kosong)** → sentimen mengikuti `ffill` maksimal 2 hari lalu 0, bukan error. (Task 5, 7)
4. **Data basi atau belum ada** (`latest.json` hilang/lebih tua dari 2 hari) → API 404 / `age_days` dan UI menampilkan banner, bukan halaman kosong atau angka lama tanpa tanda. (Task 8, 11)
5. **Tanpa WebGL atau `prefers-reduced-motion`** → tidak ada error konsol, data tetap terbaca, kelas `no-webgl` / `data-motion="reduced"` terpasang. (Task 13)

---

### Task 1: Scaffold proyek dan environment

**Files:**
- Create: `webapp/requirements.txt`, `webapp/pytest.ini`, `webapp/.gitignore`, `webapp/app/__init__.py`, `webapp/app/config.py`, `webapp/tests/__init__.py`, `webapp/tests/conftest.py`, `webapp/tests/test_config.py`

**Interfaces:**
- Produces: `app.config` dengan konstanta `ROOT, WEBAPP, ARTIFACTS, LIVE_DIR, CONTENT_DIR, STATIC_DIR, SEQ_LEN, CLIP_VAL, HORIZONS, MH_SEEDS`.

- [ ] **Step 1: Buat repo dan environment**

```bash
cd "/home/hans/Dokumen/Semester 7 Sisfor/Bitcoin Prediction"
mkdir -p webapp/app webapp/tests webapp/scripts webapp/static webapp/content webapp/data/live
cd webapp && git init
uv venv --python 3.12 .venv
```

- [ ] **Step 2: Tulis `requirements.txt` dan `.gitignore`, lalu pasang**

`webapp/requirements.txt`:
```
fastapi>=0.115
uvicorn[standard]>=0.34
httpx>=0.28
pandas>=2.2
numpy>=1.26
scikit-learn>=1.5
tensorflow>=2.18
anthropic>=0.40
pytest>=8
pytest-playwright>=0.6
```

`webapp/.gitignore`:
```
.venv/
__pycache__/
*.pyc
.env
data/live/
.pytest_cache/
```

```bash
source .venv/bin/activate
uv pip install -r requirements.txt
python -m playwright install chromium
```
Expected: instalasi selesai tanpa error. Jika `tensorflow` gagal dipasang untuk versi Python, laporkan, jangan ganti Python tanpa memberi tahu.

- [ ] **Step 3: Pastikan model lokal bisa dimuat (menguji kecocokan versi Keras)**

```bash
python - <<'EOF'
import keras
m = keras.saving.load_model("../data/model_artifacts/models/model_F.keras")
print(m.input_shape)
EOF
```
Expected: `(None, 20, 13)`. Jika gagal dengan pesan versi Keras (model disimpan dengan Keras 3.15.1), jalankan `uv pip install "keras>=3.15"` lalu ulangi. Catat versi akhir `uv pip freeze | grep -i -E "keras|tensorflow|scikit"` ke `webapp/requirements.lock`.

- [ ] **Step 4: Tulis tes konfigurasi (gagal dulu)**

`webapp/tests/test_config.py`:
```python
from app import config


def test_constants():
    assert config.SEQ_LEN == 20
    assert config.CLIP_VAL == 5.0
    assert config.HORIZONS == [1, 3, 5, 7, 15, 20, 25, 30, 35]
    assert config.MH_SEEDS == [47, 123, 2024]
    assert config.ARTIFACTS.name == "model_artifacts"
```

`webapp/pytest.ini`:
```
[pytest]
testpaths = tests
pythonpath = .
markers =
    e2e: tes browser (Playwright)
```

Run: `pytest tests/test_config.py -v` → Expected: FAIL (`ModuleNotFoundError: app.config`).

- [ ] **Step 5: Implementasi**

`webapp/app/__init__.py`: file kosong. `webapp/tests/__init__.py`: file kosong.

`webapp/app/config.py`:
```python
import os
from pathlib import Path

WEBAPP = Path(__file__).resolve().parents[1]
ROOT = WEBAPP.parent

ARTIFACTS = Path(os.environ.get("ARTIFACTS_DIR", ROOT / "data" / "model_artifacts"))
LIVE_DIR = Path(os.environ.get("LIVE_DIR", WEBAPP / "data" / "live"))
CONTENT_DIR = Path(os.environ.get("CONTENT_DIR", WEBAPP / "content"))
STATIC_DIR = WEBAPP / "static"
SEED_PRICE_TSV = Path(os.environ.get("SEED_PRICE_TSV", ROOT / "data" / "coin_metrics.tsv"))

SEQ_LEN = 20
CLIP_VAL = 5.0
HORIZONS = [1, 3, 5, 7, 15, 20, 25, 30, 35]
MH_SEEDS = [47, 123, 2024]
```

`webapp/tests/conftest.py`:
```python
import pytest
from app import config


@pytest.fixture(scope="session")
def fixture_dir():
    return config.ARTIFACTS
```

- [ ] **Step 6: Jalankan tes**

Run: `pytest tests/test_config.py -v` → Expected: PASS.

- [ ] **Step 7: Commit**

```bash
git add -A && git commit -m "chore: scaffold webapp, config, env"
```

---

### Task 2: Indikator teknikal (`features.py`) dengan tes paritas notebook

**Files:**
- Create: `webapp/app/features.py`, `webapp/tests/test_features.py`

**Interfaces:**
- Produces: `TECH_FEATURES: list[str]` (11), `compute_features(prices: DataFrame[date, close]) -> DataFrame` (kolom `date, close, <11 fitur>`; baris awal NaN), `chart_frame(df) -> DataFrame` (kolom `date, close, MA7, MA30, MA90, RSI14, MACD, MACD_Signal, MACD_Histogram, BB_mid, BB_up, BB_dn`), `assemble_frame(feats, sent_raw: Series[index=date], fg: DataFrame[date, fear_greed_index]) -> DataFrame` (menambah `news_sentiment`, `fear_greed_index`, `fear_greed_index_scaled`).
- Consumes: `app.config` (tidak langsung).

- [ ] **Step 1: Tulis tes (gagal dulu)**

`webapp/tests/test_features.py`:
```python
import pickle

import numpy as np
import pandas as pd
import pytest

from app import config
from app.features import TECH_FEATURES, assemble_frame, chart_frame, compute_features


def _prices(n=300, seed=1):
    rng = np.random.default_rng(seed)
    close = 30000 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    return pd.DataFrame({"date": pd.date_range("2025-01-01", periods=n), "close": close})


def test_ma7_and_ranges():
    p = _prices()
    f = compute_features(p)
    assert list(f.columns[:2]) == ["date", "close"]
    assert f["MA7"].iloc[-1] == pytest.approx(p["close"].iloc[-7:].mean())
    assert f["RSI14"].dropna().between(0, 100).all()
    assert f["MA90"].iloc[:89].isna().all() and not np.isnan(f["MA90"].iloc[89])
    assert len(TECH_FEATURES) == 11


def test_bollinger_consistent_with_bb_width():
    f = compute_features(_prices())
    c = chart_frame(f).dropna()
    width = (c["BB_up"] - c["BB_dn"]) / c["BB_mid"]
    np.testing.assert_allclose(width, f.loc[c.index, "BB_width"], rtol=1e-9)


def test_assemble_frame_sentiment_ffill_and_fg_default():
    f = compute_features(_prices(120))
    last = f["date"].iloc[-1]
    idx = pd.date_range(last - pd.Timedelta(days=5), last)
    raw = pd.Series([5.0, np.nan, np.nan, np.nan, 2.0, np.nan], index=idx)
    fg = pd.DataFrame({"date": [last - pd.Timedelta(days=1)], "fear_greed_index": [80.0]})
    out = assemble_frame(f, raw, fg)
    tail = out.set_index("date").loc[idx]
    # ffill(limit=2): 5,5,5,0,2,2
    assert tail["news_sentiment"].tolist() == [5.0, 5.0, 5.0, 0.0, 2.0, 2.0]
    assert out["fear_greed_index_scaled"].iloc[-2] == pytest.approx(0.8)
    assert out["fear_greed_index_scaled"].iloc[-1] == pytest.approx(0.8)  # ffill 1 hari
    assert out["fear_greed_index_scaled"].iloc[-30] == pytest.approx(0.5)  # default 50


def test_parity_with_notebook_test_split():
    from app.sources import read_price_tsv  # modul dibuat di Task 4
    pkl = config.ARTIFACTS / "preprocessed.pkl"
    tsv = config.SEED_PRICE_TSV
    if not pkl.exists() or not tsv.exists():
        pytest.skip("preprocessed.pkl / coin_metrics.tsv tidak ada")
    test_df = pickle.load(open(pkl, "rb"))["test_df"]
    feats = compute_features(read_price_tsv(tsv))
    m = test_df[["date"] + TECH_FEATURES].merge(
        feats[["date"] + TECH_FEATURES], on="date", suffixes=("_nb", "_web"))
    assert len(m) == len(test_df)
    for f in TECH_FEATURES:
        np.testing.assert_allclose(m[f + "_web"], m[f + "_nb"], rtol=1e-6, atol=1e-9, err_msg=f)
```

Run: `pytest tests/test_features.py -v` → Expected: FAIL (modul belum ada). (Impor `app.sources` juga belum ada; itu ditangani di Step 3.)

- [ ] **Step 2: Implementasi `features.py`**

`webapp/app/features.py`:
```python
"""Indikator teknikal: disalin identik dari notebook (10), sel 2.1. Jangan ubah rumusnya."""
import numpy as np
import pandas as pd

TECH_FEATURES = [
    "daily_return", "MA7", "MA30", "MA90",
    "Vol_7", "Vol_30", "RSI14",
    "MACD", "MACD_Signal", "MACD_Histogram", "BB_width",
]


def compute_features(prices: pd.DataFrame) -> pd.DataFrame:
    df = prices[["date", "close"]].copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df["daily_return"] = df["close"].pct_change()
    df["MA7"] = df["close"].rolling(7).mean()
    df["MA30"] = df["close"].rolling(30).mean()
    df["MA90"] = df["close"].rolling(90).mean()
    df["Vol_7"] = df["daily_return"].rolling(7).std()
    df["Vol_30"] = df["daily_return"].rolling(30).std()

    delta = df["close"].diff()
    gain = delta.where(delta > 0, 0.0).ewm(com=13, min_periods=14).mean()
    loss = (-delta.where(delta < 0, 0.0)).ewm(com=13, min_periods=14).mean()
    df["RSI14"] = 100 - (100 / (1 + gain / loss.replace(0, np.nan)))

    ema12 = df["close"].ewm(span=12, adjust=False).mean()
    ema26 = df["close"].ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACD_Histogram"] = df["MACD"] - df["MACD_Signal"]

    sma20 = df["close"].rolling(20).mean()
    std20 = df["close"].rolling(20).std()
    df["BB_width"] = (4 * std20) / sma20
    return df


def chart_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df[["date", "close", "MA7", "MA30", "MA90", "RSI14",
              "MACD", "MACD_Signal", "MACD_Histogram"]].copy()
    sma = df["close"].rolling(20).mean()
    sd = df["close"].rolling(20).std()
    out["BB_mid"] = sma
    out["BB_up"] = sma + 2 * sd
    out["BB_dn"] = sma - 2 * sd
    return out


def assemble_frame(feats: pd.DataFrame, sent_raw: pd.Series, fg: pd.DataFrame) -> pd.DataFrame:
    """Tambahkan news_sentiment (ffill limit=2 lalu 0) dan Fear & Greed (ffill limit=2 lalu 50, /100)."""
    df = feats.copy()
    s = sent_raw.copy()
    s.index = pd.to_datetime(s.index)
    s = s.reindex(pd.date_range(s.index.min(), df["date"].max())).ffill(limit=2).fillna(0.0)
    df["news_sentiment"] = df["date"].map(s)

    g = fg.copy()
    g["date"] = pd.to_datetime(g["date"])
    g = g.set_index("date")["fear_greed_index"]
    full = pd.date_range(min(g.index.min(), df["date"].min()), df["date"].max())
    g = g.reindex(full).ffill(limit=2).fillna(50.0)
    df["fear_greed_index"] = df["date"].map(g)
    df["fear_greed_index_scaled"] = df["fear_greed_index"] / 100.0
    return df
```

- [ ] **Step 3: Jalankan tes yang tidak butuh `sources`**

Tes paritas mengimpor `app.sources` (dibuat di Task 4), jadi sementara dikecualikan:
Run: `pytest tests/test_features.py -v --deselect tests/test_features.py::test_parity_with_notebook_test_split` → Expected: 3 PASS. Tes paritas dijalankan di Task 4 Step 3.

- [ ] **Step 4: Commit**

```bash
git add -A && git commit -m "feat: indikator teknikal identik notebook + assemble_frame"
```

---

### Task 3: Prompt sentimen dan skor sentimen harian (`sentiment.py`)

**Files:**
- Create: `webapp/scripts/extract_prompts.py`, `webapp/app/prompts.py` (dihasilkan skrip), `webapp/app/sentiment.py`, `webapp/tests/test_sentiment.py`, `webapp/tests/test_prompts.py`

**Interfaces:**
- Produces: `app.prompts.PROMPTS: dict[str, str]` kunci `pemahaman|detail|bullbear`, masing-masing memuat tepat satu `{combined}`; `app.sentiment.SentimentError`; `parse_score(text) -> int | None`; `score_one(client, kind, headlines, sleep=time.sleep) -> int`; `daily_sentiment(client, headlines, sleep=time.sleep) -> float | None` (rata-rata 3 prompt; `None` bila `headlines` kosong).
- `client` adalah objek dengan `client.messages.create(model=..., max_tokens=..., messages=[...])` yang mengembalikan objek dengan `.content[0].text` (antarmuka anthropic SDK).

- [ ] **Step 1: Skrip ekstraksi prompt dari notebook (agar teks identik, bukan disalin tangan)**

`webapp/scripts/extract_prompts.py`:
```python
"""Ekstrak 3 prompt sentimen dari notebook (10) ke app/prompts.py (teks identik).

Pemakaian: python scripts/extract_prompts.py "<path notebook .ipynb>"
"""
import json
import re
import sys
from pathlib import Path

DEFS = {
    "pemahaman": r"def get_sentiment_score_pemahaman\w*\(",
    "detail": r"def get_sentiment_score_detail\w*\(",
    "bullbear": r"def get_sentiment_score_bullbear\w*\(",
}


def extract(nb_path: str) -> dict:
    nb = json.loads(Path(nb_path).read_text(encoding="utf-8"))
    out = {}
    for kind, pat in DEFS.items():
        found = []
        for cell in nb["cells"]:
            if cell["cell_type"] != "code":
                continue
            src = "".join(cell["source"])
            m = re.search(pat, src)
            if not m:
                continue
            p = re.search(r'prompt = f"""(.*?)"""', src[m.end():], re.S)
            found.append(p.group(1))
        assert len(found) == 1, f"{kind}: ditemukan {len(found)} definisi, harus 1"
        text = found[0]
        assert text.count("{combined}") == 1, f"{kind}: harus ada tepat satu {{combined}}"
        assert "{" not in text.replace("{combined}", ""), f"{kind}: ada kurung kurawal lain"
        assert "\\" not in text, f"{kind}: ada backslash, periksa manual"
        out[kind] = text
    return out


def main():
    prompts = extract(sys.argv[1])
    target = Path(__file__).resolve().parents[1] / "app" / "prompts.py"
    lines = ['"""DIHASILKAN oleh scripts/extract_prompts.py dari notebook (10). Jangan edit manual."""', "PROMPTS = {"]
    for k, v in prompts.items():
        lines.append(f"    {k!r}: {v!r},")
    lines.append("}")
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"ditulis: {target}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Jalankan ekstraksi dan tulis tes prompt**

```bash
python scripts/extract_prompts.py "../[NEW_DATA]_TA_Bitcoin_FINAL_Documented_(Heading_vs_Content) (10).ipynb"
```
Expected: `ditulis: .../webapp/app/prompts.py`.

`webapp/tests/test_prompts.py`:
```python
from app.prompts import PROMPTS


def test_three_prompts_with_single_placeholder():
    assert set(PROMPTS) == {"pemahaman", "detail", "bullbear"}
    for kind, text in PROMPTS.items():
        assert text.count("{combined}") == 1, kind
        assert "Respond with ONLY a single integer" in text, kind
```
Run: `pytest tests/test_prompts.py -v` → Expected: PASS.

- [ ] **Step 3: Tulis tes sentimen (gagal dulu)**

`webapp/tests/test_sentiment.py`:
```python
import pytest

from app.sentiment import SentimentError, daily_sentiment, parse_score, score_one


class _Resp:
    def __init__(self, text):
        self.content = [type("B", (), {"text": text})()]


class FakeClient:
    """Balasan berurutan; Exception di dalam daftar akan dilempar."""
    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []
        self.messages = self

    def create(self, model, max_tokens, messages):
        assert model == "claude-haiku-4-5" and max_tokens == 5
        self.prompts.append(messages[0]["content"])
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return _Resp(r)


def no_sleep(_):
    pass


def test_parse_and_clip():
    assert parse_score("  +3 ") == 3
    assert parse_score("-4") == -4
    assert parse_score("15") == 10
    assert parse_score("-99") == -10
    assert parse_score("tidak ada angka") is None


def test_daily_is_mean_of_three_prompts():
    c = FakeClient(["6", "3", "0"])
    assert daily_sentiment(c, ["Bitcoin rises"], sleep=no_sleep) == pytest.approx(3.0)
    assert len(c.prompts) == 3


def test_empty_headlines_returns_none_without_calls():
    c = FakeClient([])
    assert daily_sentiment(c, [], sleep=no_sleep) is None
    assert c.prompts == []


def test_uses_only_first_five_headlines():
    c = FakeClient(["1"])
    score_one(c, "detail", [f"h{i}" for i in range(1, 8)], sleep=no_sleep)
    assert "h5" in c.prompts[0] and "h6" not in c.prompts[0]


def test_retries_then_succeeds():
    c = FakeClient([RuntimeError("429"), "2"])
    assert score_one(c, "detail", ["x"], sleep=no_sleep) == 2


def test_raises_after_three_failures():
    c = FakeClient([RuntimeError("a"), RuntimeError("b"), "bukan angka"])
    with pytest.raises(SentimentError):
        score_one(c, "detail", ["x"], sleep=no_sleep)
```
Run: `pytest tests/test_sentiment.py -v` → Expected: FAIL (modul belum ada).

- [ ] **Step 4: Implementasi**

`webapp/app/sentiment.py`:
```python
"""Skor sentimen berita harian: rata-rata 3 prompt Claude Haiku (sama dengan notebook (10))."""
import re
import time

from .prompts import PROMPTS

MODEL = "claude-haiku-4-5"
KINDS = ("pemahaman", "detail", "bullbear")


class SentimentError(RuntimeError):
    pass


def parse_score(text: str):
    m = re.search(r"-?\d+", text.strip())
    if not m:
        return None
    return max(-10, min(10, int(m.group(0))))


def score_one(client, kind: str, headlines: list, sleep=time.sleep, retries: int = 3) -> int:
    combined = " | ".join(headlines[:5])
    prompt = PROMPTS[kind].replace("{combined}", combined)
    last = None
    for attempt in range(retries):
        try:
            resp = client.messages.create(
                model=MODEL, max_tokens=5,
                messages=[{"role": "user", "content": prompt}])
            score = parse_score(resp.content[0].text)
            if score is not None:
                return score
            last = f"balasan tidak berisi angka: {resp.content[0].text!r}"
        except Exception as e:  # noqa: BLE001 - jaringan/API apa pun diulang
            last = e
        sleep(2 ** attempt)
    raise SentimentError(f"{kind}: gagal setelah {retries} percobaan ({last})")


def daily_sentiment(client, headlines: list, sleep=time.sleep):
    if not headlines:
        return None
    return sum(score_one(client, k, headlines, sleep) for k in KINDS) / len(KINDS)
```

- [ ] **Step 5: Jalankan tes**

Run: `pytest tests/test_sentiment.py tests/test_prompts.py -v` → Expected: semua PASS.

- [ ] **Step 6: Commit**

```bash
git add -A && git commit -m "feat: prompt sentimen (diekstrak dari notebook) dan skor harian rata-rata 3 prompt"
```

---

### Task 4: Sumber data (`sources.py`)

**Files:**
- Create: `webapp/app/sources.py`, `webapp/tests/test_sources.py`

**Interfaces:**
- Produces: `read_price_tsv(path) -> DataFrame[date, close]`; `fetch_prices(http: httpx.Client, start: date) -> DataFrame[date, close]`; `fetch_fear_greed(http, limit=60) -> DataFrame[date, fear_greed_index]`; `fetch_headlines(http, day: date, sleep=time.sleep) -> list[str]` (sudah difilter: menyebut bitcoin/btc, bukan sponsor, unik); `SourceError`.
- `http` adalah `httpx.Client`; tes memakai `httpx.MockTransport`.

- [ ] **Step 1: Tulis tes (gagal dulu)**

`webapp/tests/test_sources.py`:
```python
from datetime import date

import httpx
import pandas as pd
import pytest

from app.sources import (SourceError, fetch_fear_greed, fetch_headlines,
                         fetch_prices, read_price_tsv)


def client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_read_price_tsv_utf16(tmp_path):
    p = tmp_path / "p.tsv"
    p.write_text('"Time"\t"BTC / USD Denominated Closing Price"\n"2026-04-29"\t75795.0\n"2026-04-30"\t76299.6\n',
                 encoding="utf-16")
    df = read_price_tsv(p)
    assert list(df.columns) == ["date", "close"]
    assert df["date"].iloc[-1] == pd.Timestamp("2026-04-30")
    assert df["close"].iloc[-1] == pytest.approx(76299.6)


def test_fetch_prices_parses_and_drops_missing():
    def handler(req):
        assert req.url.params["metrics"] == "PriceUSD"
        assert req.url.params["start_time"] == "2026-10-12"
        return httpx.Response(200, json={"data": [
            {"asset": "btc", "time": "2026-10-12T00:00:00.000000000Z", "PriceUSD": "100.5"},
            {"asset": "btc", "time": "2026-10-13T00:00:00.000000000Z", "PriceUSD": None},
            {"asset": "btc", "time": "2026-10-14T00:00:00.000000000Z", "PriceUSD": "102"},
        ]})
    df = fetch_prices(client(handler), date(2026, 10, 12))
    assert df["date"].tolist() == [pd.Timestamp("2026-10-12"), pd.Timestamp("2026-10-14")]
    assert df["close"].tolist() == [100.5, 102.0]


def test_fetch_fear_greed():
    def handler(req):
        return httpx.Response(200, json={"data": [
            {"value": "40", "timestamp": "1760400000"},  # 2025-10-14 00:00 UTC
            {"value": "45", "timestamp": "1760486400"},
        ]})
    df = fetch_fear_greed(client(handler), limit=2)
    assert df["fear_greed_index"].tolist() == [40.0, 45.0]
    assert df["date"].is_monotonic_increasing


def test_fetch_headlines_filters_btc_sponsor_and_dupes():
    arts = [
        {"title": "Bitcoin jumps 5%"}, {"title": "Bitcoin jumps 5%"},
        {"title": "Ethereum rallies"},
        {"title": "Best crypto to buy: Bitcoin presale"},
        {"title": "BTC holds $100k"},
    ]
    def handler(req):
        assert req.url.params["startdatetime"] == "20261014000000"
        assert req.url.params["enddatetime"] == "20261014235959"
        return httpx.Response(200, json={"articles": arts})
    assert fetch_headlines(client(handler), date(2026, 10, 14), sleep=lambda s: None) == [
        "Bitcoin jumps 5%", "BTC holds $100k"]


def test_fetch_headlines_empty_body_means_no_news():
    def handler(req):
        return httpx.Response(200, text="")
    assert fetch_headlines(client(handler), date(2026, 10, 14), sleep=lambda s: None) == []


def test_fetch_headlines_retries_429_then_raises():
    calls = {"n": 0}
    def handler(req):
        calls["n"] += 1
        return httpx.Response(429, text="slow down")
    with pytest.raises(SourceError):
        fetch_headlines(client(handler), date(2026, 10, 14), sleep=lambda s: None)
    assert calls["n"] == 4  # 1 + 3 ulang
```
Run: `pytest tests/test_sources.py -v` → Expected: FAIL (modul belum ada).

- [ ] **Step 2: Implementasi**

`webapp/app/sources.py`:
```python
"""Pengambil data eksternal. Sumber sama dengan data latih: Coin Metrics, alternative.me, GDELT."""
import re
import time
from datetime import date

import httpx
import pandas as pd

CM_URL = "https://community-api.coinmetrics.io/v4/timeseries/asset-metrics"
FNG_URL = "https://api.alternative.me/fng/"
GDELT_URL = "https://api.gdeltproject.org/api/v2/doc/doc"
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) BitcoinTrendWeb/1.0"}

BTC_RE = re.compile(r"bitcoin|btc\b", re.IGNORECASE)
SPONSOR_KEYWORDS = ["presale", "sponsored", "roi", "magacoin", "airdrop", "token sale",
                    "% climb", "% roi", "best crypto to buy", "x return", "x gains"]


class SourceError(RuntimeError):
    pass


def read_price_tsv(path) -> pd.DataFrame:
    try:
        df = pd.read_csv(path, sep="\t", encoding="utf-16")
    except UnicodeDecodeError:
        df = pd.read_csv(path, sep="\t")
    df.columns = ["date", "close"]
    df["date"] = pd.to_datetime(df["date"])
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    return df.dropna().sort_values("date").reset_index(drop=True)


def fetch_prices(http: httpx.Client, start: date) -> pd.DataFrame:
    r = http.get(CM_URL, params={"assets": "btc", "metrics": "PriceUSD", "frequency": "1d",
                                 "start_time": start.isoformat(), "page_size": 10000},
                 headers=UA)
    r.raise_for_status()
    rows = []
    for x in r.json()["data"]:
        if x.get("PriceUSD") in (None, ""):
            continue
        d = pd.to_datetime(x["time"], utc=True).tz_localize(None).normalize()
        rows.append((d, float(x["PriceUSD"])))
    return pd.DataFrame(rows, columns=["date", "close"]).sort_values("date").reset_index(drop=True)


def fetch_fear_greed(http: httpx.Client, limit: int = 60) -> pd.DataFrame:
    r = http.get(FNG_URL, params={"limit": limit, "format": "json"}, headers=UA)
    r.raise_for_status()
    df = pd.DataFrame(r.json()["data"])
    df["date"] = pd.to_datetime(df["timestamp"].astype(int), unit="s").dt.normalize()
    df["fear_greed_index"] = df["value"].astype(float)
    return df[["date", "fear_greed_index"]].sort_values("date").reset_index(drop=True)


def _is_sponsored(title: str) -> bool:
    t = title.lower()
    return any(k in t for k in SPONSOR_KEYWORDS)


def fetch_headlines(http: httpx.Client, day: date, sleep=time.sleep,
                    retries: int = 3, min_interval: float = 6.0) -> list:
    params = {"query": "bitcoin sourcelang:english", "mode": "artlist", "format": "json",
              "maxrecords": "250",
              "startdatetime": day.strftime("%Y%m%d000000"),
              "enddatetime": day.strftime("%Y%m%d235959")}
    for attempt in range(retries + 1):
        r = http.get(GDELT_URL, params=params, headers=UA)
        if r.status_code == 429:
            sleep(15 * (2 ** attempt))
            continue
        if r.status_code != 200:
            raise SourceError(f"GDELT HTTP {r.status_code} untuk {day}")
        if not r.text.strip():
            sleep(min_interval)
            return []
        try:
            arts = r.json().get("articles", [])
        except ValueError as e:
            raise SourceError(f"GDELT bukan JSON untuk {day}") from e
        seen, out = set(), []
        for a in arts:
            title = (a.get("title") or "").strip()
            if not title or title in seen or not BTC_RE.search(title) or _is_sponsored(title):
                continue
            seen.add(title)
            out.append(title)
        sleep(min_interval)  # GDELT: >= 5 detik antar permintaan
        return out
    raise SourceError(f"GDELT 429 berulang untuk {day}")
```

- [ ] **Step 3: Jalankan tes, termasuk paritas fitur dari Task 2**

Run: `pytest tests/test_sources.py tests/test_features.py -v`
Expected: semua PASS. Tes `test_parity_with_notebook_test_split` harus PASS (bukan skip) bila `data/model_artifacts/preprocessed.pkl` dan `data/coin_metrics.tsv` ada. Jika gagal pada satu fitur, JANGAN longgarkan toleransi: bandingkan rumus dengan notebook sel 2.1.

- [ ] **Step 4: Cek sumber harga live terhadap data latih (butuh internet)**

```bash
python - <<'EOF'
from datetime import date
import httpx
from app.sources import fetch_prices, read_price_tsv
from app import config
live = fetch_prices(httpx.Client(timeout=30), date(2026, 4, 20))
ref = read_price_tsv(config.SEED_PRICE_TSV)
m = ref.merge(live, on="date", suffixes=("_tsv", "_api"))
print(len(m), "hari tumpang tindih; maks selisih relatif:",
      ((m.close_api / m.close_tsv) - 1).abs().max())
print(live.tail(3))
EOF
```
Expected: ≥ 8 hari tumpang tindih dan selisih relatif maks < 1e-3. Jika lebih besar, hentikan dan laporkan (sumber harga tidak identik dengan data latih; keputusan di pengguna).

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat: sumber data harga, Fear&Greed, berita GDELT"
```

---

### Task 5: Penyimpanan snapshot (`store.py`)

**Files:**
- Create: `webapp/app/store.py`, `webapp/tests/test_store.py`

**Interfaces:**
- Produces: `atomic_write_json(path, obj)`, `read_json(path, default=None)`, `load_sentiment_log(live_dir) -> DataFrame` (index `date` Timestamp; kolom `raw` float/NaN, `count` int), `append_sentiment(live_dir, day: date, raw: float | None, count: int)`, `upsert_history(history: list, entry: dict) -> list` (ganti entri bertanggal sama, urut tanggal), `evaluate_history(history, prices: DataFrame[date, close]) -> list` (isi `actual` dan `correct` per horizon bila `date + H hari` sudah ada), `frame_to_columns(df) -> dict` (kolom→list, NaN→None, `date`→"YYYY-MM-DD", angka dibulatkan 4 desimal).

- [ ] **Step 1: Tulis tes (gagal dulu)**

`webapp/tests/test_store.py`:
```python
import json
from datetime import date

import numpy as np
import pandas as pd

from app.store import (append_sentiment, atomic_write_json, evaluate_history,
                       frame_to_columns, load_sentiment_log, read_json, upsert_history)


def test_atomic_write_and_read(tmp_path):
    p = tmp_path / "x.json"
    atomic_write_json(p, {"a": 1})
    assert read_json(p) == {"a": 1}
    assert read_json(tmp_path / "none.json", default="d") == "d"
    assert not list(tmp_path.glob("*.tmp"))


def test_sentiment_log_roundtrip_with_nan(tmp_path):
    append_sentiment(tmp_path, date(2026, 10, 13), 2.5, 4)
    append_sentiment(tmp_path, date(2026, 10, 14), None, 0)
    log = load_sentiment_log(tmp_path)
    assert log.loc[pd.Timestamp("2026-10-13"), "raw"] == 2.5
    assert np.isnan(log.loc[pd.Timestamp("2026-10-14"), "raw"])
    assert log["count"].tolist() == [4, 0]


def test_sentiment_log_empty(tmp_path):
    assert load_sentiment_log(tmp_path).empty


def test_upsert_replaces_same_date_and_sorts():
    h = [{"date": "2026-10-13", "v": 1}, {"date": "2026-10-14", "v": 1}]
    h = upsert_history(h, {"date": "2026-10-13", "v": 2})
    h = upsert_history(h, {"date": "2026-10-12", "v": 3})
    assert [e["date"] for e in h] == ["2026-10-12", "2026-10-13", "2026-10-14"]
    assert h[1]["v"] == 2


def test_evaluate_history_fills_only_matured_horizons():
    prices = pd.DataFrame({"date": pd.date_range("2026-10-01", periods=5),
                           "close": [100, 101, 99, 105, 98]})
    hist = [{"date": "2026-10-01", "horizons": {
        "1": {"direction": "NAIK"}, "3": {"direction": "NAIK"}, "7": {"direction": "TURUN"}}}]
    out = evaluate_history(hist, prices)
    h = out[0]["horizons"]
    assert h["1"] == {"direction": "NAIK", "actual": "NAIK", "correct": True}
    assert h["3"]["actual"] == "NAIK" and h["3"]["correct"] is True   # 105 > 100
    assert "actual" not in h["7"]                                      # belum jatuh tempo


def test_frame_to_columns_nan_to_null_and_json_safe():
    df = pd.DataFrame({"date": pd.to_datetime(["2026-10-01", "2026-10-02"]),
                       "x": [1.234567, np.nan]})
    cols = frame_to_columns(df)
    assert cols == {"date": ["2026-10-01", "2026-10-02"], "x": [1.2346, None]}
    json.dumps(cols)
```
Run: `pytest tests/test_store.py -v` → Expected: FAIL.

- [ ] **Step 2: Implementasi**

`webapp/app/store.py`:
```python
import csv
import json
import os
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd


def atomic_write_json(path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def read_json(path, default=None):
    path = Path(path)
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _log_path(live_dir) -> Path:
    return Path(live_dir) / "sentiment_log.csv"


def load_sentiment_log(live_dir) -> pd.DataFrame:
    p = _log_path(live_dir)
    if not p.exists():
        return pd.DataFrame({"raw": pd.Series(dtype=float), "count": pd.Series(dtype=int)},
                            index=pd.DatetimeIndex([], name="date"))
    df = pd.read_csv(p, parse_dates=["date"])
    return df.drop_duplicates("date", keep="last").set_index("date").sort_index()


def append_sentiment(live_dir, day: date, raw, count: int) -> None:
    p = _log_path(live_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    new = not p.exists()
    with open(p, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["date", "raw", "count"])
        w.writerow([day.isoformat(), "" if raw is None else repr(float(raw)), int(count)])


def upsert_history(history: list, entry: dict) -> list:
    out = [e for e in history if e["date"] != entry["date"]] + [entry]
    return sorted(out, key=lambda e: e["date"])


def evaluate_history(history: list, prices: pd.DataFrame) -> list:
    close = prices.assign(date=pd.to_datetime(prices["date"])).set_index("date")["close"]
    for e in history:
        d = pd.Timestamp(e["date"])
        for h, v in e["horizons"].items():
            if "actual" in v:
                continue
            target = d + pd.Timedelta(days=int(h))
            if target in close.index and d in close.index:
                actual = "NAIK" if close[target] > close[d] else "TURUN"
                v["actual"] = actual
                v["correct"] = v["direction"] == actual
    return history


def frame_to_columns(df: pd.DataFrame) -> dict:
    out = {}
    for c in df.columns:
        if c == "date":
            out[c] = pd.to_datetime(df[c]).dt.strftime("%Y-%m-%d").tolist()
        else:
            s = df[c].astype(float).round(4)
            out[c] = [None if np.isnan(x) else float(x) for x in s]
    return out
```

- [ ] **Step 3: Jalankan tes dan commit**

Run: `pytest tests/test_store.py -v` → Expected: PASS.
```bash
git add -A && git commit -m "feat: penyimpanan snapshot, log sentimen, evaluasi riwayat"
```

---

### Task 6: Prediktor (`inference.py`) dan threshold multi-horizon

**Files:**
- Create: `webapp/app/inference.py`, `webapp/scripts/compute_mh_thresholds.py`, `webapp/tests/test_inference.py`, `webapp/tests/test_mh_thresholds.py`

**Interfaces:**
- Consumes: `app.features.TECH_FEATURES`; `app.config` (`SEQ_LEN, CLIP_VAL, HORIZONS, MH_SEEDS, ARTIFACTS`).
- Produces: `class Predictor(scaler, models: dict[int, list], thresholds: dict[int, float])`; `Predictor.build_window(frame) -> np.ndarray (1, 20, 13) float32`; `Predictor.predict(frame) -> dict[int, {"prob": float, "threshold": float, "direction": "NAIK"|"TURUN"}]` (kunci terurut naik); `Predictor.from_artifacts(path=config.ARTIFACTS) -> Predictor`; `youden_threshold(y, p) -> float`; skrip menulis `<ARTIFACTS>/multihorizon/thresholds.json` berbentuk `{"3": 0.51, ...}`.
- `frame` = DataFrame hasil `assemble_frame`, terurut tanggal, kolom `TECH_FEATURES + ["news_sentiment", "fear_greed_index_scaled"]`.
- `models[h]` adalah daftar objek dengan `.predict(X, verbose=0)` (Keras).

- [ ] **Step 1: Tulis tes prediktor (gagal dulu)**

`webapp/tests/test_inference.py`:
```python
import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import RobustScaler

from app import config
from app.features import TECH_FEATURES
from app.inference import Predictor


def make_frame(n=30, seed=0):
    rng = np.random.default_rng(seed)
    d = {"date": pd.date_range("2026-09-01", periods=n)}
    for f in TECH_FEATURES + ["news_sentiment"]:
        d[f] = rng.normal(size=n)
    d["fear_greed_index_scaled"] = rng.uniform(0, 1, n)
    return pd.DataFrame(d)


def make_scaler(frame, sentiment_col="news_sentiment"):
    cols = TECH_FEATURES + [sentiment_col]
    return RobustScaler().fit(frame.rename(columns={"news_sentiment": sentiment_col})[cols])


class ConstModel:
    def __init__(self, p):
        self.p = p
        self.seen = None

    def predict(self, X, verbose=0):
        self.seen = X
        return np.full((len(X), 1), self.p, dtype="float32")


def test_window_shape_scaling_and_clip():
    f = make_frame()
    f.loc[f.index[-1], "Vol_7"] = 1e6  # outlier harus terpotong CLIP_VAL
    p = Predictor(make_scaler(f), {1: [ConstModel(0.6)]}, {1: 0.5})
    X = p.build_window(f)
    assert X.shape == (1, config.SEQ_LEN, 13) and X.dtype == np.float32
    assert np.abs(X[0, :, :12]).max() <= config.CLIP_VAL + 1e-6
    assert X[0, -1, 12] == pytest.approx(f["fear_greed_index_scaled"].iloc[-1], rel=1e-6)  # F&G tidak di-scale


def test_predict_direction_uses_threshold_and_ensemble_mean():
    f = make_frame()
    m = {1: [ConstModel(0.46)], 3: [ConstModel(0.2), ConstModel(0.6)]}
    p = Predictor(make_scaler(f), m, {1: 0.4557, 3: 0.5})
    out = p.predict(f)
    assert list(out) == [1, 3]
    assert out[1]["direction"] == "NAIK" and out[1]["prob"] == pytest.approx(0.46)
    assert out[3]["prob"] == pytest.approx(0.4) and out[3]["direction"] == "TURUN"
    assert out[3]["threshold"] == 0.5


def test_nan_in_window_rejected():
    f = make_frame()
    f.loc[f.index[-3], "MA30"] = np.nan
    p = Predictor(make_scaler(f), {1: [ConstModel(0.5)]}, {1: 0.5})
    with pytest.raises(ValueError, match="NaN"):
        p.build_window(f)


def test_scaler_trained_with_other_sentiment_column_fails_loudly():
    f = make_frame()
    with pytest.raises(ValueError, match="news_sentiment_detail"):
        Predictor(make_scaler(f, "news_sentiment_detail"), {1: [ConstModel(0.5)]}, {1: 0.5})


def test_real_artifacts_load_and_predict():
    path = config.ARTIFACTS
    needed = [path / "scaler.pkl", path / "models" / "model_F.keras", path / "threshold_beku.json"]
    if not all(p.exists() for p in needed):
        pytest.skip("artefak dari notebook (10) belum ada di " + str(path))
    pred = Predictor.from_artifacts(path)
    frame = pickle.load(open(path / "preprocessed.pkl", "rb"))["test_df"].tail(40)
    frame = frame.assign(news_sentiment=frame.get("news_sentiment", 0.0))
    out = pred.predict(frame)
    assert 0.0 <= out[1]["prob"] <= 1.0
```
Run: `pytest tests/test_inference.py -v` → Expected: FAIL (modul belum ada).

- [ ] **Step 2: Implementasi**

`webapp/app/inference.py`:
```python
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from . import config
from .features import TECH_FEATURES

SENTIMENT_COL = "news_sentiment"
FEATURE_ORDER = TECH_FEATURES + [SENTIMENT_COL, "fear_greed_index_scaled"]


def youden_threshold(y, p) -> float:
    fpr, tpr, th = roc_curve(y, p)
    fpr, tpr, th = fpr[1:], tpr[1:], th[1:]  # buang titik threshold=inf
    return float(th[np.argmax(tpr - fpr)])


class Predictor:
    def __init__(self, scaler, models: dict, thresholds: dict):
        names = list(getattr(scaler, "feature_names_in_", []))
        expected = TECH_FEATURES + [SENTIMENT_COL]
        if names != expected:
            raise ValueError(
                f"Scaler dilatih dengan kolom {names[-1] if names else '?'} bukan '{SENTIMENT_COL}'. "
                "Ekspor ulang scaler.pkl dan model dari notebook (10) (lihat spec bagian 10).")
        self.scaler = scaler
        self.models = {int(h): list(m) for h, m in models.items()}
        self.thresholds = {int(h): float(t) for h, t in thresholds.items()}

    def build_window(self, frame: pd.DataFrame) -> np.ndarray:
        w = frame.sort_values("date").tail(config.SEQ_LEN)
        if len(w) < config.SEQ_LEN:
            raise ValueError(f"Butuh {config.SEQ_LEN} hari, hanya ada {len(w)}")
        feats = w[FEATURE_ORDER]
        if feats.isna().any().any():
            raise ValueError("Window berisi NaN: " + ", ".join(feats.columns[feats.isna().any()]))
        scaled = np.clip(self.scaler.transform(w[TECH_FEATURES + [SENTIMENT_COL]]),
                         -config.CLIP_VAL, config.CLIP_VAL)
        fg = w[["fear_greed_index_scaled"]].to_numpy()
        return np.hstack([scaled, fg]).astype("float32")[None, :, :]

    def predict(self, frame: pd.DataFrame) -> dict:
        X = self.build_window(frame)
        out = {}
        for h in sorted(self.models):
            prob = float(np.mean([float(m.predict(X, verbose=0).ravel()[0]) for m in self.models[h]]))
            thr = self.thresholds[h]
            out[h] = {"prob": prob, "threshold": thr, "direction": "NAIK" if prob > thr else "TURUN"}
        return out

    @classmethod
    def from_artifacts(cls, path=config.ARTIFACTS) -> "Predictor":
        import keras  # impor lambat; hanya saat benar-benar memuat model

        path = Path(path)
        scaler = pickle.load(open(path / "scaler.pkl", "rb"))
        load = keras.saving.load_model
        models = {1: [load(path / "models" / "model_F.keras")]}
        thresholds = {1: float(json.load(open(path / "threshold_beku.json"))["THRESHOLD_OPTIMAL"])}
        mh = path / "multihorizon"
        mh_thr_file = mh / "thresholds.json"
        mh_thr = json.load(open(mh_thr_file)) if mh_thr_file.exists() else {}
        for h in config.HORIZONS[1:]:
            files = [mh / f"F_h{h}_s{s}.keras" for s in config.MH_SEEDS]
            if str(h) in mh_thr and all(f.exists() for f in files):
                models[h] = [load(f) for f in files]
                thresholds[h] = float(mh_thr[str(h)])
        return cls(scaler, models, thresholds)
```

- [ ] **Step 3: Tes dan implementasi skrip threshold**

`webapp/tests/test_mh_thresholds.py`:
```python
import json

import numpy as np

from scripts.compute_mh_thresholds import compute


def test_youden_from_mean_of_seed_probabilities(tmp_path):
    mh = tmp_path / "multihorizon"
    mh.mkdir()
    rng = np.random.default_rng(0)
    yv = rng.integers(0, 2, 200)
    for s in (47, 123, 2024):
        pv = np.clip(0.5 + (yv - 0.5) * 0.3 + rng.normal(0, 0.1, 200), 0, 1)
        np.savez(mh / f"C_h3_s{s}.npz", pv=pv, pt=pv, yv=yv, yt=yv, base_tr=0.5)
    out = compute(tmp_path, horizons=[3, 5], seeds=[47, 123, 2024])
    assert set(out) == {"3"}            # H=5 tidak punya berkas -> dilewati
    assert 0.3 < out["3"] < 0.7
    assert json.loads((mh / "thresholds.json").read_text()) == out
```
Buat `webapp/scripts/__init__.py` (kosong).

Run: `pytest tests/test_mh_thresholds.py -v` → Expected: FAIL.

`webapp/scripts/compute_mh_thresholds.py`:
```python
"""Hitung threshold per horizon = Youden dari rata-rata probabilitas validasi Model C (3 seed).

Pemakaian: python -m scripts.compute_mh_thresholds
Butuh <ARTIFACTS>/multihorizon/C_h{H}_s{seed}.npz (dari notebook sel M1).
"""
import json
from pathlib import Path

import numpy as np

from app import config
from app.inference import youden_threshold


def compute(artifacts: Path, horizons=None, seeds=None) -> dict:
    horizons = horizons or config.HORIZONS[1:]
    seeds = seeds or config.MH_SEEDS
    mh = Path(artifacts) / "multihorizon"
    out = {}
    for h in horizons:
        files = [mh / f"C_h{h}_s{s}.npz" for s in seeds]
        if not all(f.exists() for f in files):
            continue
        data = [np.load(f) for f in files]
        pv = np.mean([d["pv"] for d in data], axis=0)
        out[str(h)] = youden_threshold(data[0]["yv"], pv)
    (mh / "thresholds.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    res = compute(config.ARTIFACTS)
    print("threshold per horizon:", res)
    missing = [h for h in config.HORIZONS[1:] if str(h) not in res]
    if missing:
        print("BELUM ADA berkas C_h*_s*.npz untuk horizon:", missing)
```

- [ ] **Step 4: Jalankan semua tes task ini**

Run: `pytest tests/test_inference.py tests/test_mh_thresholds.py -v`
Expected: PASS; `test_real_artifacts_load_and_predict` akan SKIP sampai artefak notebook (10) ada, atau FAIL dengan pesan "Scaler dilatih dengan kolom news_sentiment_detail" bila artefak lama 23 Sep masih terpasang. Itu perilaku yang diharapkan (Review Focus 1), bukan bug.

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat: prediktor Model F + multi-horizon, guard scaler, skrip threshold"
```

---

### Task 7: Job harian (`jobs.py`)

**Files:**
- Create: `webapp/app/jobs.py`, `webapp/tests/test_jobs.py`, `webapp/tests/factories.py`

**Interfaces:**
- Consumes: `features.compute_features/assemble_frame/chart_frame`, `store.*`, `config.*`, `Predictor.predict`, `sources.*`, `sentiment.daily_sentiment`.
- Produces: `Deps` (dataclass: `live_dir, seed_tsv, fetch_prices(start)->df, fetch_fear_greed()->df, fetch_headlines(day)->list, score(headlines)->float|None, predictor, now()->datetime`); `run_daily(deps, force=False) -> dict | None` (None bila sudah mutakhir); `make_real_deps() -> Deps`; CLI `python -m app.jobs [--force]`.
- Berkas keluaran di `live_dir`: `prices.csv`, `sentiment_log.csv`, `latest.json`, `history.json`, `chart.json`.
- `latest.json`: `{"as_of","generated_at","close","change_pct","inputs":{"news_sentiment","news_sentiment_raw","headline_count","fear_greed_index"},"horizons":{"<H>":{"prob","threshold","direction","target_date"}}}`.
- `history.json`: daftar `{"date","close","horizons":{"<H>":{"prob","direction","threshold", ["actual","correct"]}}}`.

- [ ] **Step 1: Pabrik data uji bersama (dipakai juga oleh tes API dan e2e)**

`webapp/tests/factories.py`:
```python
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd

from app.features import compute_features, chart_frame
from app.store import atomic_write_json, frame_to_columns


def synthetic_prices(end: date, n=400, seed=1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 60000 * np.exp(np.cumsum(rng.normal(0.0005, 0.02, n)))
    dates = pd.date_range(end=pd.Timestamp(end), periods=n)
    return pd.DataFrame({"date": dates, "close": close})


class FakePredictor:
    def __init__(self):
        self.frames = []

    def predict(self, frame):
        self.frames.append(frame.copy())
        return {1: {"prob": 0.6, "threshold": 0.4557, "direction": "NAIK"},
                3: {"prob": 0.45, "threshold": 0.5, "direction": "TURUN"}}


def seed_live_dir(live_dir, content_dir, as_of=date(2026, 10, 14)):
    """Isi live_dir dan content_dir dengan data sintetis yang bentuknya sama dengan keluaran job."""
    prices = synthetic_prices(as_of)
    feats = compute_features(prices)
    atomic_write_json(live_dir / "chart.json", frame_to_columns(chart_frame(feats)))
    atomic_write_json(live_dir / "latest.json", {
        "as_of": as_of.isoformat(), "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "close": round(float(prices.close.iloc[-1]), 2), "change_pct": -1.33,
        "inputs": {"news_sentiment": 1.67, "news_sentiment_raw": 2.0, "headline_count": 5, "fear_greed_index": 63.0},
        "horizons": {
            "1": {"prob": 0.52, "threshold": 0.4557, "direction": "NAIK",
                  "target_date": (as_of + timedelta(days=1)).isoformat()},
            "7": {"prob": 0.44, "threshold": 0.5, "direction": "TURUN",
                  "target_date": (as_of + timedelta(days=7)).isoformat()}}})
    hist = []
    for i in range(10, 0, -1):
        d = as_of - timedelta(days=i)
        hist.append({"date": d.isoformat(), "close": 1.0, "horizons": {
            "1": {"prob": 0.5, "threshold": 0.4557, "direction": "NAIK",
                  "actual": "NAIK" if i % 2 else "TURUN", "correct": bool(i % 2)},
            "7": {"prob": 0.4, "threshold": 0.5, "direction": "TURUN"}}})
    atomic_write_json(live_dir / "history.json", hist)
    atomic_write_json(content_dir / "multihorizon_evidence.json", {
        "7": {"auc": 0.515, "ci_lo": 0.42, "ci_hi": 0.61, "p_holm": 1.0, "significant": False,
              "label": "Belum terbukti lebih baik dari tebakan acak"}})
    atomic_write_json(content_dir / "ablation.json", [
        {"Model": "A", "Deskripsi": "Logistic Regression", "N Fitur": 11, "Accuracy": 0.4942,
         "Precision": 0.4848, "Recall": 0.3738, "F1-Weighted": 0.4870},
        {"Model": "F", "Deskripsi": "LSTM + Sentimen + F&G", "N Fitur": 13, "Accuracy": 0.51,
         "Precision": 0.5, "Recall": 0.5, "F1-Weighted": 0.5}])
    return feats
```

- [ ] **Step 2: Tulis tes job (gagal dulu)**

`webapp/tests/test_jobs.py`:
```python
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd
import pytest

from app.jobs import Deps, run_daily
from app.sentiment import SentimentError
from app.store import atomic_write_json, load_sentiment_log, read_json
from tests.factories import FakePredictor, synthetic_prices

NOW = datetime(2026, 10, 15, 1, 0, tzinfo=timezone.utc)


def make_deps(tmp_path, *, seed_end=date(2026, 10, 12), api_days=(13, 14, 15),
              headlines=None, score=None, predictor=None):
    live = tmp_path / "live"
    live.mkdir()
    synthetic_prices(seed_end).to_csv(live / "prices.csv", index=False)
    last = float(pd.read_csv(live / "prices.csv")["close"].iloc[-1])
    calls = {"score": [], "headlines": []}

    def fetch_prices(start):
        rows = [(pd.Timestamp(2026, 10, d), last * (1 + 0.01 * i)) for i, d in enumerate(api_days, 1)
                if pd.Timestamp(2026, 10, d) >= pd.Timestamp(start)]
        return pd.DataFrame(rows, columns=["date", "close"])

    def fetch_headlines(day):
        calls["headlines"].append(day)
        return (headlines or (lambda d: ["Bitcoin up"]))(day)

    def _score(h):
        calls["score"].append(h)
        return (score or (lambda h: 2.0))(h)

    deps = Deps(live_dir=live, seed_tsv=tmp_path / "none.tsv", fetch_prices=fetch_prices,
                fetch_fear_greed=lambda: pd.DataFrame({"date": pd.date_range("2026-08-01", "2026-10-14"),
                                                       "fear_greed_index": 55.0}),
                fetch_headlines=fetch_headlines, score=_score,
                predictor=predictor or FakePredictor(), now=lambda: NOW)
    return deps, calls


def test_run_writes_snapshot_and_drops_incomplete_today(tmp_path):
    deps, calls = make_deps(tmp_path)
    latest = run_daily(deps)
    assert latest["as_of"] == "2026-10-14"                      # 15 Okt (hari berjalan) dibuang
    assert "2026-10-15" not in (deps.live_dir / "prices.csv").read_text()
    assert set(latest["horizons"]) == {"1", "3"}
    assert latest["horizons"]["1"]["target_date"] == "2026-10-15"
    assert latest["inputs"]["fear_greed_index"] == 55.0
    log = load_sentiment_log(deps.live_dir)
    assert len(log) >= 22                                        # window 20 hari + 2 hari untuk ffill
    hist = read_json(deps.live_dir / "history.json")
    assert hist[-1]["date"] == "2026-10-14" and "prob" in hist[-1]["horizons"]["1"]
    chart = read_json(deps.live_dir / "chart.json")
    assert chart["date"][-1] == "2026-10-14" and "RSI14" in chart


def test_idempotent_second_run(tmp_path):
    deps, calls = make_deps(tmp_path)
    run_daily(deps)
    n = len(calls["score"])
    assert run_daily(deps) is None
    assert len(calls["score"]) == n
    assert run_daily(deps, force=True) is not None


def test_no_news_today_uses_ffill_not_error(tmp_path):
    def headlines(day):
        return [] if day == date(2026, 10, 14) else ["Bitcoin up"]
    deps, _ = make_deps(tmp_path, headlines=headlines, score=lambda h: 4.0)
    fp = deps.predictor
    latest = run_daily(deps)
    last = fp.frames[-1].iloc[-1]
    assert last["news_sentiment"] == 4.0                         # ffill dari 13 Okt
    assert latest["inputs"]["news_sentiment_raw"] is None
    assert latest["inputs"]["headline_count"] == 0


def test_sentiment_failure_keeps_previous_latest(tmp_path):
    def boom(h):
        raise SentimentError("api mati")
    deps, _ = make_deps(tmp_path, score=boom)
    atomic_write_json(deps.live_dir / "latest.json", {"as_of": "2026-10-12", "sentinel": True, "horizons": {}})
    with pytest.raises(SentimentError):
        run_daily(deps)
    assert read_json(deps.live_dir / "latest.json")["sentinel"] is True


def test_history_gets_outcome_when_matured(tmp_path):
    deps, _ = make_deps(tmp_path, seed_end=date(2026, 10, 12), api_days=(13, 14))
    atomic_write_json(deps.live_dir / "history.json", [
        {"date": "2026-10-12", "close": 1.0,
         "horizons": {"1": {"prob": 0.6, "direction": "NAIK", "threshold": 0.4557}}}])
    run_daily(deps)
    hist = read_json(deps.live_dir / "history.json")
    assert hist[0]["horizons"]["1"]["actual"] == "NAIK"          # close 13 Okt > 12 Okt (harga sintetis naik)
    assert hist[0]["horizons"]["1"]["correct"] is True
    assert "actual" not in hist[-1]["horizons"]["1"]            # entri 14 Okt: target 15 Okt belum ada
```

Run: `pytest tests/test_jobs.py -v` → Expected: FAIL (modul belum ada).

- [ ] **Step 3: Implementasi**

`webapp/app/jobs.py`:
```python
"""Job harian: harga -> fitur -> sentimen -> prediksi -> snapshot JSON.

Pemakaian: python -m app.jobs [--force]
"""
import argparse
import os
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd

from . import config
from .features import TECH_FEATURES, assemble_frame, chart_frame, compute_features
from .store import (append_sentiment, atomic_write_json, evaluate_history, frame_to_columns,
                    load_sentiment_log, read_json, upsert_history)


@dataclass
class Deps:
    live_dir: Path
    seed_tsv: Path
    fetch_prices: Callable[[date], pd.DataFrame]
    fetch_fear_greed: Callable[[], pd.DataFrame]
    fetch_headlines: Callable[[date], list]
    score: Callable[[list], Optional[float]]
    predictor: Any
    now: Callable[[], datetime]


def load_prices(live_dir: Path, seed_tsv: Path) -> pd.DataFrame:
    p = live_dir / "prices.csv"
    if p.exists():
        return pd.read_csv(p, parse_dates=["date"])
    from .sources import read_price_tsv
    return read_price_tsv(seed_tsv)


def refresh_prices(prices: pd.DataFrame, fetch, today: date) -> pd.DataFrame:
    start = prices["date"].max().date() + timedelta(days=1)
    if start < today:
        new = fetch(start)
        prices = pd.concat([prices, new]).drop_duplicates("date", keep="last")
    prices = prices[prices["date"] < pd.Timestamp(today)]  # buang hari berjalan yang belum selesai
    return prices.sort_values("date").reset_index(drop=True)


def ensure_sentiment(live_dir: Path, days: list, fetch_headlines, score) -> pd.DataFrame:
    log = load_sentiment_log(live_dir)
    for day in days:
        ts = pd.Timestamp(day)
        if ts in log.index:
            continue
        heads = fetch_headlines(day)
        raw = score(heads) if heads else None
        append_sentiment(live_dir, day, raw, len(heads))
        log.loc[ts, "raw"] = np.nan if raw is None else raw
        log.loc[ts, "count"] = len(heads)
    return log.sort_index()


def run_daily(deps: Deps, force: bool = False):
    live = deps.live_dir
    live.mkdir(parents=True, exist_ok=True)
    today = deps.now().astimezone(timezone.utc).date()

    prices = refresh_prices(load_prices(live, deps.seed_tsv), deps.fetch_prices, today)
    prices.to_csv(live / "prices.csv", index=False)
    as_of = prices["date"].max().date()

    previous = read_json(live / "latest.json")
    if previous and previous.get("as_of") == as_of.isoformat() and not force:
        return None

    feats = compute_features(prices)
    window_days = [d.date() for d in feats.dropna(subset=TECH_FEATURES)["date"].iloc[-config.SEQ_LEN:]]
    if len(window_days) < config.SEQ_LEN or (window_days[-1] - window_days[0]).days != config.SEQ_LEN - 1:
        raise RuntimeError("Data harga tidak cukup atau berlubang untuk window 20 hari")
    first = window_days[0] - timedelta(days=2)  # 2 hari sebelum window, untuk ffill(limit=2)
    days = [first + timedelta(days=i) for i in range((as_of - first).days + 1)]

    sent = ensure_sentiment(live, days, deps.fetch_headlines, deps.score)
    fg = deps.fetch_fear_greed()
    frame = assemble_frame(feats, sent["raw"], fg)
    frame = frame[frame["date"] <= pd.Timestamp(as_of)]

    preds = deps.predictor.predict(frame)

    close, prev_close = float(prices["close"].iloc[-1]), float(prices["close"].iloc[-2])
    last = frame.iloc[-1]
    raw_today = sent.loc[pd.Timestamp(as_of), "raw"]
    latest = {
        "as_of": as_of.isoformat(),
        "generated_at": deps.now().astimezone(timezone.utc).isoformat(timespec="seconds"),
        "close": round(close, 2),
        "change_pct": round((close / prev_close - 1) * 100, 2),
        "inputs": {
            "news_sentiment": round(float(last["news_sentiment"]), 3),
            "news_sentiment_raw": None if np.isnan(raw_today) else round(float(raw_today), 3),
            "headline_count": int(sent.loc[pd.Timestamp(as_of), "count"]),
            "fear_greed_index": float(last["fear_greed_index"]),
        },
        "horizons": {str(h): {**v, "target_date": (as_of + timedelta(days=h)).isoformat()}
                     for h, v in preds.items()},
    }
    entry = {"date": as_of.isoformat(), "close": round(close, 2),
             "horizons": {str(h): {k: v[k] for k in ("prob", "direction", "threshold")}
                          for h, v in preds.items()}}
    history = upsert_history(read_json(live / "history.json", []), entry)
    history = evaluate_history(history, prices)

    atomic_write_json(live / "chart.json", frame_to_columns(chart_frame(feats)))
    atomic_write_json(live / "history.json", history)
    atomic_write_json(live / "latest.json", latest)  # terakhir: hanya tertulis jika semua langkah sukses
    return latest


def make_real_deps() -> Deps:
    import anthropic
    import httpx

    from .inference import Predictor
    from .sentiment import daily_sentiment
    from . import sources

    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        raise SystemExit("ANTHROPIC_API_KEY belum diset (environment variable atau .env)")
    http = httpx.Client(timeout=30, follow_redirects=True)
    llm = anthropic.Anthropic(api_key=key)
    return Deps(
        live_dir=config.LIVE_DIR, seed_tsv=config.SEED_PRICE_TSV,
        fetch_prices=lambda start: sources.fetch_prices(http, start),
        fetch_fear_greed=lambda: sources.fetch_fear_greed(http, limit=60),
        fetch_headlines=lambda day: sources.fetch_headlines(http, day),
        score=lambda heads: daily_sentiment(llm, heads),
        predictor=Predictor.from_artifacts(),
        now=lambda: datetime.now(timezone.utc),
    )


def _load_dotenv():
    for p in (config.WEBAPP / ".env", config.ROOT / ".env", config.ROOT / "scripts" / ".env"):
        if p.exists():
            for line in p.read_text().splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, _, v = line.partition("=")
                    os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


if __name__ == "__main__":
    _load_dotenv()
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="hitung ulang walau sudah mutakhir")
    result = run_daily(make_real_deps(), force=ap.parse_args().force)
    print("sudah mutakhir" if result is None else f"as_of={result['as_of']} horizons={list(result['horizons'])}")
```

- [ ] **Step 4: Jalankan tes**

Run: `pytest tests/test_jobs.py -v` → Expected: semua PASS. Bila `test_run_writes_snapshot...` gagal pada panjang log, periksa bahwa `days` mencakup `window_days[0]-2` sampai `as_of`.

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat: job harian dengan snapshot atomik dan guard hari tidak lengkap"
```

---

### Task 8: API dan penjadwal (`main.py`, `scheduler.py`)

**Files:**
- Create: `webapp/app/main.py`, `webapp/app/scheduler.py`, `webapp/tests/test_api.py`, `webapp/tests/test_scheduler.py`

**Interfaces:**
- Consumes: `store.read_json`, `config.*`, `jobs.make_real_deps/run_daily` (hanya di scheduler).
- Produces: `create_app(live_dir=..., content_dir=..., static_dir=..., now=...) -> FastAPI`; rute `GET /api/prediction/latest` (menambah `age_days` dan `evidence` per horizon dari `content/multihorizon_evidence.json`; 404 bila belum ada), `/api/prediction/history`, `/api/prices` (isi `chart.json`; 404 bila belum ada), `/api/research/{name}` (nama `^[a-z0-9_]+$`, baca `content/{name}.json`; 404 bila tidak ada), `/healthz`, halaman `/`, `/riset`, `/metodologi` dari `static/*.html`; `scheduler.next_run_after(now, hour=0, minute=30) -> datetime`.

- [ ] **Step 1: Tulis tes (gagal dulu)**

`webapp/tests/test_api.py`:
```python
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from tests.factories import seed_live_dir

NOW = datetime(2026, 10, 15, 3, 0, tzinfo=timezone.utc)


@pytest.fixture
def paths(tmp_path):
    live, content, static = tmp_path / "live", tmp_path / "content", tmp_path / "static"
    for p in (live, content, static):
        p.mkdir()
    (static / "index.html").write_text("<h1>home</h1>")
    return live, content, static


def make_client(paths, seeded=True):
    live, content, static = paths
    if seeded:
        seed_live_dir(live, content)
    return TestClient(create_app(live, content, static, now=lambda: NOW))


def test_latest_adds_age_and_evidence(paths):
    r = make_client(paths).get("/api/prediction/latest")
    assert r.status_code == 200
    d = r.json()
    assert d["age_days"] == 1
    assert d["horizons"]["7"]["evidence"]["label"] == "Belum terbukti lebih baik dari tebakan acak"
    assert d["horizons"]["1"]["evidence"] is None


def test_latest_404_when_missing_and_prices_404(paths):
    c = make_client(paths, seeded=False)
    assert c.get("/api/prediction/latest").status_code == 404
    assert c.get("/api/prices").status_code == 404
    assert c.get("/healthz").json() == {"status": "ok"}


def test_history_and_prices_and_research(paths):
    c = make_client(paths)
    assert len(c.get("/api/prediction/history").json()) == 10
    assert "RSI14" in c.get("/api/prices").json()
    assert c.get("/api/research/ablation").json()[0]["Model"] == "A"
    assert c.get("/api/research/tidak_ada").status_code == 404


@pytest.mark.parametrize("bad", ["..%2Flive%2Flatest", "a.b", "A", "x y"])
def test_research_name_whitelist(paths, bad):
    assert make_client(paths).get(f"/api/research/{bad}").status_code in (404, 422)


def test_home_page_served(paths):
    r = make_client(paths).get("/")
    assert r.status_code == 200 and "home" in r.text
```

`webapp/tests/test_scheduler.py`:
```python
from datetime import datetime, timezone

from app.scheduler import next_run_after


def test_next_run_same_day_before_and_next_day_after():
    before = datetime(2026, 10, 15, 0, 10, tzinfo=timezone.utc)
    after = datetime(2026, 10, 15, 0, 31, tzinfo=timezone.utc)
    assert next_run_after(before) == datetime(2026, 10, 15, 0, 30, tzinfo=timezone.utc)
    assert next_run_after(after) == datetime(2026, 10, 16, 0, 30, tzinfo=timezone.utc)
```
Run: `pytest tests/test_api.py tests/test_scheduler.py -v` → Expected: FAIL.

- [ ] **Step 2: Implementasi**

`webapp/app/scheduler.py`:
```python
import asyncio
import logging
from datetime import datetime, timedelta, timezone

log = logging.getLogger("scheduler")


def next_run_after(now: datetime, hour: int = 0, minute: int = 30) -> datetime:
    run = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    return run if run > now else run + timedelta(days=1)


def _run_once():
    from . import jobs
    jobs._load_dotenv()
    try:
        result = jobs.run_daily(jobs.make_real_deps())
        log.info("job harian selesai: %s", "mutakhir" if result is None else result["as_of"])
    except Exception:  # noqa: BLE001 - kegagalan dicatat; snapshot lama tetap dipakai
        log.exception("job harian gagal; snapshot lama dipertahankan")


async def run_forever():
    while True:
        now = datetime.now(timezone.utc)
        await asyncio.sleep((next_run_after(now) - now).total_seconds())
        await asyncio.to_thread(_run_once)
```

`webapp/app/main.py`:
```python
import asyncio
import os
import re
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import config
from .store import read_json

NAME_RE = re.compile(r"^[a-z0-9_]+$")


def create_app(live_dir=config.LIVE_DIR, content_dir=config.CONTENT_DIR,
               static_dir=config.STATIC_DIR, now=lambda: datetime.now(timezone.utc)) -> FastAPI:
    live_dir, content_dir, static_dir = Path(live_dir), Path(content_dir), Path(static_dir)

    @asynccontextmanager
    async def lifespan(_app):
        task = None
        if os.environ.get("RUN_SCHEDULER") == "1":
            from .scheduler import run_forever
            task = asyncio.create_task(run_forever())
        yield
        if task:
            task.cancel()

    app = FastAPI(title="Prediksi Tren Bitcoin", lifespan=lifespan)
    app.add_middleware(GZipMiddleware, minimum_size=1000)

    @app.get("/api/prediction/latest")
    def latest():
        d = read_json(live_dir / "latest.json")
        if d is None:
            raise HTTPException(404, "Prediksi belum tersedia")
        evidence = read_json(content_dir / "multihorizon_evidence.json", {})
        for h, v in d["horizons"].items():
            v["evidence"] = evidence.get(h)
        d["age_days"] = (now().astimezone(timezone.utc).date()
                         - datetime.fromisoformat(d["as_of"]).date()).days
        return d

    @app.get("/api/prediction/history")
    def history():
        return read_json(live_dir / "history.json", [])

    @app.get("/api/prices")
    def prices():
        d = read_json(live_dir / "chart.json")
        if d is None:
            raise HTTPException(404, "Data harga belum tersedia")
        return d

    @app.get("/api/research/{name}")
    def research(name: str):
        if not NAME_RE.match(name):
            raise HTTPException(404, "Tidak ditemukan")
        d = read_json(content_dir / f"{name}.json")
        if d is None:
            raise HTTPException(404, "Tidak ditemukan")
        return d

    @app.get("/healthz")
    def healthz():
        return {"status": "ok"}

    for route, fname in (("/", "index.html"), ("/riset", "riset.html"), ("/metodologi", "metodologi.html")):
        def page(fname=fname):
            f = static_dir / fname
            if not f.exists():
                raise HTTPException(404, "Halaman belum ada")
            return FileResponse(f)
        app.get(route, include_in_schema=False)(page)

    app.mount("/static", StaticFiles(directory=static_dir), name="static")
    return app


app = create_app()
```
Catatan: `app = create_app()` di akhir modul memakai path default; saat impor di tes tidak masalah karena `static_dir` ada (dibuat Task 1).

- [ ] **Step 3: Jalankan tes**

Run: `pytest tests/test_api.py tests/test_scheduler.py -v` → Expected: PASS. Untuk `test_research_name_whitelist`, 404 atau 422 sama-sama diterima.

- [ ] **Step 4: Jalankan seluruh suite backend**

Run: `pytest -q -m "not e2e"` → Expected: semua PASS (kecuali skip bertanda artefak).

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat: API read-only, halaman, penjadwal harian opsional"
```

---

### Task 9: Ekspor hasil riset dari notebook (`export_research.py`)

**Files:**
- Create: `webapp/scripts/export_research.py`, `webapp/tests/test_export_research.py`
- Output: `webapp/content/{ablation,multiseed,multihorizon,multihorizon_evidence,holding_period,permutation_importance}.json`, `webapp/static/research/*.png`

**Interfaces:**
- Produces: `parse_html_table(html: str) -> list[dict]` (angka diubah ke float/int, `NaN`→`None`, `True/False`→bool, kolom indeks kosong dibuang); `find_tables(nb: dict, marker: str) -> list[list[dict]]` (semua tabel `text/html` dari sel kode pertama yang kodenya memuat `marker`); `build_evidence(rows) -> dict`; CLI mengekspor semua keluaran di atas.
- Kunci `multihorizon_evidence.json`: `{"<H>": {"auc","ci_lo","ci_hi","p_holm","significant","label"}}`. `label` = `"Belum terbukti lebih baik dari tebakan acak"` bila `p_holm >= 0.05`, selain itu `"Signifikan setelah koreksi Holm (m=8)"`.

- [ ] **Step 1: Tulis tes (gagal dulu)**

`webapp/tests/test_export_research.py`:
```python
from scripts.export_research import build_evidence, find_tables, parse_html_table

HTML = """<table border="1"><thead><tr style="text-align: right;"><th></th><th>H</th><th>AUC_F</th>
<th>p_Holm_m8</th><th>signifikan_Holm_m8</th></tr></thead><tbody>
<tr><th>0</th><td>3</td><td>0.500</td><td>1.0</td><td>False</td></tr>
<tr><th>1</th><td>30</td><td>0.622</td><td>NaN</td><td>True</td></tr></tbody></table>"""


def test_parse_html_table_types():
    rows = parse_html_table(HTML)
    assert rows == [
        {"H": 3, "AUC_F": 0.5, "p_Holm_m8": 1.0, "signifikan_Holm_m8": False},
        {"H": 30, "AUC_F": 0.622, "p_Holm_m8": None, "signifikan_Holm_m8": True}]


def test_find_tables_by_marker():
    nb = {"cells": [
        {"cell_type": "code", "source": ["x = 1"], "outputs": []},
        {"cell_type": "code", "source": ["# M4-2. Evaluasi kepekaan horizon\n", "y = 2"],
         "outputs": [{"output_type": "display_data", "data": {"text/html": [HTML]}}]}]}
    tables = find_tables(nb, "M4-2. Evaluasi kepekaan horizon")
    assert len(tables) == 1 and tables[0][0]["H"] == 3


def test_build_evidence_labels():
    rows = [{"H": 3, "AUC_F": 0.5, "CI_lo": 0.43, "CI_hi": 0.57, "p_Holm_m8": 1.0, "signifikan_Holm_m8": False},
            {"H": 30, "AUC_F": 0.9, "CI_lo": 0.8, "CI_hi": 0.95, "p_Holm_m8": 0.01, "signifikan_Holm_m8": True}]
    ev = build_evidence(rows)
    assert ev["3"]["label"] == "Belum terbukti lebih baik dari tebakan acak" and ev["3"]["significant"] is False
    assert ev["30"]["label"].startswith("Signifikan") and ev["30"]["significant"] is True
```
Run: `pytest tests/test_export_research.py -v` → Expected: FAIL.

- [ ] **Step 2: Implementasi**

`webapp/scripts/export_research.py`:
```python
"""Ekspor hasil riset dari output notebook (10) dan artefak ke content/*.json dan static/research/*.png.

Pemakaian: python -m scripts.export_research "<notebook .ipynb>"
Notebook tidak diubah. Tabel yang tidak ditemukan dilaporkan, bukan diisi tebakan.
"""
import csv
import json
import shutil
import sys
from html.parser import HTMLParser
from pathlib import Path

from app import config

LABEL_NOT_PROVEN = "Belum terbukti lebih baik dari tebakan acak"
LABEL_SIGNIFICANT = "Signifikan setelah koreksi Holm (m=8)"

TABLES = {   # nama berkas: (penanda di kode sel, indeks tabel dalam sel)
    "ablation": ("ablation_rows = []", 0),
    "multiseed": ("# ===== 9b. Multi-seed", 0),
    "multihorizon": ("M4-2. Evaluasi kepekaan horizon", 0),
    "holding_period": ("M4-3. Pembanding keuangan", 0),
}


class _TableParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows, self._row, self._cell, self._in_head = [], None, None, False

    def handle_starttag(self, tag, attrs):
        if tag == "thead":
            self._in_head = True
        elif tag == "tr":
            self._row = []
        elif tag in ("td", "th"):
            self._cell = []

    def handle_endtag(self, tag):
        if tag == "thead":
            self._in_head = False
        elif tag in ("td", "th") and self._cell is not None:
            self._row.append("".join(self._cell).strip())
            self._cell = None
        elif tag == "tr" and self._row is not None:
            self.rows.append((self._in_head, self._row))
            self._row = None

    def handle_data(self, data):
        if self._cell is not None:
            self._cell.append(data)


def _coerce(v: str):
    if v in ("NaN", "nan", "None", ""):
        return None
    if v in ("True", "False"):
        return v == "True"
    try:
        f = float(v)
        return int(f) if f.is_integer() and "." not in v and "e" not in v.lower() else f
    except ValueError:
        return v


def parse_html_table(html: str) -> list:
    p = _TableParser()
    p.feed(html)
    header = next(r for is_head, r in p.rows if is_head and any(c for c in r))
    cols = header[1:] if header[0] == "" else header
    skip_index = header[0] == ""
    body = [r for is_head, r in p.rows if not is_head]
    return [{c: _coerce(v) for c, v in zip(cols, r[1:] if skip_index else r)} for r in body]


def find_tables(nb: dict, marker: str) -> list:
    for cell in nb["cells"]:
        if cell["cell_type"] != "code" or marker not in "".join(cell["source"]):
            continue
        out = []
        for o in cell.get("outputs", []):
            html = "".join(o.get("data", {}).get("text/html", []))
            if "<table" in html:
                out.append(parse_html_table(html))
        return out
    return []


def build_evidence(rows: list) -> dict:
    ev = {}
    for r in rows:
        sig = bool(r.get("signifikan_Holm_m8"))
        ev[str(int(r["H"]))] = {
            "auc": r["AUC_F"], "ci_lo": r["CI_lo"], "ci_hi": r["CI_hi"],
            "p_holm": r["p_Holm_m8"], "significant": sig,
            "label": LABEL_SIGNIFICANT if sig else LABEL_NOT_PROVEN}
    return ev


def main(nb_path: str):
    nb = json.loads(Path(nb_path).read_text(encoding="utf-8"))
    config.CONTENT_DIR.mkdir(parents=True, exist_ok=True)
    report = []
    for name, (marker, idx) in TABLES.items():
        tables = find_tables(nb, marker)
        if len(tables) <= idx:
            report.append(f"TIDAK DITEMUKAN: {name} (penanda: {marker!r})")
            continue
        (config.CONTENT_DIR / f"{name}.json").write_text(
            json.dumps(tables[idx], ensure_ascii=False, indent=1), encoding="utf-8")
        report.append(f"ok: {name} ({len(tables[idx])} baris)")
        if name == "multihorizon":
            (config.CONTENT_DIR / "multihorizon_evidence.json").write_text(
                json.dumps(build_evidence(tables[idx]), ensure_ascii=False, indent=1), encoding="utf-8")
            report.append("ok: multihorizon_evidence")

    perm = config.ARTIFACTS / "permutation_importance.csv"
    if perm.exists():
        rows = [{k: (float(v) if k != "Fitur" else v) for k, v in r.items()}
                for r in csv.DictReader(open(perm, encoding="utf-8"))]
        (config.CONTENT_DIR / "permutation_importance.json").write_text(
            json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
        report.append(f"ok: permutation_importance ({len(rows)} baris)")
    else:
        report.append("TIDAK DITEMUKAN: permutation_importance.csv")

    figs = config.ARTIFACTS / "figures"
    dest = config.STATIC_DIR / "research"
    dest.mkdir(parents=True, exist_ok=True)
    for png in sorted(figs.glob("*.png")) if figs.exists() else []:
        shutil.copy2(png, dest / png.name)
        report.append(f"ok: gambar {png.name}")
    report.append("CATATAN: output backtest di notebook (10) kosong; content/backtest.json tidak dibuat.")
    print("\n".join(report))


if __name__ == "__main__":
    main(sys.argv[1])
```

- [ ] **Step 3: Jalankan tes, lalu ekspor sungguhan**

Run: `pytest tests/test_export_research.py -v` → Expected: PASS.

```bash
python -m scripts.export_research "../[NEW_DATA]_TA_Bitcoin_FINAL_Documented_(Heading_vs_Content) (10).ipynb"
```
Expected: baris `ok:` untuk ablation, multiseed, multihorizon, multihorizon_evidence, holding_period, permutation_importance, dan gambar. Verifikasi isi: `python -c "import json;d=json.load(open('content/multihorizon_evidence.json'));print({k:(v['auc'],v['label']) for k,v in d.items()})"` → Expected: 8 horizon (3,5,7,15,20,25,30,35), `AUC` 3→0.5, 30→0.622, semua label "Belum terbukti lebih baik dari tebakan acak". Bila ada penanda tidak ditemukan, laporkan ke pengguna (jangan mengarang data).

- [ ] **Step 4: Commit**

```bash
git add -A && git commit -m "feat: ekspor hasil riset dari output notebook"
```

---

### Task 10: Fondasi frontend — aset vendor, font Geist, token tema, halaman Prediksi (kerangka), infrastruktur e2e

**Files:**
- Create: `webapp/scripts/fetch_vendor.sh`, `webapp/static/css/tokens.css`, `webapp/static/css/app.css`, `webapp/static/js/common.js`, `webapp/static/index.html`, `webapp/tests/test_static_assets.py`, `webapp/tests/e2e/__init__.py`, `webapp/tests/e2e/conftest.py`, `webapp/tests/e2e/test_foundation.py`
- Output: `webapp/static/vendor/three.module.min.js`, `webapp/static/vendor/lightweight-charts.standalone.production.js`, `webapp/static/fonts/Geist-Variable.woff2`, `webapp/static/fonts/GeistMono-Variable.woff2`

**Interfaces:**
- Produces (JS, ES module `static/js/common.js`): `$(sel, root?)`, `fmtUSD(n)`, `fmtNum(n, d=2)`, `fmtPct(n, d=2)`, `fmtDate(iso)`, `getJSON(url)` (melempar `Error` dengan `.status`), `cssVar(name)`, `hasWebGL()`, `reducedMotion` (boolean), `initTheme()` (menerapkan `data-theme` dari localStorage, memasang tombol `#theme-toggle`, mengirim event `themechange` di `document`), `markCapabilities()` (memasang `body.no-webgl` bila tanpa WebGL dan `body.dataset.motion = "reduced" | "full"`).
- Kontrak DOM halaman Prediksi (dipakai Task 11): `#hero-canvas`, `#price`, `#change`, `#asof`, `#stat-sent`, `#stat-fg`, `#stat-news`, `#stat-gen`, `#banner`, `#horizon-tabs`, `#horizon-canvas`, `#prediction-arrow`, `#prediction-direction`, `#prediction-prob`, `#prediction-meta`, `#evidence-badge`, `#ranges`, `#chart-price`, `#chart-rsi`, `#chart-macd`, `#hist-h`, `#history-body`.
- Fixture e2e: `server` (URL dasar; data sintetis dari `tests/factories.seed_live_dir`, waktu tetap 2026-10-15 03:00 UTC), `make_server(now)` (untuk skenario data basi).

- [ ] **Step 1: Unduh aset vendor dan font (sekali, saat build; bukan CDN saat runtime)**

`webapp/scripts/fetch_vendor.sh`:
```bash
#!/usr/bin/env bash
# Unduh three.js, lightweight-charts, dan font Geist ke static/. Jalankan sekali; hasilnya di-commit.
set -euo pipefail
cd "$(dirname "$0")/../static"
mkdir -p vendor fonts
J="https://cdn.jsdelivr.net/npm"
curl -fsSL "$J/three@0.170.0/build/three.module.min.js" -o vendor/three.module.min.js
curl -fsSL "$J/lightweight-charts@4.2.0/dist/lightweight-charts.standalone.production.js" -o vendor/lightweight-charts.standalone.production.js
curl -fsSL "$J/geist@1.3.1/dist/fonts/geist-sans/Geist-Variable.woff2" -o fonts/Geist-Variable.woff2
curl -fsSL "$J/geist@1.3.1/dist/fonts/geist-mono/GeistMono-Variable.woff2" -o fonts/GeistMono-Variable.woff2
ls -l vendor fonts
```
```bash
bash scripts/fetch_vendor.sh
```
Expected: empat berkas terunduh. Jika font 404, jalankan `npm pack geist@1.3.1 && tar -xzf geist-1.3.1.tgz && find package -name '*Variable.woff2'` lalu salin dua berkas itu ke `static/fonts/` dengan nama di atas.

- [ ] **Step 2: Tulis tes aset (gagal dulu bila berkas hilang)**

`webapp/tests/test_static_assets.py`:
```python
from app import config

S = config.STATIC_DIR


def test_fonts_are_woff2():
    for name in ("Geist-Variable.woff2", "GeistMono-Variable.woff2"):
        data = (S / "fonts" / name).read_bytes()
        assert data[:4] == b"wOF2" and len(data) > 20_000, name


def test_vendor_files_present():
    assert (S / "vendor" / "three.module.min.js").stat().st_size > 100_000
    assert (S / "vendor" / "lightweight-charts.standalone.production.js").stat().st_size > 50_000


def test_tokens_declare_geist_and_palette():
    css = (S / "css" / "tokens.css").read_text()
    assert '"Geist"' in css and '"Geist Mono"' in css
    for token in ("--bg:#0d0c0a", "--gold:#e6c068", "--up:#35c08a", "--down:#ef6a5e"):
        assert token in css.replace(" ", ""), token
```
Run: `pytest tests/test_static_assets.py -v` → Expected: `test_tokens_...` FAIL (tokens.css belum ada); dua lainnya PASS.

- [ ] **Step 3: Token tema dan gaya**

`webapp/static/css/tokens.css`:
```css
@font-face {
  font-family: "Geist";
  src: url("/static/fonts/Geist-Variable.woff2") format("woff2");
  font-weight: 100 900; font-style: normal; font-display: swap;
}
@font-face {
  font-family: "Geist Mono";
  src: url("/static/fonts/GeistMono-Variable.woff2") format("woff2");
  font-weight: 100 900; font-style: normal; font-display: swap;
}
:root {
  --bg:#0d0c0a; --surface:#161410; --surface-2:#1e1b15; --line:#2b2720;
  --text:#f4efe4; --text-2:#a39a88;
  --gold:#e6c068; --gold-dim:#b8943f; --on-gold:#17130a;
  --up:#35c08a; --down:#ef6a5e;
  --font:"Geist", system-ui, -apple-system, "Segoe UI", sans-serif;
  --mono:"Geist Mono", ui-monospace, "SFMono-Regular", Menlo, monospace;
  --radius:18px;
  color-scheme: dark;
}
:root[data-theme="light"] {
  --bg:#faf7f0; --surface:#ffffff; --surface-2:#f2ede1; --line:#e3dccb;
  --text:#1b1812; --text-2:#6b6354;
  --gold:#a8791a; --gold-dim:#8a6213; --on-gold:#ffffff;
  --up:#12805a; --down:#c2382d;
  color-scheme: light;
}
```

`webapp/static/css/app.css`:
```css
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%}
body{margin:0;background:var(--bg);color:var(--text);font-family:var(--font);font-size:16px;line-height:1.55}
.mono{font-family:var(--mono);font-variant-numeric:tabular-nums}
.muted{color:var(--text-2);font-weight:400}
a{color:var(--gold)}
:focus-visible{outline:2px solid var(--gold);outline-offset:2px;border-radius:6px}

#hero-canvas{position:fixed;inset:0;width:100%;height:100%;z-index:0;pointer-events:none}
.topbar,main,.footer{position:relative;z-index:1}
.topbar{display:flex;align-items:center;gap:16px;padding:14px 16px;max-width:1100px;margin:0 auto}
.brand{font-weight:700;color:var(--gold);text-decoration:none;font-size:1.1rem;letter-spacing:-.01em}
.topbar nav{display:flex;gap:4px;margin-left:auto}
.topbar nav a{color:var(--text-2);text-decoration:none;padding:8px 12px;border-radius:10px}
.topbar nav a:hover,.topbar nav a[aria-current]{color:var(--text);background:var(--surface)}
.icon-btn{background:var(--surface);color:var(--text);border:1px solid var(--line);border-radius:12px;width:40px;height:40px;cursor:pointer;font-size:1.1rem}

main{max-width:1100px;margin:0 auto;padding:8px 16px 48px}
.hero{padding:24px 0 8px}
.pair{margin:0;color:var(--text-2)}
.sym{color:var(--gold);font-weight:700;margin-right:6px}
.price-row{display:flex;align-items:baseline;gap:14px;flex-wrap:wrap}
.price{font-size:clamp(2.6rem,10vw,4.8rem);line-height:1.05;margin:6px 0;font-weight:600;letter-spacing:-.02em}
.chg{font-size:1.1rem}
.chg.up,.dir.up,.arrow.up{color:var(--up)}
.chg.down,.dir.down,.arrow.down{color:var(--down)}
.asof{margin:0;color:var(--text-2)}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px 20px;margin:20px 0 0}
.stats dt{color:var(--text-2);font-size:.8rem}
.stats dd{margin:2px 0 0;font-size:1.05rem}

.banner{margin:14px 0;padding:12px 14px;border-radius:12px;border:1px solid var(--down);color:var(--text);background:color-mix(in srgb,var(--down) 12%,transparent)}
.card{background:color-mix(in srgb,var(--surface) 90%,transparent);backdrop-filter:blur(8px);border:1px solid var(--line);border-radius:var(--radius);padding:18px;margin:18px 0}
.card h2{margin:0 0 12px;font-size:1.15rem;font-weight:600}
.card-head{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap}

.tabs,.ranges{display:flex;gap:6px;flex-wrap:wrap}
.tab,.range{font:inherit;font-family:var(--mono);background:transparent;color:var(--text-2);border:1px solid var(--line);border-radius:10px;padding:6px 12px;cursor:pointer}
.tab:hover,.range:hover{color:var(--text)}
.tab[aria-selected="true"],.range[aria-pressed="true"]{background:var(--gold);color:var(--on-gold);border-color:var(--gold);font-weight:600}
#horizon-canvas{display:block;width:100%;height:180px;margin:6px 0}
.panel{padding-top:4px}
.dir-row{display:flex;align-items:baseline;gap:12px;flex-wrap:wrap}
.arrow{font-size:1.8rem}
.dir{font-size:clamp(2rem,8vw,3.2rem);font-weight:700;line-height:1}
.prob{font-size:1.1rem;color:var(--text-2)}
.meta{color:var(--text-2);margin:8px 0}
.badge{display:inline-block;margin:6px 0 0;padding:6px 10px;border-radius:10px;font-size:.88rem;border:1px solid var(--line);color:var(--text-2)}
.badge.warn{border-color:color-mix(in srgb,var(--gold) 55%,transparent);color:var(--gold);background:color-mix(in srgb,var(--gold) 10%,transparent)}

.chart{width:100%;height:340px}
.chart.small{height:120px}
.chart-label{color:var(--text-2);font-size:.78rem;margin:8px 0 2px}
.legend{display:flex;gap:14px;flex-wrap:wrap;color:var(--text-2);font-size:.78rem;margin-bottom:6px}
.legend i{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:5px}

.table-wrap{overflow-x:auto}
table{width:100%;border-collapse:collapse;font-size:.92rem}
th,td{text-align:left;padding:8px 10px;border-bottom:1px solid var(--line);white-space:nowrap}
th{color:var(--text-2);font-weight:500;font-size:.8rem}
td.num,th.num{text-align:right}
tr.hl td{background:color-mix(in srgb,var(--gold) 8%,transparent)}

.bars{display:grid;gap:8px}
.bar-row{display:grid;grid-template-columns:150px 1fr 70px;align-items:center;gap:10px;font-size:.9rem}
.bar{height:10px;border-radius:6px;background:var(--surface-2);overflow:hidden}
.bar>span{display:block;height:100%;background:var(--gold)}
#bars3d-canvas{display:block;width:100%;height:240px}
.figs{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:14px}
.figs img{width:100%;border-radius:12px;border:1px solid var(--line);background:#fff}
.prose{max-width:760px}
.prose h2{margin-top:28px}
.footer{max-width:1100px;margin:0 auto;padding:0 16px 40px;color:var(--text-2);font-size:.85rem}

body.no-webgl{background:radial-gradient(1100px 520px at 75% -10%,color-mix(in srgb,var(--gold) 16%,transparent),transparent),var(--bg)}
body.no-webgl #hero-canvas,body.no-webgl #horizon-canvas,body.no-webgl #bars3d-canvas{display:none}
@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important;scroll-behavior:auto!important}}
@media (max-width:560px){
  .bar-row{grid-template-columns:100px 1fr 56px}
  .chart{height:260px}
  .topbar nav a{padding:8px 8px}
}
```

- [ ] **Step 4: `common.js`**

`webapp/static/js/common.js`:
```js
export const $ = (sel, root = document) => root.querySelector(sel);

const idNum = (d) => new Intl.NumberFormat("id-ID", { minimumFractionDigits: d, maximumFractionDigits: d });
export const fmtNum = (n, d = 2) => idNum(d).format(n);
export const fmtUSD = (n) => "$" + idNum(2).format(n);
export const fmtPct = (n, d = 2) => (n > 0 ? "+" : "") + idNum(d).format(n) + "%";
export const fmtDate = (iso) =>
  new Date(iso + "T00:00:00Z").toLocaleDateString("id-ID", { day: "numeric", month: "long", year: "numeric", timeZone: "UTC" });

export async function getJSON(url) {
  const r = await fetch(url);
  if (!r.ok) { const e = new Error(`HTTP ${r.status}`); e.status = r.status; throw e; }
  return r.json();
}

export const cssVar = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

export const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;

export function hasWebGL() {
  try {
    const c = document.createElement("canvas");
    return !!(c.getContext("webgl2") || c.getContext("webgl"));
  } catch { return false; }
}

export function markCapabilities() {
  document.body.classList.toggle("no-webgl", !hasWebGL());
  document.body.dataset.motion = reducedMotion ? "reduced" : "full";
}

export function initTheme() {
  let t = "dark";
  try { t = localStorage.getItem("theme") || "dark"; } catch { /* penyimpanan diblokir: abaikan */ }
  document.documentElement.dataset.theme = t;
  const btn = $("#theme-toggle");
  if (!btn) return;
  btn.addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem("theme", next); } catch { /* abaikan */ }
    document.dispatchEvent(new CustomEvent("themechange"));
  });
}
```

- [ ] **Step 5: Kerangka `index.html`**

`webapp/static/index.html`:
```html
<!doctype html>
<html lang="id" data-theme="dark">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Bitcoin Trend — Prediksi Arah Harga</title>
  <meta name="description" content="Prediksi arah harga Bitcoin berbasis LSTM, sentimen berita LLM, dan Fear & Greed Index, lengkap dengan hasil uji statistiknya.">
  <link rel="preload" href="/static/fonts/Geist-Variable.woff2" as="font" type="font/woff2" crossorigin>
  <link rel="preload" href="/static/fonts/GeistMono-Variable.woff2" as="font" type="font/woff2" crossorigin>
  <link rel="stylesheet" href="/static/css/tokens.css">
  <link rel="stylesheet" href="/static/css/app.css">
  <script type="importmap">{"imports":{"three":"/static/vendor/three.module.min.js"}}</script>
  <script src="/static/vendor/lightweight-charts.standalone.production.js"></script>
</head>
<body class="page-predict">
  <canvas id="hero-canvas" aria-hidden="true"></canvas>
  <header class="topbar">
    <a class="brand" href="/">Bitcoin&nbsp;Trend</a>
    <nav aria-label="Utama">
      <a href="/" aria-current="page">Prediksi</a><a href="/riset">Riset</a><a href="/metodologi">Metodologi</a>
    </nav>
    <button id="theme-toggle" class="icon-btn" type="button" aria-label="Ganti tema terang/gelap">◐</button>
  </header>

  <main>
    <section class="hero" aria-labelledby="pair">
      <p class="pair" id="pair"><span class="sym">BTC</span>Bitcoin / USD</p>
      <div class="price-row">
        <h1 class="price mono" id="price">—</h1>
        <span class="chg mono" id="change"></span>
      </div>
      <p class="asof" id="asof">Memuat data…</p>
      <dl class="stats">
        <div><dt>Sentimen berita (−10…+10)</dt><dd class="mono" id="stat-sent">—</dd></div>
        <div><dt>Fear &amp; Greed</dt><dd class="mono" id="stat-fg">—</dd></div>
        <div><dt>Judul berita dinilai</dt><dd class="mono" id="stat-news">—</dd></div>
        <div><dt>Diperbarui (UTC)</dt><dd class="mono" id="stat-gen">—</dd></div>
      </dl>
    </section>

    <div id="banner" class="banner" role="status" hidden></div>

    <section class="card" aria-labelledby="h-pred">
      <h2 id="h-pred">Prediksi arah harga</h2>
      <div class="tabs" id="horizon-tabs" role="tablist" aria-label="Horizon prediksi"></div>
      <canvas id="horizon-canvas" aria-hidden="true"></canvas>
      <div class="panel" id="prediction-panel" aria-live="polite">
        <div class="dir-row">
          <span id="prediction-arrow" class="arrow" aria-hidden="true"></span>
          <span id="prediction-direction" class="dir mono">—</span>
          <span id="prediction-prob" class="prob mono"></span>
        </div>
        <p class="meta mono" id="prediction-meta"></p>
        <p id="evidence-badge" class="badge" hidden></p>
      </div>
    </section>

    <section class="card" aria-labelledby="h-chart">
      <div class="card-head">
        <h2 id="h-chart">Grafik harga</h2>
        <div class="ranges" id="ranges" role="group" aria-label="Rentang waktu"></div>
      </div>
      <div class="legend mono" aria-hidden="true">
        <span><i style="background:#e6c068"></i>Harga</span><span><i style="background:#f3d98b"></i>MA7</span>
        <span><i style="background:#7aa7ff"></i>MA30</span><span><i style="background:#b58cff"></i>MA90</span>
        <span><i style="background:#a39a88"></i>Bollinger(20,2)</span>
      </div>
      <div id="chart-price" class="chart"></div>
      <div class="chart-label mono">RSI(14)</div>
      <div id="chart-rsi" class="chart small"></div>
      <div class="chart-label mono">MACD(12,26,9)</div>
      <div id="chart-macd" class="chart small"></div>
    </section>

    <section class="card" aria-labelledby="h-hist">
      <h2 id="h-hist">Riwayat prediksi vs kenyataan <span class="muted mono" id="hist-h"></span></h2>
      <div class="table-wrap">
        <table>
          <thead><tr><th>Tanggal prediksi</th><th>Prediksi</th><th class="num">Probabilitas</th><th>Kenyataan</th></tr></thead>
          <tbody id="history-body"></tbody>
        </table>
      </div>
    </section>
  </main>

  <footer class="footer">
    <p><strong>Bukan saran investasi.</strong> Hasil ini berasal dari penelitian tugas akhir; pada sebagian besar horizon model belum terbukti lebih baik dari tebakan acak (lihat halaman Riset).</p>
    <p>Grafik oleh <a href="https://www.tradingview.com/" rel="noopener">TradingView Lightweight Charts™</a>.</p>
  </footer>
  <script type="module" src="/static/js/predict.js"></script>
</body>
</html>
```

- [ ] **Step 6: Infrastruktur e2e dan tes fondasi**

`webapp/tests/e2e/__init__.py`: kosong.

`webapp/tests/e2e/conftest.py`:
```python
import socket
import threading
import time
from datetime import datetime, timedelta, timezone

import pytest
import uvicorn

from app import config
from app.main import create_app
from tests.factories import seed_live_dir

BASE_NOW = datetime(2026, 10, 15, 3, 0, tzinfo=timezone.utc)


def _serve(app):
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    t = threading.Thread(target=srv.run, daemon=True)
    t.start()
    for _ in range(100):
        if srv.started:
            break
        time.sleep(0.1)
    return srv, t, f"http://127.0.0.1:{port}"


@pytest.fixture(scope="session")
def make_server(tmp_path_factory):
    started = []

    def _make(now, seed=True):
        base = tmp_path_factory.mktemp("e2e")
        live, content = base / "live", base / "content"
        live.mkdir()
        content.mkdir()
        if seed:
            seed_live_dir(live, content)
        srv, t, url = _serve(create_app(live, content, config.STATIC_DIR, now=lambda: now))
        started.append((srv, t))
        return url

    yield _make
    for srv, t in started:
        srv.should_exit = True
        t.join(timeout=5)


@pytest.fixture(scope="session")
def server(make_server):
    return make_server(BASE_NOW)


@pytest.fixture(scope="session")
def browser_type_launch_args(browser_type_launch_args):
    return {**browser_type_launch_args, "args": ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"]}


def collect_errors(page):
    errs = []
    page.on("console", lambda m: errs.append(m.text) if m.type == "error" else None)
    page.on("pageerror", lambda e: errs.append(str(e)))
    return errs
```

`webapp/tests/e2e/test_foundation.py`:
```python
import pytest

from tests.e2e.conftest import collect_errors

pytestmark = pytest.mark.e2e


def test_fonts_loaded_and_theme_toggle(page, server):
    errs = collect_errors(page)
    page.goto(server + "/")
    page.wait_for_load_state("networkidle")
    assert page.evaluate("document.fonts.load('1em Geist').then(f => f.length > 0)")
    assert page.evaluate("document.fonts.load('1em \"Geist Mono\"').then(f => f.length > 0)")
    assert page.evaluate("getComputedStyle(document.body).fontFamily").startswith("Geist")
    assert page.evaluate("getComputedStyle(document.documentElement).getPropertyValue('--gold').trim()") == "#e6c068"
    page.click("#theme-toggle")
    assert page.evaluate("document.documentElement.dataset.theme") == "light"
    assert errs == []
```
Run: `pytest tests/test_static_assets.py tests/e2e/test_foundation.py -v`
Expected: `test_fonts_loaded...` mungkin gagal karena `predict.js` belum ada (404 modul → error konsol). Itu dikerjakan di Task 11; jalankan ulang setelah Task 11. `test_static_assets.py` Expected: PASS semua.

- [ ] **Step 7: Commit**

```bash
git add -A && git commit -m "feat: fondasi frontend (Geist, tema emas, vendor, e2e)"
```

---

### Task 11: Halaman Prediksi — hero three.js, pemilih horizon 3D, grafik harga, riwayat

**Files:**
- Create: `webapp/static/js/scene.js`, `webapp/static/js/horizon3d.js`, `webapp/static/js/chart.js`, `webapp/static/js/predict.js`, `webapp/tests/e2e/test_predict_page.py`

**Interfaces:**
- Consumes: `common.js` (Task 10), API `/api/prediction/latest|history`, `/api/prices` (Task 8), kontrak DOM Task 10.
- Produces: `createHero(canvas, {reduced, mobile, onSlow}) -> {setState({prob, threshold, direction, sentiment}), dispose()}`; `createHorizonScene(canvas, {onSelect(h), reduced}) -> {setHorizons([{h, direction}]), select(h), dispose()}`; `createCharts({priceEl, rsiEl, macdEl}) -> {setData(cols), setRange(key), setMarkers(history), restyle(), dispose()}`.
- Visual memetakan data: kekuatan visual = `min(1, |prob − threshold| × 4)`; dekat ambang → adegan tenang dan netral (amplitudo kecil, tanpa kemiringan).

- [ ] **Step 1: Tulis tes e2e halaman Prediksi (gagal dulu)**

`webapp/tests/e2e/test_predict_page.py`:
```python
from datetime import timedelta

import pytest

from tests.e2e.conftest import BASE_NOW, collect_errors

pytestmark = pytest.mark.e2e


def test_prediction_page_renders_data(page, server):
    errs = collect_errors(page)
    page.goto(server + "/")
    page.wait_for_selector("#prediction-direction:not(:text('—'))")
    assert page.inner_text("#price").startswith("$")
    assert page.locator("#horizon-tabs [role=tab]").count() == 2          # horizon 1 dan 7 pada data uji
    assert page.inner_text("#prediction-direction") == "NAIK"
    assert page.locator("#evidence-badge").is_visible()                   # H=1: tautan ke Riset
    page.click("#horizon-tabs [role=tab]:has-text('7 hari')")
    assert page.inner_text("#prediction-direction") == "TURUN"
    assert "Belum terbukti lebih baik dari tebakan acak" in page.inner_text("#evidence-badge")
    assert page.locator("#chart-price canvas").count() >= 1
    assert page.locator("#chart-rsi canvas").count() >= 1
    assert page.locator("#history-body tr").count() >= 1
    assert page.locator("#hero-canvas").count() == 1
    assert page.is_hidden("#banner")
    assert errs == []


def test_range_buttons_exist_and_toggle(page, server):
    page.goto(server + "/")
    page.wait_for_selector("#ranges button")
    labels = page.locator("#ranges button").all_inner_texts()
    assert labels == ["1M", "3M", "6M", "YTD", "1Y", "5Y", "MAX"]
    page.click("#ranges button:has-text('3M')")
    assert page.get_attribute("#ranges button:has-text('3M')", "aria-pressed") == "true"


def test_stale_data_shows_banner(page, make_server):
    url = make_server(BASE_NOW + timedelta(days=10))
    page.goto(url + "/")
    page.wait_for_selector("#banner:not([hidden])")
    assert "lebih dari 2 hari" in page.inner_text("#banner")


def test_missing_data_shows_banner_not_blank_page(page, make_server):
    url = make_server(BASE_NOW, seed=False)
    page.goto(url + "/")
    page.wait_for_selector("#banner:not([hidden])")
    assert "belum tersedia" in page.inner_text("#banner").lower()
```
Run: `pytest tests/e2e/test_predict_page.py -v` → Expected: FAIL (`predict.js` belum ada).

- [ ] **Step 2: `scene.js` — hero partikel**

`webapp/static/js/scene.js`:
```js
import * as THREE from "three";
import { cssVar } from "./common.js";

const VERT = `
uniform float uTime, uAmp, uDir, uSpeed, uPx;
attribute float aSeed;
varying float vH;
void main() {
  vec3 p = position;
  float flow = uTime * uSpeed;
  float w = sin(p.x * 0.35 + flow + p.z * 0.2) * 0.6 + sin(p.z * 0.5 - flow * 0.7) * 0.4;
  p.y += w * uAmp + uDir * p.x * 0.12;
  vH = w;
  vec4 mv = modelViewMatrix * vec4(p, 1.0);
  gl_PointSize = (1.6 + aSeed * 1.6) * (38.0 / -mv.z) * uPx;
  gl_Position = projectionMatrix * mv;
}`;

const FRAG = `
uniform vec3 uBase, uTint;
uniform float uTintAmt, uGlow;
varying float vH;
void main() {
  vec2 c = gl_PointCoord - 0.5;
  float d = length(c);
  if (d > 0.5) discard;
  float a = smoothstep(0.5, 0.0, d) * (0.3 + 0.7 * uGlow);
  vec3 col = mix(uBase, uTint, uTintAmt) * (0.65 + 0.7 * (vH * 0.5 + 0.5));
  gl_FragColor = vec4(col, a);
}`;

export function createHero(canvas, { reduced = false, mobile = false, onSlow = () => {} } = {}) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: false, alpha: true, powerPreference: "low-power" });
  const dpr = Math.min(window.devicePixelRatio || 1, mobile ? 1.5 : 2);
  renderer.setPixelRatio(dpr);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(50, 1, 0.1, 100);
  camera.position.set(0, 5, 14);
  camera.lookAt(0, 0, 0);

  const N = mobile ? 64 : 128;
  const pos = new Float32Array(N * N * 3), seed = new Float32Array(N * N);
  for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
    const k = i * N + j;
    pos.set([(i / (N - 1) - 0.5) * 40, 0, (j / (N - 1) - 0.5) * 24], k * 3);
    seed[k] = Math.random();
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  geo.setAttribute("aSeed", new THREE.BufferAttribute(seed, 1));
  const mat = new THREE.ShaderMaterial({
    uniforms: {
      uTime: { value: 0 }, uAmp: { value: 0.25 }, uDir: { value: 0 }, uSpeed: { value: 0.5 }, uPx: { value: dpr },
      uBase: { value: new THREE.Color(cssVar("--gold")) }, uTint: { value: new THREE.Color(cssVar("--gold")) },
      uTintAmt: { value: 0 }, uGlow: { value: 0.35 },
    },
    vertexShader: VERT, fragmentShader: FRAG, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
  });
  scene.add(new THREE.Points(geo, mat));

  const target = { amp: 0.25, dir: 0, glow: 0.35, tint: 0, tintColor: new THREE.Color(cssVar("--gold")) };
  const u = mat.uniforms;
  const pointer = { x: 0 };

  function setState({ prob, threshold, direction, sentiment }) {
    const conf = Math.min(1, Math.abs(prob - threshold) * 4);   // 0 di ambang keputusan -> adegan tenang dan netral
    target.amp = 0.25 + 0.9 * conf;
    target.dir = (direction === "NAIK" ? 1 : -1) * conf * 0.5;
    target.glow = 0.35 + 0.65 * conf;
    const s = Math.max(-1, Math.min(1, (sentiment || 0) / 10));
    target.tint = Math.abs(s) * 0.6;
    target.tintColor.set(cssVar(s >= 0 ? "--up" : "--down"));
    u.uBase.value.set(cssVar("--gold"));
    if (reduced) renderOnce();
  }

  function resize() {
    const w = canvas.clientWidth || window.innerWidth, h = canvas.clientHeight || window.innerHeight;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    if (reduced) renderOnce();
  }
  const ro = new ResizeObserver(resize);
  ro.observe(canvas);
  resize();

  const lerp = (a, b, t) => a + (b - a) * t;
  function applyTargets(k) {
    u.uAmp.value = lerp(u.uAmp.value, target.amp, k);
    u.uDir.value = lerp(u.uDir.value, target.dir, k);
    u.uGlow.value = lerp(u.uGlow.value, target.glow, k);
    u.uTintAmt.value = lerp(u.uTintAmt.value, target.tint, k);
    u.uTint.value.lerp(target.tintColor, k);
  }

  function renderOnce() {
    applyTargets(1);
    renderer.render(scene, camera);
  }

  let raf = 0, last = performance.now(), visible = true, frames = 0, slow = 0, ema = 16, stage = 0;
  function loop(now) {
    raf = requestAnimationFrame(loop);
    if (document.hidden || !visible) { last = now; return; }
    const dt = now - last;
    last = now;
    ema = ema * 0.95 + dt * 0.05;
    u.uTime.value += dt / 1000;
    applyTargets(0.04);
    camera.position.x += (pointer.x * 1.5 - camera.position.x) * 0.03;
    camera.lookAt(0, 0, 0);
    renderer.render(scene, camera);
    if (++frames % 90 === 0 && ema > 45) {          // penjaga performa: turunkan jumlah partikel, lalu menyerah
      if (stage === 0) { geo.setDrawRange(0, (N * N) / 4); stage = 1; }
      else if (stage === 1) { cancelAnimationFrame(raf); onSlow(); }
    }
  }
  const io = new IntersectionObserver((e) => { visible = e[0].isIntersecting; });
  io.observe(canvas);
  const onMove = (e) => { pointer.x = (e.clientX / window.innerWidth - 0.5) * 2; };

  if (reduced) renderOnce();
  else { window.addEventListener("pointermove", onMove, { passive: true }); raf = requestAnimationFrame(loop); }

  return {
    setState,
    dispose() {
      cancelAnimationFrame(raf); ro.disconnect(); io.disconnect();
      window.removeEventListener("pointermove", onMove);
      geo.dispose(); mat.dispose(); renderer.dispose();
    },
  };
}
```

- [ ] **Step 3: `horizon3d.js` — sumbu waktu 3D**

`webapp/static/js/horizon3d.js`:
```js
import * as THREE from "three";
import { cssVar } from "./common.js";

function label(text, color) {
  const c = document.createElement("canvas");
  c.width = 128; c.height = 48;
  const g = c.getContext("2d");
  g.font = '600 26px "Geist Mono", monospace';
  g.fillStyle = color; g.textAlign = "center"; g.textBaseline = "middle";
  g.fillText(text, 64, 24);
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(c), transparent: true }));
  s.scale.set(1.6, 0.6, 1);
  return s;
}

export function createHorizonScene(canvas, { onSelect = () => {}, reduced = false } = {}) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(38, 1, 0.1, 100);
  camera.position.set(0, 1.4, 11);
  camera.lookAt(0, 0, 0);
  scene.add(new THREE.AmbientLight(0xffffff, 0.9));
  const key = new THREE.DirectionalLight(0xffffff, 1.5);
  key.position.set(3, 5, 6);
  scene.add(key);

  const group = new THREE.Group();
  scene.add(group);
  let nodes = [], selected = null, visible = true, raf = 0;

  function setHorizons(list) {
    group.clear();
    nodes = [];
    const n = list.length, span = 10;
    const pts = list.map((_, i) => new THREE.Vector3((i / Math.max(1, n - 1) - 0.5) * span, 0, 0));
    group.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts),
      new THREE.LineBasicMaterial({ color: new THREE.Color(cssVar("--text-2")) })));
    list.forEach((it, i) => {
      const col = new THREE.Color(cssVar(it.direction === "NAIK" ? "--up" : "--down"));
      const m = new THREE.Mesh(new THREE.SphereGeometry(0.3, 24, 24),
        new THREE.MeshStandardMaterial({ color: col, roughness: 0.35, metalness: 0.2 }));
      m.position.copy(pts[i]);
      m.userData.h = String(it.h);
      group.add(m);
      nodes.push(m);
      const l = label(`${it.h}h`, cssVar("--text"));
      l.position.set(pts[i].x, -0.85, 0);
      group.add(l);
    });
    paint();
  }

  function paint() {
    nodes.forEach((m) => {
      const on = m.userData.h === selected;
      m.scale.setScalar(on ? 1.8 : 1);
      m.material.emissive.set(on ? cssVar("--gold") : "#000000");
      m.material.emissiveIntensity = on ? 0.6 : 0;
    });
    renderOnce();
  }
  function select(h) { selected = String(h); paint(); }

  const ray = new THREE.Raycaster(), ptr = new THREE.Vector2();
  function pick(e) {
    const r = canvas.getBoundingClientRect();
    ptr.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
    ray.setFromCamera(ptr, camera);
    return ray.intersectObjects(nodes)[0]?.object ?? null;
  }
  const onDown = (e) => { const o = pick(e); if (o) onSelect(o.userData.h); };
  const onHover = (e) => { canvas.style.cursor = pick(e) ? "pointer" : "default"; };
  canvas.addEventListener("pointerdown", onDown);
  canvas.addEventListener("pointermove", onHover);

  function resize() {
    const w = canvas.clientWidth || 600, h = canvas.clientHeight || 180;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderOnce();
  }
  function renderOnce() { renderer.render(scene, camera); }
  const ro = new ResizeObserver(resize);
  ro.observe(canvas);
  const io = new IntersectionObserver((e) => { visible = e[0].isIntersecting; });
  io.observe(canvas);

  function loop(t) {
    raf = requestAnimationFrame(loop);
    if (document.hidden || !visible) return;
    group.rotation.y = Math.sin(t / 2400) * 0.12;
    renderOnce();
  }
  if (!reduced) raf = requestAnimationFrame(loop);
  resize();

  return {
    setHorizons, select,
    dispose() {
      cancelAnimationFrame(raf); ro.disconnect(); io.disconnect();
      canvas.removeEventListener("pointerdown", onDown); canvas.removeEventListener("pointermove", onHover);
      renderer.dispose();
    },
  };
}
```

- [ ] **Step 4: `chart.js` — grafik harga, RSI, MACD**

`webapp/static/js/chart.js`:
```js
import { cssVar } from "./common.js";

const LC = window.LightweightCharts;
const RANGE_DAYS = { "1M": 30, "3M": 90, "6M": 182, "1Y": 365, "5Y": 1826 };

function hexA(hex, a) {
  const h = hex.replace("#", "");
  const n = parseInt(h.length === 3 ? h.split("").map((c) => c + c).join("") : h, 16);
  return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`;
}

export function createCharts({ priceEl, rsiEl, macdEl }) {
  const base = () => ({
    autoSize: true,
    layout: { background: { type: "solid", color: "transparent" }, textColor: cssVar("--text-2"), fontFamily: cssVar("--mono"), fontSize: 11 },
    grid: { vertLines: { color: cssVar("--line") }, horzLines: { color: cssVar("--line") } },
    rightPriceScale: { borderColor: cssVar("--line") },
    timeScale: { borderColor: cssVar("--line"), rightOffset: 4 },
    crosshair: { mode: LC.CrosshairMode.Normal },
    handleScroll: { mouseWheel: false, pressedMouseMove: true, horzTouchDrag: true, vertTouchDrag: false },
    handleScale: { mouseWheel: false, pinch: true, axisPressedMouseMove: true },
  });
  const line = (chart, color, w = 1, extra = {}) =>
    chart.addLineSeries({ color, lineWidth: w, priceLineVisible: false, lastValueVisible: false, ...extra });

  const price = LC.createChart(priceEl, base());
  const gold = cssVar("--gold");
  const area = price.addAreaSeries({ lineColor: gold, topColor: hexA(gold, 0.28), bottomColor: hexA(gold, 0), lineWidth: 2, priceLineColor: gold });
  const ma = { MA7: line(price, "#f3d98b"), MA30: line(price, "#7aa7ff"), MA90: line(price, "#b58cff") };
  const dashed = { lineStyle: LC.LineStyle.Dashed };
  const bb = { BB_up: line(price, cssVar("--text-2"), 1, dashed), BB_mid: line(price, cssVar("--text-2"), 1, { lineStyle: LC.LineStyle.Dotted }), BB_dn: line(price, cssVar("--text-2"), 1, dashed) };

  const rsiChart = LC.createChart(rsiEl, base());
  const rsi = line(rsiChart, gold, 2);
  [70, 30].forEach((p) => rsi.createPriceLine({ price: p, color: cssVar("--line"), lineStyle: LC.LineStyle.Dashed, axisLabelVisible: true, title: "" }));

  const macdChart = LC.createChart(macdEl, base());
  const hist = macdChart.addHistogramSeries({ priceLineVisible: false, lastValueVisible: false });
  const macd = line(macdChart, "#7aa7ff", 2);
  const sig = line(macdChart, gold, 1);

  const charts = [price, rsiChart, macdChart];
  let syncing = false;
  charts.forEach((c) => c.timeScale().subscribeVisibleLogicalRangeChange((r) => {
    if (syncing || !r) return;
    syncing = true;
    charts.forEach((o) => { if (o !== c) o.timeScale().setVisibleLogicalRange(r); });
    syncing = false;
  }));

  let cols = null;
  // Titik tanpa nilai menjadi "whitespace" agar semua grafik punya indeks logis yang sejajar.
  const series = (key, map = (v) => ({ value: v })) =>
    cols.date.map((time, i) => (cols[key][i] == null ? { time } : { time, ...map(cols[key][i]) }));

  function setData(c) {
    cols = c;
    area.setData(series("close"));
    Object.entries(ma).forEach(([k, s]) => s.setData(series(k)));
    Object.entries(bb).forEach(([k, s]) => s.setData(series(k)));
    rsi.setData(series("RSI14"));
    macd.setData(series("MACD"));
    sig.setData(series("MACD_Signal"));
    hist.setData(series("MACD_Histogram", (v) => ({ value: v, color: v >= 0 ? hexA(cssVar("--up"), 0.7) : hexA(cssVar("--down"), 0.7) })));
  }

  function setRange(key) {
    if (!cols) return;
    const last = cols.date[cols.date.length - 1];
    if (key === "MAX") { price.timeScale().fitContent(); return; }
    let from;
    if (key === "YTD") from = last.slice(0, 4) + "-01-01";
    else {
      const d = new Date(last + "T00:00:00Z");
      d.setUTCDate(d.getUTCDate() - RANGE_DAYS[key]);
      from = d.toISOString().slice(0, 10);
    }
    price.timeScale().setVisibleRange({ from, to: last });
  }

  function setMarkers(history) {
    const have = new Set(cols?.date ?? []);
    const ms = history.filter((e) => e.horizons["1"] && have.has(e.date)).map((e) => {
      const up = e.horizons["1"].direction === "NAIK";
      return { time: e.date, position: up ? "belowBar" : "aboveBar", color: cssVar(up ? "--up" : "--down"), shape: up ? "arrowUp" : "arrowDown", text: "" };
    });
    area.setMarkers(ms);
  }

  function restyle() {
    charts.forEach((c) => c.applyOptions(base()));
    const g = cssVar("--gold");
    area.applyOptions({ lineColor: g, topColor: hexA(g, 0.28), bottomColor: hexA(g, 0), priceLineColor: g });
    rsi.applyOptions({ color: g });
    sig.applyOptions({ color: g });
    Object.values(bb).forEach((s) => s.applyOptions({ color: cssVar("--text-2") }));
  }

  return { setData, setRange, setMarkers, restyle, dispose: () => charts.forEach((c) => c.remove()) };
}
```

- [ ] **Step 5: `predict.js` — orkestrasi halaman**

`webapp/static/js/predict.js`:
```js
import { $, cssVar, fmtDate, fmtNum, fmtPct, fmtUSD, getJSON, hasWebGL, initTheme, markCapabilities, reducedMotion } from "./common.js";
import { createCharts } from "./chart.js";

initTheme();
markCapabilities();

const state = { latest: null, history: [], selected: "1", hero: null, horizon: null, charts: null };
const RANGES = ["1M", "3M", "6M", "YTD", "1Y", "5Y", "MAX"];
const arrow = (dir) => (dir === "NAIK" ? "▲" : "▼");
const cls = (dir) => (dir === "NAIK" ? "up" : "down");

function showBanner(text) {
  const b = $("#banner");
  b.textContent = text;
  b.hidden = false;
}

function renderHeader(d) {
  $("#price").textContent = fmtUSD(d.close);
  const ch = $("#change");
  ch.textContent = `${d.change_pct >= 0 ? "▲" : "▼"} ${fmtPct(d.change_pct)}`;
  ch.className = "chg mono " + (d.change_pct >= 0 ? "up" : "down");
  $("#asof").textContent = `Penutupan ${fmtDate(d.as_of)} (UTC)`;
  $("#stat-sent").textContent = fmtNum(d.inputs.news_sentiment, 2);
  $("#stat-fg").textContent = `${fmtNum(d.inputs.fear_greed_index, 0)}/100`;
  $("#stat-news").textContent = String(d.inputs.headline_count);
  $("#stat-gen").textContent = d.generated_at.replace("T", " ").replace(/\+00:00$/, "");
  if (d.age_days > 2) {
    showBanner(`Data terakhir per ${fmtDate(d.as_of)}, lebih dari 2 hari lalu: pembaruan harian mungkin tertunda.`);
  }
}

function renderPanel() {
  const v = state.latest.horizons[state.selected];
  const dirEl = $("#prediction-direction");
  dirEl.textContent = v.direction;
  dirEl.className = "dir mono " + cls(v.direction);
  const a = $("#prediction-arrow");
  a.textContent = arrow(v.direction);
  a.className = "arrow " + cls(v.direction);
  $("#prediction-prob").textContent = `probabilitas naik ${fmtNum(v.prob * 100, 1)}%`;
  $("#prediction-meta").textContent = `ambang keputusan ${fmtNum(v.threshold, 4)} · target ${fmtDate(v.target_date)}`;

  const badge = $("#evidence-badge");
  badge.hidden = false;
  badge.replaceChildren();
  if (v.evidence) {
    badge.className = "badge warn";
    const ci = `CI95 ${fmtNum(v.evidence.ci_lo, 2)}–${fmtNum(v.evidence.ci_hi, 2)}`;
    badge.textContent = `${v.evidence.label} · AUC ${fmtNum(v.evidence.auc, 3)} (${ci}) · p Holm ${fmtNum(v.evidence.p_holm, 2)}`;
  } else {
    badge.className = "badge";
    badge.append("Hasil uji statistik prediksi 1 hari: lihat ");
    const link = document.createElement("a");
    link.href = "/riset";
    link.textContent = "halaman Riset";
    badge.append(link, ".");
  }
  state.hero?.setState({ prob: v.prob, threshold: v.threshold, direction: v.direction, sentiment: state.latest.inputs.news_sentiment });
  renderHistory();
}

function renderHistory() {
  const rows = state.history.filter((e) => e.horizons[state.selected]).slice(-30).reverse();
  const body = $("#history-body");
  body.replaceChildren();
  let done = 0, ok = 0;
  for (const e of rows) {
    const h = e.horizons[state.selected];
    const tr = document.createElement("tr");
    const cells = [fmtDate(e.date), `${arrow(h.direction)} ${h.direction}`, `${fmtNum(h.prob * 100, 1)}%`,
      h.actual ? `${arrow(h.actual)} ${h.actual} ${h.correct ? "✓" : "✗"}` : "menunggu"];
    cells.forEach((t, i) => {
      const td = document.createElement("td");
      td.textContent = t;
      if (i === 2) td.className = "num mono";
      if (i === 1) td.className = cls(h.direction);
      if (i === 3 && h.actual) td.className = h.correct ? "up" : "down";
      tr.append(td);
    });
    if (h.actual) { done++; if (h.correct) ok++; }
    body.append(tr);
  }
  $("#hist-h").textContent = `${state.selected} hari · ` +
    (done ? `${ok}/${done} benar (${fmtNum((ok / done) * 100, 0)}%)` : "belum ada hasil yang jatuh tempo");
}

function select(h) {
  state.selected = String(h);
  document.querySelectorAll("#horizon-tabs [role=tab]").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.h === state.selected)));
  state.horizon?.select(state.selected);
  renderPanel();
}

function buildTabs() {
  const hs = Object.keys(state.latest.horizons).sort((a, b) => a - b);
  if (!hs.includes(state.selected)) state.selected = hs[0];
  const wrap = $("#horizon-tabs");
  wrap.replaceChildren();
  hs.forEach((h) => {
    const b = document.createElement("button");
    b.type = "button"; b.className = "tab"; b.role = "tab"; b.dataset.h = h;
    b.textContent = `${h} hari`;
    b.addEventListener("click", () => select(h));
    b.addEventListener("keydown", (e) => {
      const i = hs.indexOf(h), n = e.key === "ArrowRight" ? i + 1 : e.key === "ArrowLeft" ? i - 1 : null;
      if (n !== null && hs[n]) { select(hs[n]); wrap.querySelector(`[data-h="${hs[n]}"]`).focus(); }
    });
    wrap.append(b);
  });
  return hs;
}

function buildRanges() {
  const wrap = $("#ranges");
  RANGES.forEach((r) => {
    const b = document.createElement("button");
    b.type = "button"; b.className = "range"; b.textContent = r;
    b.setAttribute("aria-pressed", String(r === "1Y"));
    b.addEventListener("click", () => {
      wrap.querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
      state.charts.setRange(r);
    });
    wrap.append(b);
  });
}

async function start3D() {
  if (!hasWebGL()) return;
  try {
    const { createHero } = await import("./scene.js");
    const { createHorizonScene } = await import("./horizon3d.js");
    const mobile = window.matchMedia("(max-width: 700px)").matches;
    state.hero = createHero($("#hero-canvas"), { reduced: reducedMotion, mobile, onSlow: () => document.body.classList.add("no-webgl") });
    state.horizon = createHorizonScene($("#horizon-canvas"), { reduced: reducedMotion, onSelect: select });
    const hs = Object.entries(state.latest.horizons).sort((a, b) => a[0] - b[0]).map(([h, v]) => ({ h, direction: v.direction }));
    state.horizon.setHorizons(hs);
    state.horizon.select(state.selected);
    renderPanel();
  } catch (e) {
    console.warn("Visual 3D dinonaktifkan:", e);
    document.body.classList.add("no-webgl");
  }
}

async function main() {
  try {
    state.latest = await getJSON("/api/prediction/latest");
  } catch (e) {
    $("#asof").textContent = "";
    showBanner(e.status === 404
      ? "Prediksi belum tersedia: job harian belum pernah berhasil dijalankan."
      : "Gagal memuat prediksi. Coba muat ulang halaman.");
    return;
  }
  renderHeader(state.latest);
  buildTabs();
  select(state.selected);

  try {
    state.history = await getJSON("/api/prediction/history");
    renderHistory();
  } catch { /* riwayat opsional */ }

  try {
    state.charts = createCharts({ priceEl: $("#chart-price"), rsiEl: $("#chart-rsi"), macdEl: $("#chart-macd") });
    buildRanges();
    state.charts.setData(await getJSON("/api/prices"));
    state.charts.setRange("1Y");
    state.charts.setMarkers(state.history);
    document.addEventListener("themechange", () => { state.charts.restyle(); state.hero?.setState({ ...currentVisual() }); });
  } catch (e) {
    console.warn("Grafik harga tidak tersedia:", e);
  }
  start3D();
}

function currentVisual() {
  const v = state.latest.horizons[state.selected];
  return { prob: v.prob, threshold: v.threshold, direction: v.direction, sentiment: state.latest.inputs.news_sentiment };
}

main();
```
Catatan: `cssVar` diimpor tetapi tidak dipakai di berkas ini; hapus dari daftar impor bila linter Anda mengeluh.

- [ ] **Step 6: Jalankan tes e2e**

Run: `pytest tests/e2e -v`
Expected: semua PASS (termasuk `test_foundation.py` dari Task 10). Jika `errs != []`, baca pesan konsol; kegagalan umum: jalur impor `three` (pastikan importmap ada di `index.html`), atau `LightweightCharts` undefined (skrip vendor harus dimuat sebelum modul).

- [ ] **Step 7: Verifikasi visual manual di browser**

```bash
RUN_SCHEDULER=0 uvicorn app.main:app --port 8000
```
Karena `data/live/` masih kosong, halaman menampilkan banner "belum tersedia" (perilaku benar). Untuk melihat tampilan penuh, isi data sintetis:
```bash
python - <<'EOF'
from pathlib import Path
from tests.factories import seed_live_dir
from app import config
config.LIVE_DIR.mkdir(parents=True, exist_ok=True); config.CONTENT_DIR.mkdir(parents=True, exist_ok=True)
seed_live_dir(config.LIVE_DIR, config.CONTENT_DIR)
EOF
```
Buka `http://127.0.0.1:8000/` di Chrome. Periksa: font Geist/Geist Mono tampil, tema gelap dengan aksen emas, hero partikel bergerak, tab horizon dan simpul 3D sinkron, grafik harga dengan MA/Bollinger/RSI/MACD, tombol rentang bekerja. Ambil tangkapan layar desktop dan lebar 390px; bandingkan dengan gambar referensi pengguna. Hapus data sintetis sebelum menjalankan job asli: `rm -rf data/live/*` (hanya isi `webapp/data/live`).

- [ ] **Step 8: Commit**

```bash
git add -A && git commit -m "feat: halaman Prediksi (hero three.js, horizon 3D, grafik harga, riwayat)"
```

---

### Task 12: Halaman Riset dan Metodologi

**Files:**
- Create: `webapp/static/riset.html`, `webapp/static/metodologi.html`, `webapp/static/js/research.js`, `webapp/static/js/bars3d.js`, `webapp/tests/e2e/test_research_page.py`
- Modify: `webapp/tests/factories.py` (tambah data riset sintetis di `seed_live_dir`)

**Interfaces:**
- Consumes: `/api/research/{ablation,multiseed,multihorizon,holding_period,permutation_importance,backtest}` (Task 8/9), `common.js`.
- Produces: `createBars(canvas, items: [{label, value}], {reduced}) -> {dispose()}` (batang 3D dari nol, rotasi lambat).
- Kontrak DOM Riset: `#sec-ablation table`, `#bars3d-canvas`, `#sec-multiseed table`, `#sec-multihorizon table`, `#sec-holding table`, `#sec-perm .bar-row`, `#sec-figs img`, `#sec-backtest` (pesan bila 404).

- [ ] **Step 1: Perluas data sintetis (tes dulu butuh datanya)**

Di `webapp/tests/factories.py`, tepat sebelum `return feats` pada `seed_live_dir`, tambahkan:
```python
    atomic_write_json(content_dir / "multiseed.json", [
        {"Model": "B", "F1 Mean": 0.48732, "F1 Std": 0.051882}, {"Model": "F", "F1 Mean": 0.49, "F1 Std": 0.03}])
    atomic_write_json(content_dir / "multihorizon.json", [
        {"H": 3, "n_efektif": 143.3, "AUC_F": 0.5, "CI_lo": 0.431, "CI_hi": 0.567, "p_geser": 0.5035,
         "p_Holm_m8": 1.0, "signifikan_Holm_m8": False},
        {"H": 30, "n_efektif": 13.0, "AUC_F": 0.622, "CI_lo": 0.4, "CI_hi": 0.8, "p_geser": 0.1,
         "p_Holm_m8": 1.0, "signifikan_Holm_m8": False}])
    atomic_write_json(content_dir / "holding_period.json", [
        {"H": 7, "subset": "seluruh data", "n_jendela": 5759, "pct_positif": 55.4, "median_pct": 0.9,
         "p5_pct": -14.7, "p95_pct": 23.4, "terburuk_pct": -70.4}])
    atomic_write_json(content_dir / "permutation_importance.json", [
        {"Fitur": "Vol_30", "Baseline F1": 0.49, "Penurunan F1 (Importance)": 0.0287, "Std": 0.0088},
        {"Fitur": "MACD_Histogram", "Baseline F1": 0.49, "Penurunan F1 (Importance)": 0.0226, "Std": 0.0076}])
```

- [ ] **Step 2: Tulis tes e2e (gagal dulu)**

`webapp/tests/e2e/test_research_page.py`:
```python
import pytest

from tests.e2e.conftest import collect_errors

pytestmark = pytest.mark.e2e


def test_research_sections_render(page, server):
    errs = collect_errors(page)
    page.goto(server + "/riset")
    page.wait_for_selector("#sec-ablation table tbody tr")
    assert page.locator("#sec-ablation table tbody tr").count() == 2
    assert page.locator("#sec-multiseed table tbody tr").count() == 2
    assert page.locator("#sec-multihorizon table tbody tr").count() == 2
    assert "Belum terbukti lebih baik dari tebakan acak" in page.inner_text("#sec-multihorizon")
    assert page.locator("#sec-holding table tbody tr").count() == 1
    assert page.locator("#sec-perm .bar-row").count() == 2
    assert page.locator("#bars3d-canvas").count() == 1
    # backtest tidak diekspor -> pesan jelas, bukan area kosong
    assert "belum tersedia" in page.inner_text("#sec-backtest").lower()
    assert page.locator("footer").inner_text().lower().count("bukan saran investasi") == 1
    # gambar yang tidak ada tidak boleh menimbulkan error konsol selain 404 sumber daya
    assert [e for e in errs if "404" not in e] == []


def test_methodology_page(page, server):
    page.goto(server + "/metodologi")
    assert "Metodologi" in page.inner_text("h1")
    assert "bukan saran investasi" in page.inner_text("footer").lower()
```
Run: `pytest tests/e2e/test_research_page.py -v` → Expected: FAIL (404 halaman).

- [ ] **Step 3: `bars3d.js`**

`webapp/static/js/bars3d.js`:
```js
import * as THREE from "three";
import { cssVar } from "./common.js";

export function createBars(canvas, items, { reduced = false } = {}) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(40, 1, 0.1, 100);
  camera.position.set(0, 4.5, 11);
  camera.lookAt(0, 1.2, 0);
  scene.add(new THREE.AmbientLight(0xffffff, 0.9));
  const key = new THREE.DirectionalLight(0xffffff, 1.4);
  key.position.set(4, 8, 6);
  scene.add(key);

  const group = new THREE.Group();
  scene.add(group);
  const gap = 1.5, x0 = -((items.length - 1) * gap) / 2, SCALE = 5;   // skala dari nol: tinggi = nilai × 5
  items.forEach((it, i) => {
    const h = Math.max(0.02, it.value * SCALE);
    const m = new THREE.Mesh(new THREE.BoxGeometry(0.9, h, 0.9),
      new THREE.MeshStandardMaterial({ color: new THREE.Color(cssVar("--gold")), roughness: 0.4, metalness: 0.25 }));
    m.position.set(x0 + i * gap, h / 2, 0);
    group.add(m);
    const c = document.createElement("canvas");
    c.width = 128; c.height = 48;
    const g = c.getContext("2d");
    g.font = '600 28px "Geist Mono", monospace';
    g.fillStyle = cssVar("--text"); g.textAlign = "center"; g.textBaseline = "middle";
    g.fillText(it.label, 64, 24);
    const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(c), transparent: true }));
    s.scale.set(1.2, 0.45, 1);
    s.position.set(x0 + i * gap, -0.4, 0.9);
    group.add(s);
  });

  const resize = () => {
    const w = canvas.clientWidth || 600, h = canvas.clientHeight || 240;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.render(scene, camera);
  };
  const ro = new ResizeObserver(resize);
  ro.observe(canvas);
  let raf = 0, visible = true;
  const io = new IntersectionObserver((e) => { visible = e[0].isIntersecting; });
  io.observe(canvas);
  const loop = (t) => {
    raf = requestAnimationFrame(loop);
    if (document.hidden || !visible) return;
    group.rotation.y = Math.sin(t / 3000) * 0.35;
    renderer.render(scene, camera);
  };
  if (!reduced) raf = requestAnimationFrame(loop);
  resize();
  return { dispose() { cancelAnimationFrame(raf); ro.disconnect(); io.disconnect(); renderer.dispose(); } };
}
```

- [ ] **Step 4: `research.js`**

`webapp/static/js/research.js`:
```js
import { $, fmtNum, getJSON, hasWebGL, initTheme, markCapabilities, reducedMotion } from "./common.js";

initTheme();
markCapabilities();

function el(tag, text, className) {
  const e = document.createElement(tag);
  if (text !== undefined) e.textContent = text;
  if (className) e.className = className;
  return e;
}

function renderTable(container, rows, spec, { highlight } = {}) {
  const table = el("table");
  const thead = el("thead"), hr = el("tr");
  spec.forEach((c) => hr.append(el("th", c.label, c.num ? "num" : "")));
  thead.append(hr);
  const tbody = el("tbody");
  rows.forEach((r) => {
    const tr = el("tr", undefined, highlight && highlight(r) ? "hl" : "");
    spec.forEach((c) => {
      const v = c.get ? c.get(r) : r[c.key];
      tr.append(el("td", v == null ? "—" : typeof v === "number" ? fmtNum(v, c.d ?? 2) : String(v), c.num ? "num mono" : ""));
    });
    tbody.append(tr);
  });
  table.append(thead, tbody);
  const wrap = el("div", undefined, "table-wrap");
  wrap.append(table);
  container.append(wrap);
}

function unavailable(container, text = "Data belum tersedia.") {
  container.append(el("p", text, "muted"));
}

async function section(id, name, render) {
  const box = $("#" + id);
  try {
    render(box, await getJSON("/api/research/" + name));
  } catch (e) {
    unavailable(box, e.status === 404 ? "Data belum tersedia (belum diekspor dari notebook)." : "Gagal memuat data.");
  }
}

section("sec-ablation", "ablation", async (box, rows) => {
  renderTable(box, rows, [
    { key: "Model", label: "Model" }, { key: "Deskripsi", label: "Deskripsi" },
    { key: "N Fitur", label: "Fitur", num: true, d: 0 }, { key: "Accuracy", label: "Accuracy", num: true, d: 4 },
    { key: "Precision", label: "Precision", num: true, d: 4 }, { key: "Recall", label: "Recall", num: true, d: 4 },
    { key: "F1-Weighted", label: "F1-weighted", num: true, d: 4 },
  ], { highlight: (r) => r.Model === "F" });
  if (hasWebGL()) {
    try {
      const { createBars } = await import("./bars3d.js");
      createBars($("#bars3d-canvas"), rows.map((r) => ({ label: r.Model, value: r["F1-Weighted"] })), { reduced: reducedMotion });
    } catch (e) { console.warn("Visual 3D dinonaktifkan:", e); document.body.classList.add("no-webgl"); }
  }
});

section("sec-multiseed", "multiseed", (box, rows) => renderTable(box, rows, [
  { key: "Model", label: "Model" }, { key: "F1 Mean", label: "F1 rata-rata (5 seed)", num: true, d: 4 },
  { key: "F1 Std", label: "Simpangan baku", num: true, d: 4 }]));

section("sec-multihorizon", "multihorizon", (box, rows) => {
  renderTable(box, rows, [
    { key: "H", label: "Horizon (hari)", num: true, d: 0 },
    { key: "n_efektif", label: "n efektif", num: true, d: 1 },
    { key: "AUC_F", label: "AUC Model F", num: true, d: 3 },
    { label: "CI95 (blok-bootstrap)", num: true, get: (r) => `${fmtNum(r.CI_lo, 3)} – ${fmtNum(r.CI_hi, 3)}` },
    { key: "p_geser", label: "p geser-sirkular", num: true, d: 4 },
    { key: "p_Holm_m8", label: "p Holm (m=8)", num: true, d: 4 },
    { label: "Kesimpulan", get: (r) => (r.signifikan_Holm_m8 ? "Signifikan setelah koreksi Holm (m=8)" : "Belum terbukti lebih baik dari tebakan acak") },
  ]);
});

section("sec-holding", "holding_period", (box, rows) => renderTable(box, rows, [
  { key: "H", label: "Masa pegang (hari)", num: true, d: 0 }, { key: "subset", label: "Subset" },
  { key: "n_jendela", label: "Jendela", num: true, d: 0 }, { key: "pct_positif", label: "% positif", num: true, d: 1 },
  { key: "median_pct", label: "Median %", num: true, d: 1 }, { key: "p5_pct", label: "P5 %", num: true, d: 1 },
  { key: "p95_pct", label: "P95 %", num: true, d: 1 }, { key: "terburuk_pct", label: "Terburuk %", num: true, d: 1 }]));

section("sec-perm", "permutation_importance", (box, rows) => {
  const key = "Penurunan F1 (Importance)";
  const max = Math.max(...rows.map((r) => r[key]), 1e-9);
  const wrap = el("div", undefined, "bars");
  rows.forEach((r) => {
    const row = el("div", undefined, "bar-row");
    const bar = el("div", undefined, "bar"), fill = el("span");
    fill.style.width = `${Math.max(0, (r[key] / max) * 100)}%`;
    bar.append(fill);
    row.append(el("span", r.Fitur, "mono"), bar, el("span", fmtNum(r[key], 4), "mono"));
    wrap.append(row);
  });
  box.append(wrap);
});

const FIGS = ["ablation_f1_chart", "multiseed_f1", "confusion_matrices", "permutation_importance", "stage1_lr_vs_lstm",
  "learning_curves", "model_C_probability_distribution", "model_C_training_curves"];
const figs = $("#sec-figs .figs");
FIGS.forEach((n) => {
  const img = el("img");
  img.src = `/static/research/${n}.png`;
  img.alt = n.replaceAll("_", " ");
  img.loading = "lazy";
  img.addEventListener("error", () => img.remove());
  figs.append(img);
});

(async () => {
  const box = $("#sec-backtest");
  try {
    const d = await getJSON("/api/research/backtest");
    box.append(el("pre", JSON.stringify(d, null, 1), "mono"));
  } catch {
    unavailable(box, "Belum tersedia: output sel backtest pada notebook belum diekspor.");
  }
})();
```

- [ ] **Step 5: `riset.html`**

`webapp/static/riset.html`:
```html
<!doctype html>
<html lang="id" data-theme="dark">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Hasil Riset — Bitcoin Trend</title>
  <meta name="description" content="Hasil ablation study, uji signifikansi, dan analisis multi-horizon sistem prediksi tren Bitcoin.">
  <link rel="preload" href="/static/fonts/Geist-Variable.woff2" as="font" type="font/woff2" crossorigin>
  <link rel="preload" href="/static/fonts/GeistMono-Variable.woff2" as="font" type="font/woff2" crossorigin>
  <link rel="stylesheet" href="/static/css/tokens.css">
  <link rel="stylesheet" href="/static/css/app.css">
  <script type="importmap">{"imports":{"three":"/static/vendor/three.module.min.js"}}</script>
</head>
<body class="page-research">
  <header class="topbar">
    <a class="brand" href="/">Bitcoin&nbsp;Trend</a>
    <nav aria-label="Utama"><a href="/">Prediksi</a><a href="/riset" aria-current="page">Riset</a><a href="/metodologi">Metodologi</a></nav>
    <button id="theme-toggle" class="icon-btn" type="button" aria-label="Ganti tema terang/gelap">◐</button>
  </header>
  <main>
    <h1 style="font-size:clamp(1.8rem,6vw,2.6rem);margin:24px 0 4px">Hasil riset</h1>
    <p class="muted">Seluruh angka berasal dari output notebook tugas akhir. Pada data uji, tidak ada horizon prediksi yang terbukti lebih baik dari tebakan acak setelah koreksi pengujian berganda.</p>

    <section class="card" id="sec-ablation" aria-labelledby="h-abl">
      <h2 id="h-abl">Ablation study (model A–F, data uji)</h2>
      <canvas id="bars3d-canvas" aria-hidden="true"></canvas>
      <p class="muted">Grafik batang 3D menunjukkan F1-weighted per model dengan skala dari nol; angka lengkap ada pada tabel.</p>
    </section>
    <section class="card" id="sec-multiseed" aria-labelledby="h-ms"><h2 id="h-ms">Validasi multi-seed</h2></section>
    <section class="card" id="sec-multihorizon" aria-labelledby="h-mh">
      <h2 id="h-mh">Analisis multi-horizon</h2>
      <p class="muted">AUC Model F pada label arah kumulatif H hari. Interval kepercayaan memakai block-bootstrap; koreksi Holm memperhitungkan 8 horizon yang diuji sekaligus.</p>
    </section>
    <section class="card" id="sec-holding" aria-labelledby="h-hp">
      <h2 id="h-hp">Pembanding keuangan: distribusi return masa pegang</h2>
      <p class="muted">Deskriptif, tanpa pelatihan. Persentase positif yang tinggi mencerminkan tren naik historis Bitcoin, bukan kemampuan model.</p>
    </section>
    <section class="card" id="sec-perm" aria-labelledby="h-pi"><h2 id="h-pi">Permutation feature importance (Model F)</h2></section>
    <section class="card" id="sec-backtest" aria-labelledby="h-bt"><h2 id="h-bt">Backtesting</h2></section>
    <section class="card" id="sec-figs" aria-labelledby="h-fg"><h2 id="h-fg">Grafik dari notebook</h2><div class="figs"></div></section>
  </main>
  <footer class="footer"><p><strong>Bukan saran investasi.</strong> Hasil ini berasal dari penelitian tugas akhir.</p></footer>
  <script type="module" src="/static/js/research.js"></script>
</body>
</html>
```
Catatan: judul `<h2>` ada di dalam `section` sebelum `renderTable` menambahkan tabel; tes `inner_text("#sec-multihorizon")` juga menangkap teks kesimpulan di tabel.

- [ ] **Step 6: `metodologi.html`**

`webapp/static/metodologi.html`:
```html
<!doctype html>
<html lang="id" data-theme="dark">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Metodologi — Bitcoin Trend</title>
  <meta name="description" content="Cara kerja sistem prediksi tren Bitcoin: data, fitur, model LSTM, evaluasi, dan batasannya.">
  <link rel="preload" href="/static/fonts/Geist-Variable.woff2" as="font" type="font/woff2" crossorigin>
  <link rel="preload" href="/static/fonts/GeistMono-Variable.woff2" as="font" type="font/woff2" crossorigin>
  <link rel="stylesheet" href="/static/css/tokens.css">
  <link rel="stylesheet" href="/static/css/app.css">
</head>
<body class="page-method no-webgl">
  <header class="topbar">
    <a class="brand" href="/">Bitcoin&nbsp;Trend</a>
    <nav aria-label="Utama"><a href="/">Prediksi</a><a href="/riset">Riset</a><a href="/metodologi" aria-current="page">Metodologi</a></nav>
    <button id="theme-toggle" class="icon-btn" type="button" aria-label="Ganti tema terang/gelap">◐</button>
  </header>
  <main>
    <article class="prose">
      <h1 style="font-size:clamp(1.8rem,6vw,2.6rem)">Metodologi</h1>
      <h2>Tujuan</h2>
      <p>Memprediksi arah harga penutupan Bitcoin (naik atau turun) dari data historis, sentimen berita, dan Fear &amp; Greed Index, lalu menguji secara jujur apakah model lebih baik dari tebakan acak.</p>
      <h2>Data</h2>
      <ul>
        <li>Harga penutupan harian BTC/USD dari Coin Metrics (2018-02-01 hingga 2026-04-30 untuk pelatihan dan pengujian).</li>
        <li>Fear &amp; Greed Index dari alternative.me, dibagi 100 (skala 0–1).</li>
        <li>Judul berita Bitcoin; sentimen dinilai oleh Claude Haiku 4.5 pada skala −10 sampai +10 dengan tiga prompt berbeda, lalu dirata-ratakan.</li>
      </ul>
      <h2>Fitur (13)</h2>
      <p>11 indikator teknikal (return harian, MA7/30/90, volatilitas 7 dan 30 hari, RSI14, MACD, sinyal MACD, histogram MACD, lebar Bollinger) ditambah skor sentimen berita dan Fear &amp; Greed Index. Fitur teknikal dan sentimen dinormalisasi dengan RobustScaler yang hanya dilatih pada data latih, lalu dipotong pada ±5.</p>
      <h2>Model</h2>
      <p>LSTM dua lapis (64 unit, batch normalization, dropout 0,3, regularisasi L2 0,001) dengan jendela 20 hari, lapis Dense 32 unit, dan keluaran sigmoid. Pemisahan data kronologis 70/15/15. Keputusan naik/turun memakai ambang yang dipilih dari data validasi, bukan 0,5.</p>
      <h2>Evaluasi</h2>
      <p>Ablation study model A–F, McNemar dan Wilcoxon, validasi multi-seed, analisis multi-horizon (AUC dengan block-bootstrap, uji permutasi geser-sirkular, koreksi Holm). Rincian ada pada halaman <a href="/riset">Riset</a>.</p>
      <h2>Prediksi harian</h2>
      <p>Setiap hari sekitar pukul 00.30 UTC, sistem mengambil data hari penuh terakhir, menghitung fitur, menilai sentimen berita, lalu menjalankan model. Hasilnya disimpan sebagai snapshot; halaman web hanya membaca snapshot, tidak menjalankan model pada setiap kunjungan.</p>
      <h2>Batasan yang perlu dipahami</h2>
      <ul>
        <li>Pada data uji, prediksi multi-horizon <strong>belum terbukti lebih baik dari tebakan acak</strong>. Probabilitas ditampilkan sebagai informasi, bukan sinyal beli atau jual.</li>
        <li>Berita live diambil dari GDELT dan disaring dengan aturan sederhana (judul menyebut Bitcoin/BTC, bukan konten sponsor). Korpus latih dibersihkan lebih ketat, sehingga distribusi berita live dapat sedikit berbeda.</li>
        <li>Penilaian sentimen oleh LLM tidak sepenuhnya deterministik.</li>
        <li>Harga memakai referensi harian Coin Metrics (UTC), bukan harga bursa tertentu.</li>
      </ul>
      <h2>Atribusi</h2>
      <p>Font Geist dan Geist Mono (Vercel, lisensi OFL). three.js (MIT). <a href="https://www.tradingview.com/" rel="noopener">TradingView Lightweight Charts™</a> (Apache-2.0). Data: Coin Metrics, alternative.me, GDELT.</p>
    </article>
  </main>
  <footer class="footer"><p><strong>Bukan saran investasi.</strong> Hasil ini berasal dari penelitian tugas akhir.</p></footer>
  <script type="module">
    import { initTheme } from "/static/js/common.js";
    initTheme();
  </script>
</body>
</html>
```

- [ ] **Step 7: Jalankan tes**

Run: `pytest tests/e2e -v` → Expected: semua PASS.
Jika `test_research_sections_render` melaporkan galat konsol selain 404 (gambar tidak ada pada data uji), periksa `research.js`.

- [ ] **Step 8: Commit**

```bash
git add -A && git commit -m "feat: halaman Riset (tabel, bar 3D, bukti per horizon) dan Metodologi"
```

---

### Task 13: Ketahanan (tanpa WebGL, reduced-motion, ponsel), pengemasan, dan verifikasi akhir

**Files:**
- Create: `webapp/tests/e2e/test_resilience.py`, `webapp/requirements-dev.txt`, `webapp/Dockerfile`, `webapp/README.md`
- Modify: `webapp/requirements.txt` (pindahkan `pytest*` ke `requirements-dev.txt`)

**Interfaces:**
- Consumes: semua task sebelumnya.

- [ ] **Step 1: Tes ketahanan (Review Focus 5)**

`webapp/tests/e2e/test_resilience.py`:
```python
import pytest

from tests.e2e.conftest import collect_errors

pytestmark = pytest.mark.e2e

NO_WEBGL = """
const orig = HTMLCanvasElement.prototype.getContext;
HTMLCanvasElement.prototype.getContext = function (t, ...a) {
  if (/webgl/i.test(t)) return null;
  return orig.call(this, t, ...a);
};
"""


def test_without_webgl_data_still_readable(browser, server):
    ctx = browser.new_context()
    page = ctx.new_page()
    page.add_init_script(NO_WEBGL)
    errs = collect_errors(page)
    page.goto(server + "/")
    page.wait_for_selector("#prediction-direction:not(:text('—'))")
    assert page.evaluate("document.body.classList.contains('no-webgl')")
    assert page.inner_text("#prediction-direction") == "NAIK"
    assert page.inner_text("#price").startswith("$")
    assert page.is_hidden("#hero-canvas") and page.is_hidden("#horizon-canvas")
    assert page.locator("#chart-price canvas").count() >= 1          # grafik 2D tetap jalan
    assert errs == []
    ctx.close()


def test_reduced_motion_marked_and_no_errors(browser, server):
    ctx = browser.new_context(reduced_motion="reduce")
    page = ctx.new_page()
    errs = collect_errors(page)
    page.goto(server + "/")
    page.wait_for_selector("#prediction-direction:not(:text('—'))")
    assert page.evaluate("document.body.dataset.motion") == "reduced"
    assert errs == []
    ctx.close()


@pytest.mark.parametrize("path", ["/", "/riset", "/metodologi"])
def test_no_horizontal_scroll_on_phone(browser, server, path):
    ctx = browser.new_context(viewport={"width": 390, "height": 844}, device_scale_factor=2)
    page = ctx.new_page()
    page.goto(server + path)
    page.wait_for_load_state("networkidle")
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1")
    ctx.close()
```
Run: `pytest tests/e2e/test_resilience.py -v`
Expected: PASS. Jika `no_horizontal_scroll` gagal pada `/riset`, bungkus tabel lebar di `.table-wrap` (sudah) dan periksa elemen yang melebar (gunakan `page.evaluate` untuk mencari elemen dengan `scrollWidth > innerWidth`).

- [ ] **Step 2: Pisahkan dependensi dev, tulis Dockerfile dan README**

`webapp/requirements-dev.txt`:
```
-r requirements.txt
pytest>=8
pytest-playwright>=0.6
```
Hapus baris `pytest>=8` dan `pytest-playwright>=0.6` dari `webapp/requirements.txt`.

`webapp/Dockerfile`:
```dockerfile
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app ./app
COPY static ./static
COPY content ./content
ENV ARTIFACTS_DIR=/data/artifacts LIVE_DIR=/data/live SEED_PRICE_TSV=/data/artifacts/coin_metrics.tsv RUN_SCHEDULER=1
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

`webapp/README.md`:
````markdown
# Bitcoin Trend — website prediksi

## Prasyarat
Taruh artefak hasil ekspor dari notebook (10) di `ARTIFACTS_DIR` (default `../data/model_artifacts`):
`scaler.pkl`, `models/model_F.keras`, `threshold_beku.json`, `preprocessed.pkl` (untuk tes paritas),
dan untuk multi-horizon: `multihorizon/F_h{H}_s{seed}.keras` serta `multihorizon/C_h{H}_s{seed}.npz`
(H = 3,5,7,15,20,25,30,35; seed = 47,123,2024). Lalu: `python -m scripts.compute_mh_thresholds`.
Horizon tanpa berkasnya otomatis tidak ditampilkan.

## Menjalankan
```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements-dev.txt && python -m playwright install chromium
echo 'ANTHROPIC_API_KEY=sk-ant-...' > .env           # tidak ikut git
python -m app.jobs                                     # job harian pertama (±3 menit: mengisi sentimen 22 hari)
uvicorn app.main:app --port 8000                       # buka http://127.0.0.1:8000
```
Penjadwalan: `RUN_SCHEDULER=1` menjalankan job tiap hari 00.30 UTC di dalam proses web; alternatifnya cron:
`30 0 * * * cd /path/webapp && .venv/bin/python -m app.jobs`.

## Menyegarkan hasil riset
`python -m scripts.export_research "<notebook>.ipynb"` (membaca output sel notebook; notebook tidak diubah).

## Tes
`pytest -m "not e2e"` (backend), `pytest -m e2e` (browser).
````

- [ ] **Step 3: Seluruh tes**

Run: `pytest -q`
Expected: semua PASS; tes yang butuh artefak notebook (10) boleh SKIP bila belum dipasang, dan harus disebutkan dalam laporan akhir.

- [ ] **Step 4: Pasang artefak notebook (10) dan jalankan paritas nyata (butuh tindakan pengguna)**

Minta pengguna menaruh artefak dari notebook (10) (lihat README bagian Prasyarat). Setelah ada:
```bash
python -m scripts.compute_mh_thresholds
pytest tests/test_inference.py tests/test_features.py -v
```
Expected: `test_real_artifacts_load_and_predict` PASS (bukan skip), paritas fitur PASS, dan `compute_mh_thresholds` mencetak threshold untuk setiap horizon yang berkasnya ada serta daftar horizon yang belum ada.

- [ ] **Step 5: Jalankan job nyata dan lihat hasilnya (butuh `ANTHROPIC_API_KEY`, internet; biaya ±66 panggilan Haiku untuk run pertama)**

```bash
python -m app.jobs
cat data/live/latest.json
```
Expected: `as_of` = hari penuh terakhir (UTC), `horizons` memuat `"1"` (dan horizon lain bila model multi-horizon terpasang), `inputs.headline_count` masuk akal. Jalankan lagi `python -m app.jobs` → Expected: "sudah mutakhir" tanpa panggilan LLM baru.

- [ ] **Step 6: Verifikasi visual akhir di browser sungguhan**

```bash
uvicorn app.main:app --port 8000
```
Buka `http://127.0.0.1:8000/`, `/riset`, `/metodologi` di desktop dan lebar 390px. Periksa daftar berikut dan laporkan hasilnya apa adanya:
- [ ] Geist untuk teks dan Geist Mono untuk angka (inspeksi elemen: `font-family`).
- [ ] Tema gelap hitam hangat dengan aksen emas; mode terang terbaca (kontras teks).
- [ ] Hero partikel bergerak halus, tidak menutupi teks; tenang saat probabilitas dekat ambang.
- [ ] Tab horizon dan simpul 3D sinkron; badge "Belum terbukti lebih baik dari tebakan acak" muncul pada horizon > 1 yang tidak signifikan.
- [ ] Grafik harga dengan MA, Bollinger, RSI, MACD; tombol rentang bekerja; penanda prediksi terlihat.
- [ ] Banner muncul bila `latest.json` dihapus sementara (lalu kembalikan) dan bila data lebih tua dari 2 hari.
- [ ] Keyboard: Tab menjangkau semua kontrol, fokus terlihat, panah kiri/kanan berpindah horizon.

- [ ] **Step 7: Commit**

```bash
git add -A && git commit -m "chore: tes ketahanan, Dockerfile, README"
```

---

## Self-Review (diisi pembuat rencana)

**Cakupan spec:** tujuan & kriteria (Task 7, 11, 12); stack/keputusan (Task 1, 10); struktur (semua); halaman 1–4 (Task 10–12); alur job (Task 7); API (Task 8); error handling (Task 7, 8, 11); pengujian paritas (Task 2, 6); ekspor riset (Task 9); desain visual, tema emas, Geist, three.js, fallback, reduced-motion (Task 10, 11, 13); multi-horizon (Task 6, 7, 9, 11); risiko artefak/scaler (Task 6, 13). Backtesting: sengaja ditampilkan sebagai "belum tersedia" karena output notebook (10) kosong (tercatat di spec bagian 10 dan Task 9/12).

**Konsistensi tipe:** `Predictor.predict -> {int: {prob, threshold, direction}}`, `jobs.run_daily` mengubah kunci jadi string dan menambah `target_date`; `latest.json`/`history.json` dipakai konsisten oleh Task 7, 8, 11 dan `tests/factories.py`. Nama kolom `chart.json` (`date, close, MA7, MA30, MA90, RSI14, MACD, MACD_Signal, MACD_Histogram, BB_mid, BB_up, BB_dn`) sama di `features.chart_frame`, `chart.js`, dan factories. Evidence per horizon (`auc, ci_lo, ci_hi, p_holm, significant, label`) sama di Task 9, 8, 11.

**Titik risiko yang tidak bisa diverifikasi sebelum eksekusi (harus dilaporkan, bukan ditebak):** kecocokan versi Keras dengan `.keras` dari Colab (Task 1 Step 3); kesamaan Coin Metrics `PriceUSD` dengan data latih (Task 4 Step 4); ketersediaan dan batas laju GDELT; keberadaan path font di paket `geist` (Task 10 Step 1); artefak notebook (10) dan folder `multihorizon` dari pengguna.
