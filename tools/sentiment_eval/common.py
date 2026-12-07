"""Bagian bersama: lokasi file dan pemuatan gold (label manual)."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
MIN_DATE = "2018-02-01"      # awal periode yang diskor LLM di notebook; baris percobaan 2013 tidak ikut
NOTEBOOK_CACHE = ROOT / "data" / "sentiment_cache_new.csv"   # skor harian dari notebook (tiga prompt); inilah yang masuk ke LSTM
SPLIT_DATE = "2025-01-01"    # pengembangan = latih+validasi LSTM (sebelum tanggal ini); uji = sesudahnya. Prompt dikunci dari pengembangan, uji dilihat sekali.


def default_gold_path():
    for p in (ROOT / "data" / "news_labeled_manual.csv", ROOT / "news_labeled_manual.csv"):
        if p.exists():
            return p
    raise FileNotFoundError("news_labeled_manual.csv tidak ditemukan")


def load_gold(path=None):
    """Satu baris per judul berlabel. group: judul_saja (Cryptopanic, tanpa URL) atau berurl."""
    g = pd.read_csv(path or default_gold_path(), dtype={"url": str, "url_dipakai": str}, keep_default_na=False)
    g = g[g["date"] >= MIN_DATE].copy()
    g["manual_label"] = g["manual_label"].astype(int)
    g["periode"] = g["date"].map(lambda d: "pengembangan" if d < SPLIT_DATE else "uji")
    g["group"] = g["source_db"].map(lambda s: "judul_saja" if s == "cryptopanic_public" else "berurl")
    return g.sort_values("row_id").reset_index(drop=True)


def day_groups(gold):
    """tanggal -> [(row_id, judul), ...] urut row_id: persis judul yang Anda beri label pada hari itu."""
    out = {}
    for r in gold.itertuples():
        out.setdefault(r.date, []).append((int(r.row_id), r.title))
    return {d: sorted(v) for d, v in out.items()}
