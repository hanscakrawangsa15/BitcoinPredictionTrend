"""
Konfigurasi global untuk pipeline prediksi tren Bitcoin (LSTM + Sentimen LLM + Fear & Greed).

Diporting dari `[NEW_DATA]_TA_Bitcoin_FINAL_Documented_(Heading_vs_Content).ipynb`
(Bagian 0), disesuaikan untuk jalan sebagai skrip Python lokal (bukan Colab):
- Tidak ada Google Drive; semua path menunjuk ke folder `data/` proyek ini.
- ANTHROPIC_API_KEY dibaca dari environment variable, bukan `google.colab.userdata`.

Import modul lain di package ini SELALU lewat `import config` (bukan
`from tensorflow import ...` duluan) supaya environment variable determinisme
GPU sempat diset sebelum TensorFlow membangun graph apa pun.
"""
import os
from pathlib import Path

import numpy as np
import tensorflow as tf

# --- Muat .env (mis. scripts/.env berisi ANTHROPIC_API_KEY) tanpa dependency tambahan ---
def _load_dotenv(path: Path):
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_PROJECT_ROOT = Path(__file__).resolve().parents[2]
for _env_path in (_PROJECT_ROOT / "scripts" / ".env", _PROJECT_ROOT / ".env", Path(__file__).resolve().parent / ".env"):
    _load_dotenv(_env_path)

# --- Determinism GPU: wajib diaktifkan SEBELUM model apa pun dibangun ---
# Tanpa ini, tf.random.set_seed() saja TIDAK menjamin hasil identik antar-run karena
# operasi LSTM di GPU (cuDNN) memakai reduksi paralel yang urutannya tidak deterministik.
os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")
os.environ.setdefault("PYTHONHASHSEED", "47")
tf.config.experimental.enable_op_determinism()

# --- Path proyek ---
BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data"
ARTIFACT_DIR = DATA_DIR / "model_artifacts"
MODELS_DIR = ARTIFACT_DIR / "models"
FIGURES_DIR = ARTIFACT_DIR / "figures"
for d in (ARTIFACT_DIR, MODELS_DIR, FIGURES_DIR):
    d.mkdir(parents=True, exist_ok=True)

PRICE_PATH = DATA_DIR / "coin_metrics.tsv"
NEWS_PATH = DATA_DIR / "news_bitcoin_clean.csv"
SENTIMENT_CACHE_NEW = DATA_DIR / "sentiment_cache_new.csv"          # aktif, 3-prompt heading
RESULTS_PATH = ARTIFACT_DIR / "ablation_results.csv"

# --- Anthropic API (untuk ekstraksi sentimen berita) ---
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY")
SENTIMENT_MODEL = "claude-haiku-4-5"

# --- Konfigurasi Global Model (FINAL) ---
SEED = 47
SEQ_LEN = 20
CLIP_VAL = 5.0

UNITS = 64
DROPOUT = 0.3
L2_REG = 0.001     # FINAL: hasil diagnostik isolasi (lihat Bagian 5a notebook asli)
LR = 0.0003
EPOCHS = 100
BATCH_SIZE = 64
PATIENCE = 20

LABEL_MAP = {0: "TURUN", 1: "NAIK"}
MULTISEED_LIST = [47, 123, 2024, 7, 999]

# --- Feature engineering & split ---
TECH_FEATURES = [
    "daily_return", "MA7", "MA30", "MA90",
    "Vol_7", "Vol_30", "RSI14",
    "MACD", "MACD_Signal", "MACD_Histogram", "BB_width",
]
SENTIMENT_COLS_3PROMPT = [
    "news_sentiment_pemahaman", "news_sentiment_detail", "news_sentiment_bullbear",
]
# Skor sentimen lama satu-prompt (`news_sentiment`, dari sentiment_cache.csv) TIDAK dipakai
# lagi. Fitur sentimen final: kalau SENTIMENT_FEATURE_OVERRIDE None, dipilih otomatis di
# preprocessing.py (MI tertinggi terhadap label di train set). Isi salah satu dari
# SENTIMENT_COLS_3PROMPT untuk memaksa fitur tertentu, lewati pemilihan otomatis.
SENTIMENT_FEATURE_OVERRIDE = "news_sentiment_bullbear"


def build_all_features(sentiment_feature: str) -> list:
    return TECH_FEATURES + [sentiment_feature, "fear_greed_index_scaled"]  # 13 fitur


def build_model_features(sentiment_feature: str) -> dict:
    return {
        "A": TECH_FEATURES,
        "B": ["daily_return"],
        "C": TECH_FEATURES,
        "D": TECH_FEATURES + [sentiment_feature],
        "E": TECH_FEATURES + ["fear_greed_index_scaled"],
        "F": TECH_FEATURES + [sentiment_feature, "fear_greed_index_scaled"],
    }


CUTOFF_START = "2018-02-01"
CUTOFF_END = "2026-04-30"

tf.random.set_seed(SEED)
np.random.seed(SEED)
