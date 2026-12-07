"""
Data preprocessing untuk pipeline prediksi tren Bitcoin.

Diporting dari notebook, Bagian 1-4:
  1. Pengumpulan Data (harga, berita, Fear & Greed Index)
  2. Feature Engineering (11 indikator teknikal + label biner)
  3. Ekstraksi Sentimen Berita via LLM (3 prompt heading + 1 skor umum lama)
  4. Definisi Fitur per Model Ablasi, Split Dataset, Normalisasi, Mutual Information

Jalankan langsung (`python3 preprocessing.py`) untuk generate seluruh artefak yang
dibutuhkan `train.py`, disimpan di `config.ARTIFACT_DIR`. Modul ini juga bisa
diimpor fungsi-per-fungsi untuk eksplorasi manual.
"""
import pickle
import re
import time

import numpy as np
import pandas as pd
import requests
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import RobustScaler
from tqdm.auto import tqdm

import config

# ============================================================================
# 1. Pengumpulan Data
# ============================================================================

def load_price_data(path=config.PRICE_PATH) -> pd.DataFrame:
    try:
        df_price = pd.read_csv(path, sep="\t", encoding="utf-16")
    except UnicodeDecodeError:
        df_price = pd.read_csv(path, sep="\t")

    df_price.columns = ["date", "close"]
    df_price["date"] = pd.to_datetime(df_price["date"])
    df_price["close"] = pd.to_numeric(df_price["close"], errors="coerce")
    df_price = df_price.dropna().sort_values("date").reset_index(drop=True)

    print(f"Data harga: {df_price.shape[0]} baris | "
          f"{df_price['date'].min().date()} s/d {df_price['date'].max().date()}")
    return df_price


def load_news_data(path=config.NEWS_PATH) -> pd.DataFrame:
    df_news = pd.read_csv(path)
    df_news["date"] = pd.to_datetime(df_news["date"]).dt.normalize()
    df_news = df_news.sort_values("date").reset_index(drop=True)

    print(f"Data berita (bersih): {df_news.shape[0]} baris | "
          f"{df_news['date'].min().date()} s/d {df_news['date'].max().date()}")
    return df_news


def fetch_fear_greed() -> pd.DataFrame:
    fg_url = "https://api.alternative.me/fng/?limit=0&format=json"
    fg_data = requests.get(fg_url, timeout=30).json()["data"]

    df_fg = pd.DataFrame(fg_data)
    df_fg["date"] = pd.to_datetime(df_fg["timestamp"].astype(int), unit="s").dt.normalize()
    df_fg["fear_greed_index"] = df_fg["value"].astype(float)
    df_fg = df_fg[["date", "fear_greed_index"]].sort_values("date").reset_index(drop=True)

    print(f"Fear & Greed Index: {df_fg.shape[0]} baris | "
          f"{df_fg['date'].min().date()} s/d {df_fg['date'].max().date()}")
    return df_fg


# ============================================================================
# 2. Feature Engineering
# ============================================================================

def engineer_technical_features(df_price: pd.DataFrame) -> pd.DataFrame:
    df_feat = df_price.copy()
    df_feat["daily_return"] = df_feat["close"].pct_change()
    df_feat["MA7"] = df_feat["close"].rolling(7).mean()
    df_feat["MA30"] = df_feat["close"].rolling(30).mean()
    df_feat["MA90"] = df_feat["close"].rolling(90).mean()
    df_feat["Vol_7"] = df_feat["daily_return"].rolling(7).std()
    df_feat["Vol_30"] = df_feat["daily_return"].rolling(30).std()

    delta = df_feat["close"].diff()
    gain = delta.where(delta > 0, 0.0).ewm(com=13, min_periods=14).mean()
    loss = (-delta.where(delta < 0, 0.0)).ewm(com=13, min_periods=14).mean()
    df_feat["RSI14"] = 100 - (100 / (1 + gain / loss.replace(0, np.nan)))

    ema12 = df_feat["close"].ewm(span=12, adjust=False).mean()
    ema26 = df_feat["close"].ewm(span=26, adjust=False).mean()
    df_feat["MACD"] = ema12 - ema26
    df_feat["MACD_Signal"] = df_feat["MACD"].ewm(span=9, adjust=False).mean()
    df_feat["MACD_Histogram"] = df_feat["MACD"] - df_feat["MACD_Signal"]

    sma20 = df_feat["close"].rolling(20).mean()
    std20 = df_feat["close"].rolling(20).std()
    df_feat["BB_width"] = (4 * std20) / sma20

    assert len(config.TECH_FEATURES) == 11, "Harus tepat 11 indikator teknikal sesuai proposal"
    print(f"{len(config.TECH_FEATURES)} indikator teknikal siap: {config.TECH_FEATURES}")
    return df_feat


def add_label(df_feat: pd.DataFrame) -> pd.DataFrame:
    df_feat = df_feat.copy()
    df_feat["next_return"] = df_feat["close"].pct_change().shift(-1)
    df_feat["label"] = (df_feat["next_return"] > 0).astype(int)
    df_feat = df_feat.dropna(subset=config.TECH_FEATURES + ["next_return"]).reset_index(drop=True)

    dist = df_feat["label"].value_counts().sort_index()
    print("Distribusi label:")
    for k, v in dist.items():
        print(f"  {config.LABEL_MAP[k]:7s}: {v} hari ({v / len(df_feat) * 100:.1f}%)")
    return df_feat


def merge_fear_greed(df_feat: pd.DataFrame, df_fg: pd.DataFrame) -> pd.DataFrame:
    # F&G Index di-rescale ke [0, 1] (dibagi 100), TANPA melalui RobustScaler seperti fitur
    # teknikal, supaya skalanya sebanding dengan fitur lain namun tidak diperlakukan sebagai
    # indikator teknikal biasa (revisi BAB III 3.1.4).
    df_feat = pd.merge(df_feat, df_fg, on="date", how="left")
    df_feat["fear_greed_index"] = df_feat["fear_greed_index"].ffill(limit=2).fillna(50)
    df_feat["fear_greed_index_scaled"] = df_feat["fear_greed_index"] / 100.0

    print("Fear & Greed Index terintegrasi.")
    print(df_feat[["date", "fear_greed_index", "fear_greed_index_scaled"]].tail(3))
    return df_feat


# ============================================================================
# 3. Ekstraksi Sentimen Berita via LLM
# ============================================================================

def _anthropic_client():
    from anthropic import Anthropic
    if not config.ANTHROPIC_API_KEY:
        raise RuntimeError(
            "ANTHROPIC_API_KEY tidak diset. Export env var ini sebelum menjalankan "
            "ekstraksi sentimen, atau isi data/sentiment_cache*.csv secara manual "
            "supaya semua tanggal sudah ter-cache (skip API call)."
        )
    return Anthropic(api_key=config.ANTHROPIC_API_KEY)


def _call_sentiment_prompt(client, prompt: str) -> float:
    for attempt in range(3):
        try:
            response = client.messages.create(
                model=config.SENTIMENT_MODEL, max_tokens=5,
                messages=[{"role": "user", "content": prompt}],
            )
            match = re.search(r"-?\d+", response.content[0].text.strip())
            if match:
                return max(-10, min(10, int(match.group(0))))
        except Exception as e:
            print(f"  Attempt {attempt + 1} gagal: {e}")
            time.sleep(2 ** attempt)
    return np.nan


def get_sentiment_score_pemahaman(client, headlines: list) -> float:
    """Prompt 1: pemahaman konteks heading dulu, baru beri skor sentimen umum."""
    if not headlines:
        return 0
    combined = " | ".join(headlines[:5])
    prompt = f"""You are a financial analyst specializing in Bitcoin and cryptocurrency news.

Before scoring, first understand what the headline is actually reporting:
- What specific event, claim, or development does it describe (price movement, regulation,
  adoption, security incident, opinion/analysis, rhetorical question)?
- Is it about Bitcoin directly, a related asset/company, or the broader market?
- Is it stating a fact, asking a question, or expressing an opinion/prediction?

Only after that understanding, assign a sentiment score for Bitcoin from -10 to +10
(-10 = extremely negative, +10 = extremely positive, 0 = neutral/no clear sentiment).

Be careful with:
- Rhetorical or cautionary questions ("X Not a Buy Yet?", "Is X Overhyped?") -- these usually
  signal uncertainty/caution, not strong negativity.
- Headlines about other assets that only mention Bitcoin in passing -- score based on actual
  relevance to Bitcoin, not keyword presence alone.
- Clickbait phrasing that exaggerates a minor event.

Headlines (up to 5 from the same day): {combined}

Respond with ONLY a single integer from -10 to 10. No explanation."""
    return _call_sentiment_prompt(client, prompt)


def get_sentiment_score_detail(client, headlines: list) -> float:
    """Prompt 2: skala kriteria detail per pita skor, fokus nada headline itu sendiri."""
    if not headlines:
        return 0
    combined = " | ".join(headlines[:5])
    prompt = f"""You are a professional financial sentiment analyst specializing in Bitcoin and
cryptocurrency markets, trained to score short news headlines consistently.

Score the overall sentiment conveyed by the following Bitcoin-related headline(s) using this scale:
+7 to +10 (Very positive): all-time high, major ETF approval, large-scale institutional adoption,
    landmark favorable regulation
+3 to +6  (Positive): price increase, adoption news, positive institutional/corporate interest,
    favorable partnership or product launch
+1 to +2  (Slightly positive): mildly encouraging news, cautious optimism, minor positive development
0         (Neutral): purely informational/statistical/technical reporting, no clear directional tone
-1 to -2  (Slightly negative): mild concern, cautionary framing, minor setback
-3 to -6  (Negative): regulatory concern, price decline, negative institutional sentiment,
    security/operational issues
-7 to -10 (Very negative): crash, exchange collapse, fraud, hack, outright ban, major legal action

Score based on the tone and implication of the headline text itself, treating each headline as a
standalone report -- do not infer beyond what is stated.

Headlines (up to 5 from the same day): {combined}

Respond with ONLY a single integer from -10 to 10. No explanation."""
    return _call_sentiment_prompt(client, prompt)


def get_sentiment_score_bullbear_heading(client, headlines: list) -> float:
    """Prompt 3: khusus arah harga (bullish/bearish), bukan nada berita secara umum."""
    if not headlines:
        return 0
    combined = " | ".join(headlines[:5])
    prompt = f"""You are a market analyst focused specifically on Bitcoin PRICE DIRECTION, not
general news tone.

For the headline(s) below, judge whether they imply the Bitcoin market is BULLISH (price likely
to rise) or BEARISH (price likely to fall). This is different from whether the news "sounds nice" --
a headline can sound negative in tone but be neutral for price direction, and vice versa.

Score from -10 (extremely bearish) to +10 (extremely bullish):
+7 to +10 : Strong bullish catalyst (ETF approval, major institutional buy-in, clear breakout signal)
+3 to +6  : Moderately bullish (positive adoption/inflow news, favorable analyst outlook)
+1 to +2  : Mildly bullish lean
0         : No clear price-direction implication (purely informational/technical/unrelated to outlook)
-1 to -2  : Mildly bearish lean
-3 to -6  : Moderately bearish (regulatory pressure, sell-off signals, negative outlook)
-7 to -10 : Strong bearish catalyst (ban with enforcement, exchange collapse, mass liquidation, major hack)

Headlines (up to 5 from the same day): {combined}

Respond with ONLY a single integer from -10 to 10. No explanation."""
    return _call_sentiment_prompt(client, prompt)


def load_or_extract_sentiment_3prompt(df_news, date_range, cache_path=config.SENTIMENT_CACHE_NEW,
                                       delay=0.2, backup_every=100) -> pd.DataFrame:
    if cache_path.exists():
        df_cache = pd.read_csv(cache_path, parse_dates=["date"])
        df_cache["date"] = pd.to_datetime(df_cache["date"]).dt.normalize()
    else:
        df_cache = pd.DataFrame(columns=["date"])

    for col in config.SENTIMENT_COLS_3PROMPT:
        if col not in df_cache.columns:
            df_cache[col] = np.nan

    df_cache = df_cache.drop_duplicates(subset="date").set_index("date")
    target_dates = sorted(set(pd.to_datetime(date_range).normalize()))
    missing_dates = [
        d for d in target_dates
        if d not in df_cache.index or df_cache.loc[d, config.SENTIMENT_COLS_3PROMPT].isna().any()
    ]
    print(f"Total tanggal target: {len(target_dates)} | Perlu digenerate (3 prompt baru): {len(missing_dates)}")

    if missing_dates:
        client = _anthropic_client()
        df_news_missing = df_news[df_news["date"].isin(missing_dates)]
        for i, date in enumerate(tqdm(missing_dates, desc="Generate 3 prompt heading")):
            headlines = df_news_missing[df_news_missing["date"] == date]["title"].head(5).tolist()
            if date not in df_cache.index:
                df_cache.loc[date, :] = np.nan
            df_cache.loc[date, "news_sentiment_pemahaman"] = get_sentiment_score_pemahaman(client, headlines)
            df_cache.loc[date, "news_sentiment_detail"] = get_sentiment_score_detail(client, headlines)
            df_cache.loc[date, "news_sentiment_bullbear"] = get_sentiment_score_bullbear_heading(client, headlines)
            time.sleep(delay)

            if (i + 1) % backup_every == 0:
                df_cache.reset_index().sort_values("date").to_csv(cache_path, index=False)
                print(f"  Auto-backup: {i + 1}/{len(missing_dates)} tanggal")

    df_cache = df_cache.reset_index().sort_values("date").reset_index(drop=True)
    df_cache.to_csv(cache_path, index=False)  # overwrite file YANG SAMA -- tidak pernah dihapus
    result = df_cache[df_cache["date"].isin(target_dates)].copy()
    return result.sort_values("date").reset_index(drop=True)


def merge_sentiment(df_feat: pd.DataFrame, df_news: pd.DataFrame) -> pd.DataFrame:
    df_feat = df_feat.copy()

    date_range_3p = pd.DatetimeIndex(
        df_feat[(df_feat["date"] >= config.CUTOFF_START) & (df_feat["date"] <= config.CUTOFF_END)]["date"]
    )
    daily_sentiment_3prompt = load_or_extract_sentiment_3prompt(df_news=df_news, date_range=date_range_3p)
    df_feat = df_feat.merge(daily_sentiment_3prompt, on="date", how="left")
    for col in config.SENTIMENT_COLS_3PROMPT:
        df_feat[col] = df_feat[col].ffill(limit=2).fillna(0)
    print(df_feat[["date"] + config.SENTIMENT_COLS_3PROMPT].tail())
    print("Sentimen (3-prompt) terintegrasi.")

    return df_feat


# ============================================================================
# 4. Split Dataset, Normalisasi, Mutual Information, Sequence Builder
# ============================================================================

def split_dataset(df_feat: pd.DataFrame):
    df_final = df_feat[
        (df_feat["date"] >= config.CUTOFF_START) & (df_feat["date"] <= config.CUTOFF_END)
    ].reset_index(drop=True)
    n = len(df_final)
    n_train = int(round(n * 0.70))
    n_val_end = int(round(n * 0.85))

    train_df = df_final.iloc[:n_train].copy()
    val_df = df_final.iloc[n_train:n_val_end].copy()
    test_df = df_final.iloc[n_val_end:].copy()

    print("Split Dataset Final:")
    for name, d in [("Training", train_df), ("Validasi", val_df), ("Pengujian", test_df)]:
        print(f"  {name:10s}: {len(d):5d} sampel ({len(d) / n * 100:.1f}%) | "
              f"{d['date'].min().date()} s/d {d['date'].max().date()}")
    return train_df, val_df, test_df


def compute_mi_sentiment_candidates(train_df: pd.DataFrame) -> pd.DataFrame:
    """Diagnostik (Bagian 4.1b): bandingkan MI 3 kandidat kolom sentimen (3-prompt) vs
    label. Hasilnya dipakai select_sentiment_feature() untuk memilih fitur sentimen final
    secara otomatis -- skor lama satu-prompt (news_sentiment) tidak lagi jadi kandidat."""
    mi_rows = []
    for kolom in config.SENTIMENT_COLS_3PROMPT:
        mi = mutual_info_classif(
            train_df[[kolom]], train_df["label"], discrete_features=False, random_state=config.SEED
        )[0]
        mi_rows.append({"Kandidat": kolom, "MI vs Label (train)": mi})

    mi_kandidat_df = pd.DataFrame(mi_rows).sort_values("MI vs Label (train)", ascending=False).reset_index(drop=True)
    print(mi_kandidat_df)
    print(f"\nKandidat MI tertinggi: {mi_kandidat_df.iloc[0]['Kandidat']}")
    return mi_kandidat_df


def select_sentiment_feature(mi_kandidat_df: pd.DataFrame) -> str:
    if config.SENTIMENT_FEATURE_OVERRIDE:
        chosen = config.SENTIMENT_FEATURE_OVERRIDE
        assert chosen in config.SENTIMENT_COLS_3PROMPT, (
            f"SENTIMENT_FEATURE_OVERRIDE '{chosen}' tidak ada di SENTIMENT_COLS_3PROMPT"
        )
        print(f"SENTIMENT_FEATURE dipaksa lewat config.SENTIMENT_FEATURE_OVERRIDE: {chosen}")
        return chosen

    chosen = mi_kandidat_df.iloc[0]["Kandidat"]
    print(f"SENTIMENT_FEATURE terpilih otomatis (MI tertinggi): {chosen}")
    return chosen


def scale_features(train_df, val_df, test_df, sentiment_feature: str):
    # Skor sentimen SENGAJA tidak ikut RobustScaler+clip bersama fitur teknikal (beda dari
    # versi sebelumnya). Diamati: MI kolom ini ~0.014 saat dihitung sendirian dari skor
    # mentah (-10..+10), tapi turun jadi persis 0.0 setelah lewat RobustScaler+clip di
    # dalam matriks 13-fitur -- bukan karena clipping (dicek: 0% nilai ke-clip, IQR-nya
    # sehat), melainkan kemungkinan besar ketidakstabilan estimator MI berbasis kNN
    # (mutual_info_classif) terhadap distribusi yang menumpuk tebal di satu titik (~43%
    # hari bernilai persis 0, hari "netral"). Skalanya sudah punya rentang pasti
    # (-10..+10 dari desain prompt LLM) jadi tidak butuh RobustScaler -- diskalakan
    # linear /10 saja, pola yang sama seperti fear_greed_index_scaled (/100).
    features_to_scale = config.TECH_FEATURES
    all_features_order = features_to_scale + [sentiment_feature, "fear_greed_index_scaled"]

    scaler = RobustScaler()
    scaler.fit(train_df[features_to_scale])

    def build_scaled_matrix(df_split):
        scaled_part = np.clip(scaler.transform(df_split[features_to_scale]), -config.CLIP_VAL, config.CLIP_VAL)
        sentiment_part = np.clip(df_split[[sentiment_feature]].values / 10.0, -1.0, 1.0)
        fg_part = df_split[["fear_greed_index_scaled"]].values
        return np.hstack([scaled_part, sentiment_part, fg_part])

    X_train_all = build_scaled_matrix(train_df)
    X_val_all = build_scaled_matrix(val_df)
    X_test_all = build_scaled_matrix(test_df)

    y_train = train_df["label"].values.astype(int)
    y_val = val_df["label"].values.astype(int)
    y_test = test_df["label"].values.astype(int)

    class_weights = {int(k): len(y_train) / (2 * v) for k, v in pd.Series(y_train).value_counts().items()}
    print(f"NaN check: {np.isnan(X_train_all).any()}")
    print(f"Class weights (train): {class_weights}")

    return {
        "X_train_all": X_train_all, "X_val_all": X_val_all, "X_test_all": X_test_all,
        "y_train": y_train, "y_val": y_val, "y_test": y_test,
        "scaler": scaler, "all_features_order": all_features_order, "class_weights": class_weights,
    }


def compute_mi_scores(X_train_all, y_train, all_features_order) -> pd.DataFrame:
    mi_scores = mutual_info_classif(X_train_all, y_train, discrete_features=False, random_state=config.SEED)
    mi_df = pd.DataFrame({"Fitur": all_features_order, "Mutual Information": mi_scores}) \
        .sort_values("Mutual Information", ascending=False).reset_index(drop=True)
    print(mi_df)
    print(f"MI tertinggi: {mi_df.iloc[0]['Fitur']} ({mi_df.iloc[0]['Mutual Information']:.4f})")
    print(f"MI terendah : {mi_df.iloc[-1]['Fitur']} ({mi_df.iloc[-1]['Mutual Information']:.4f})")
    return mi_df


def get_feat_indices(model_name, all_features_order, model_features):
    feats = model_features[model_name]
    return [all_features_order.index(f) for f in feats]


def create_sequences(X_scaled, y, feat_idx, seq_len=config.SEQ_LEN):
    X_sub = X_scaled[:, feat_idx]
    Xs, ys = [], []
    for i in range(len(X_sub) - seq_len):
        Xs.append(X_sub[i:i + seq_len])
        ys.append(y[i + seq_len])
    return np.array(Xs), np.array(ys)


def build_sequences(scaled: dict, model_features: dict):
    all_features_order = scaled["all_features_order"]
    sequences = {}
    for model_name in ["B", "C", "D", "E", "F"]:
        feat_idx = get_feat_indices(model_name, all_features_order, model_features)
        X_tr, y_tr = create_sequences(scaled["X_train_all"], scaled["y_train"], feat_idx)
        X_vl, y_vl = create_sequences(scaled["X_val_all"], scaled["y_val"], feat_idx)
        X_ts, y_ts = create_sequences(scaled["X_test_all"], scaled["y_test"], feat_idx)
        sequences[model_name] = {"train": (X_tr, y_tr), "val": (X_vl, y_vl), "test": (X_ts, y_ts)}
        print(f"  Model {model_name}: train {X_tr.shape} | val {X_vl.shape} | test {X_ts.shape}")

    feat_idx_A = get_feat_indices("A", all_features_order, model_features)
    X_train_A_seq, y_train_A = create_sequences(scaled["X_train_all"], scaled["y_train"], feat_idx_A)
    X_test_A_seq, y_test_A = create_sequences(scaled["X_test_all"], scaled["y_test"], feat_idx_A)
    X_train_A = X_train_A_seq.reshape(X_train_A_seq.shape[0], -1)
    X_test_A = X_test_A_seq.reshape(X_test_A_seq.shape[0], -1)
    print(f"\nModel A (flatten): train {X_train_A.shape} | test {X_test_A.shape}")

    logreg_data = {"X_train_A": X_train_A, "y_train_A": y_train_A, "X_test_A": X_test_A, "y_test_A": y_test_A}
    return sequences, logreg_data


# ============================================================================
# Orkestrasi & Persistensi Artefak
# ============================================================================

def run(save: bool = True) -> dict:
    df_price = load_price_data()
    df_news = load_news_data()
    df_fg = fetch_fear_greed()

    df_feat = engineer_technical_features(df_price)
    df_feat = add_label(df_feat)
    df_feat = merge_fear_greed(df_feat, df_fg)
    df_feat = merge_sentiment(df_feat, df_news)

    train_df, val_df, test_df = split_dataset(df_feat)
    mi_kandidat_df = compute_mi_sentiment_candidates(train_df)
    sentiment_feature = select_sentiment_feature(mi_kandidat_df)
    model_features = config.build_model_features(sentiment_feature)

    scaled = scale_features(train_df, val_df, test_df, sentiment_feature)
    mi_df = compute_mi_scores(scaled["X_train_all"], scaled["y_train"], scaled["all_features_order"])
    sequences, logreg_data = build_sequences(scaled, model_features)

    artifacts = {
        "sequences": sequences,
        "logreg_data": logreg_data,
        "class_weights": scaled["class_weights"],
        "all_features_order": scaled["all_features_order"],
        "sentiment_feature": sentiment_feature,
        "model_features": model_features,
        "mi_kandidat_df": mi_kandidat_df,
        "mi_df": mi_df,
        "test_df": test_df.reset_index(drop=True),  # dibutuhkan explain.py (nilai fitur asli, belum scaling)
    }

    if save:
        with open(config.ARTIFACT_DIR / "preprocessed.pkl", "wb") as f:
            pickle.dump(artifacts, f)
        with open(config.ARTIFACT_DIR / "scaler.pkl", "wb") as f:
            pickle.dump(scaled["scaler"], f)
        mi_kandidat_df.to_csv(config.ARTIFACT_DIR / "mi_sentiment_candidates.csv", index=False)
        mi_df.to_csv(config.ARTIFACT_DIR / "mi_features.csv", index=False)
        print(f"\nArtefak preprocessing disimpan di {config.ARTIFACT_DIR}")

    return artifacts


if __name__ == "__main__":
    run(save=True)
