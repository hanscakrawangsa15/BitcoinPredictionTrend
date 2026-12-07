"""
Analisis lanjutan (di luar cakupan config/preprocessing/training/evaluasi inti):
  11. Permutation Feature Importance untuk Model F
  13. LLM Explainer Layer -- narasi penjelasan prediksi berbasis top-3 fitur terpenting

Diporting dari notebook. TIDAK termasuk Backtesting Simulation (Bagian 12) -- di luar
permintaan saat ini.

Permutation Importance dipakai sebagai pengganti SHAP: DeepSHAP tidak kompatibel penuh
dengan TensorFlow versi terbaru dan menghasilkan nilai mendekati nol untuk hampir semua
fitur (bug kompatibilitas, bukan temuan valid). Permutation Importance model-agnostic dan
lebih robust untuk arsitektur LSTM.

Butuh: model_F.keras + threshold_optimal (dari train.py), dan sequences/test_df/
model_features (dari preprocessing.py -- versi yang sudah menyimpan `test_df`; jalankan
ulang `python3 preprocessing.py` kalau preprocessed.pkl kamu dibuat sebelum kolom ini
ditambahkan).

Jalankan langsung (`python3 explain.py`) untuk cetak & simpan semuanya ke
`config.ARTIFACT_DIR`.
"""
import pickle
import textwrap
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from tensorflow.keras.models import load_model
from tqdm.auto import tqdm

import config


def load_artifacts():
    with open(config.ARTIFACT_DIR / "preprocessed.pkl", "rb") as f:
        prep = pickle.load(f)
    with open(config.ARTIFACT_DIR / "train_results.pkl", "rb") as f:
        train = pickle.load(f)
    if "test_df" not in prep:
        raise RuntimeError(
            "Artefak preprocessing tidak menyimpan test_df. Jalankan ulang "
            "`python3 preprocessing.py` (versi terbaru) sebelum menjalankan explain.py."
        )
    return prep, train


# ============================================================================
# 11. Permutation Feature Importance (Model F)
# ============================================================================

def f1_with_permuted_feature(X, y, feat_idx, model, threshold, n_repeats=5, seed=config.SEED):
    baseline_prob = model.predict(X, verbose=0)
    baseline_pred = (baseline_prob > threshold).astype(int).flatten()
    baseline_f1 = f1_score(y, baseline_pred, average="weighted", zero_division=0)

    rng = np.random.RandomState(seed)
    drops = []
    for _ in range(n_repeats):
        X_permuted = X.copy()
        perm_order = rng.permutation(X_permuted.shape[0])
        X_permuted[:, :, feat_idx] = X_permuted[perm_order, :, feat_idx]

        y_prob_perm = model.predict(X_permuted, verbose=0)
        y_pred_perm = (y_prob_perm > threshold).astype(int).flatten()
        f1_perm = f1_score(y, y_pred_perm, average="weighted", zero_division=0)
        drops.append(baseline_f1 - f1_perm)

    return baseline_f1, float(np.mean(drops)), float(np.std(drops))


def compute_permutation_importance(model_F, sequences_F, features_F, threshold) -> pd.DataFrame:
    print("--- Permutation Feature Importance untuk Model F ---\n")
    X_ts_F, y_ts_F = sequences_F["test"]
    perm_results = []
    for i, feat in enumerate(tqdm(features_F, desc="Permutation Importance")):
        baseline_f1, mean_drop, std_drop = f1_with_permuted_feature(
            X_ts_F, y_ts_F, i, model_F, threshold, n_repeats=5
        )
        perm_results.append({"Fitur": feat, "Baseline F1": baseline_f1,
                              "Penurunan F1 (Importance)": mean_drop, "Std": std_drop})

    perm_df = pd.DataFrame(perm_results).sort_values("Penurunan F1 (Importance)", ascending=False).reset_index(drop=True)
    print(perm_df)
    print(f"\nFitur paling penting: {perm_df.iloc[0]['Fitur']} "
          f"(penurunan F1={perm_df.iloc[0]['Penurunan F1 (Importance)']:+.4f})")
    print(f"Fitur paling tidak penting: {perm_df.iloc[-1]['Fitur']} "
          f"(penurunan F1={perm_df.iloc[-1]['Penurunan F1 (Importance)']:+.4f})")
    return perm_df


def plot_permutation_importance(perm_df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(perm_df["Fitur"][::-1], perm_df["Penurunan F1 (Importance)"][::-1],
            xerr=perm_df["Std"][::-1], color="#3498db", capsize=3)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Penurunan F1-Weighted saat Fitur Diacak (semakin besar = semakin penting)")
    ax.set_title("Permutation Feature Importance — Model F")
    plt.tight_layout()
    fig.savefig(config.FIGURES_DIR / "permutation_importance.png", dpi=150)
    plt.show()


# ============================================================================
# 13. LLM Explainer Layer
# ============================================================================

def generate_explanation(instance_idx, test_df, model, X_seq, model_features_F,
                          perm_importance_df, threshold, sentiment_feature):
    from anthropic import Anthropic
    if not config.ANTHROPIC_API_KEY:
        raise RuntimeError("ANTHROPIC_API_KEY tidak diset (cek scripts/.env).")
    client = Anthropic(api_key=config.ANTHROPIC_API_KEY)

    X_instance = X_seq[instance_idx:instance_idx + 1]
    prob = float(model.predict(X_instance, verbose=0).flatten()[0])
    pred_label = "NAIK" if prob > threshold else "TURUN"

    row_idx_in_test_df = instance_idx + config.SEQ_LEN
    tanggal = test_df["date"].iloc[row_idx_in_test_df].strftime("%d %B %Y")

    feat_values = {}
    for feat in model_features_F:
        if feat in test_df.columns:
            feat_values[feat] = test_df[feat].iloc[row_idx_in_test_df]

    top3_features = perm_importance_df.head(3)["Fitur"].tolist()
    top3_context = ", ".join(f"{f}={feat_values.get(f, 'N/A'):.4f}" for f in top3_features if f in feat_values)

    prompt = f"""Anda adalah asisten analisis pasar Bitcoin yang menjelaskan hasil model prediksi
kepada pengguna awam dalam Bahasa Indonesia yang jelas dan ringkas (maksimal 4 kalimat).

Data prediksi untuk tanggal {tanggal}:
- Prediksi model: {pred_label} (probabilitas kenaikan: {prob:.1%})
- Tiga fitur paling berpengaruh menurut analisis Permutation Importance: {top3_context}
- Skor sentimen berita hari ini: {feat_values.get(sentiment_feature, 'N/A')} (skala -10 hingga +10)
- Fear & Greed Index hari ini: {feat_values.get('fear_greed_index_scaled', 0) * 100:.0f}/100

Tulis narasi singkat yang menjelaskan MENGAPA model memprediksi {pred_label}, dengan merujuk
pada nilai-nilai fitur di atas secara spesifik. Gunakan bahasa yang mudah dipahami investor
non-teknis. JANGAN memberi saran investasi eksplisit -- fokus pada penjelasan faktual. Sertakan
disclaimer singkat bahwa ini adalah interpretasi model statistik, bukan nasihat keuangan."""

    for attempt in range(3):
        try:
            response = client.messages.create(
                model=config.SENTIMENT_MODEL, max_tokens=300,
                messages=[{"role": "user", "content": prompt}],
            )
            narasi = response.content[0].text.strip()
            return {
                "tanggal": tanggal, "prediksi": pred_label, "probabilitas": prob,
                "top3_fitur": top3_features, "narasi": narasi,
            }
        except Exception as e:
            print(f"  Attempt {attempt + 1} gagal: {type(e).__name__}: {e}")
            time.sleep(2 ** attempt)
    return None


def pick_example_instances(y_pred_F_all: np.ndarray) -> dict:
    """Pilih: 1 contoh diprediksi NAIK, 1 diprediksi TURUN, dan hari terakhir test set."""
    idx_naik = int(np.where(y_pred_F_all == 1)[0][-1])
    idx_turun = int(np.where(y_pred_F_all == 0)[0][-1])
    idx_terakhir = len(y_pred_F_all) - 1
    if idx_terakhir in (idx_naik, idx_turun):
        idx_terakhir = len(y_pred_F_all) - 10  # mundur 10 hari supaya beda instance
    return {"Prediksi NAIK": idx_naik, "Prediksi TURUN": idx_turun, "Hari Terakhir": idx_terakhir}


def run_explainer(test_df, model_F, sequences_F, model_features_F, perm_df, threshold, sentiment_feature):
    X_ts_F, y_ts_F = sequences_F["test"]
    y_prob_F_all = model_F.predict(X_ts_F, verbose=0).flatten()
    y_pred_F_all = (y_prob_F_all > threshold).astype(int)

    contoh_instances = pick_example_instances(y_pred_F_all)
    explainer_outputs = {}
    for label, idx in contoh_instances.items():
        print(f"\n{'=' * 70}\nContoh: {label} (index={idx})\n{'=' * 70}")
        hasil = generate_explanation(
            idx, test_df, model_F, X_ts_F, model_features_F, perm_df, threshold, sentiment_feature
        )
        if hasil:
            explainer_outputs[label] = hasil
            print(f"Tanggal    : {hasil['tanggal']}")
            print(f"Prediksi   : {hasil['prediksi']} (probabilitas={hasil['probabilitas']:.1%})")
            print(f"Top-3 Fitur: {hasil['top3_fitur']}")
            print(f"\nNarasi LLM:\n{textwrap.fill(hasil['narasi'], width=90)}")

    return explainer_outputs, contoh_instances


# ============================================================================
# Evaluasi semi-otomatis narasi (rubrik proposal 3.1.7)
# ============================================================================

FEATURE_NAME_MAP = {
    "MA7": ["ma7", "rata-rata 7 hari", "moving average 7"],
    "daily_return": ["pergerakan harian", "return harian", "perubahan harga harian"],
    "fear_greed_index_scaled": ["fear", "greed", "ketakutan"],
}


def evaluate_narrative_objective(hasil, feat_values, top3_features, sentiment_feature):
    """Akurasi Faktual & Relevansi Fitur dicek otomatis (cari kata kunci/angka di teks).
    Kejelasan Bahasa TETAP manual -- itu murni penilaian subjektif, tidak bisa diprogram."""
    narasi = hasil["narasi"].lower()
    feature_name_map = dict(FEATURE_NAME_MAP)
    feature_name_map.setdefault(sentiment_feature, ["sentimen", "berita"])

    fitur_disebut = 0
    for feat in top3_features:
        keywords = feature_name_map.get(feat, [feat.lower()])
        if any(kw in narasi for kw in keywords):
            fitur_disebut += 1
    skor_relevansi = round((fitur_disebut / len(top3_features)) * 5) if top3_features else 0

    angka_dicek = 0
    angka_benar = 0
    for feat in top3_features:
        if feat in feat_values:
            val = feat_values[feat]
            angka_dicek += 1
            kandidat_format = [f"{val:.0f}", f"{val:.1f}", f"{val:.2f}", f"{val:.3f}"]
            if any(k in hasil["narasi"] for k in kandidat_format):
                angka_benar += 1
    skor_akurasi = round((angka_benar / angka_dicek) * 5) if angka_dicek > 0 else 0

    return skor_relevansi, skor_akurasi


def evaluate_narratives(explainer_outputs, contoh_instances, test_df, model_features_F, sentiment_feature) -> pd.DataFrame:
    print(f"\n{'Contoh':<18}{'Akurasi (auto)':<16}{'Relevansi (auto)':<18}{'Kejelasan (MANUAL)'}")
    rows = []
    for label, hasil in explainer_outputs.items():
        idx = contoh_instances[label]
        row_idx = idx + config.SEQ_LEN
        feat_values_check = {f: test_df[f].iloc[row_idx] for f in model_features_F if f in test_df.columns}
        skor_rel, skor_akur = evaluate_narrative_objective(hasil, feat_values_check, hasil["top3_fitur"], sentiment_feature)
        print(f"{label:<18}{skor_akur:<16}{skor_rel:<18}[isi manual 1-5]")
        rows.append({"Contoh": label, "Prediksi": hasil["prediksi"],
                      "Akurasi Faktual (auto, 1-5)": skor_akur,
                      "Relevansi Fitur (auto, 1-5)": skor_rel,
                      "Kejelasan Bahasa (1-5)": None})
    eval_df = pd.DataFrame(rows)
    print("\nCatatan: 'Kejelasan Bahasa' murni penilaian subjektif -- isi manual berdasarkan "
          "bacaan narasi di atas (sesuai rubrik proposal 3.1.7), tidak bisa diotomatisasi.")
    return eval_df


# ============================================================================
# Orkestrasi
# ============================================================================

def run(save: bool = True) -> dict:
    prep, train = load_artifacts()
    test_df = prep["test_df"]
    sentiment_feature = prep["sentiment_feature"]
    model_features_F = prep["model_features"]["F"]
    sequences_F = prep["sequences"]["F"]
    threshold = train["threshold_optimal"]

    model_F = load_model(config.MODELS_DIR / "model_F.keras")

    perm_df = compute_permutation_importance(model_F, sequences_F, model_features_F, threshold)
    plot_permutation_importance(perm_df)

    explainer_outputs, contoh_instances = run_explainer(
        test_df, model_F, sequences_F, model_features_F, perm_df, threshold, sentiment_feature
    )
    eval_df = evaluate_narratives(explainer_outputs, contoh_instances, test_df, model_features_F, sentiment_feature)

    if save:
        perm_df.to_csv(config.ARTIFACT_DIR / "permutation_importance.csv", index=False)
        with open(config.ARTIFACT_DIR / "explainer_outputs.pkl", "wb") as f:
            pickle.dump({"explainer_outputs": explainer_outputs, "contoh_instances": contoh_instances}, f)
        eval_df.to_csv(config.ARTIFACT_DIR / "explainer_rubric_auto.csv", index=False)
        print(f"\nHasil disimpan di {config.ARTIFACT_DIR}")

    return {"perm_df": perm_df, "explainer_outputs": explainer_outputs, "eval_df": eval_df}


if __name__ == "__main__":
    run(save=True)
