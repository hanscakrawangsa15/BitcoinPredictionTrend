"""
Evaluasi model untuk pipeline prediksi tren Bitcoin.

Diporting dari notebook, Bagian 6b, 8, 9, 9b, 9c:
  6b. Diagnostik Model C (kurva training, distribusi probabilitas)
  8.  Ringkasan Ablation Study (tabel, bar chart F1, learning curves, confusion matrix)
  9.  Uji Signifikansi Statistik — McNemar's Test (seed tunggal)
  9b. Validasi Multi-Seed — bar chart mean +/- std
  9c. Wilcoxon Signed-Rank Test (pelengkap McNemar, berpasangan per seed)

TIDAK termasuk (di luar cakupan preprocessing/training/evaluasi inti):
Permutation Feature Importance, Backtesting Simulation, LLM Explainer Layer
(Bagian 11-13 notebook asli) -- itu analisis lanjutan terpisah.

Butuh hasil dari `train.py` (`config.ARTIFACT_DIR/train_results.pkl`).
Jalankan langsung (`python3 evaluate.py`) untuk cetak semua tabel/uji statistik
dan simpan seluruh figure ke `config.FIGURES_DIR`.
"""
import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import classification_report, confusion_matrix
from statsmodels.stats.contingency_tables import mcnemar

import config


def load_results() -> dict:
    with open(config.ARTIFACT_DIR / "train_results.pkl", "rb") as f:
        return pickle.load(f)


# ============================================================================
# 6b. Diagnostik Model C
# ============================================================================

def plot_training_curves_C(histories: dict):
    hist_C = histories["C"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].plot(hist_C["accuracy"], label="Train", color="#2a78d6")
    axes[0].plot(hist_C["val_accuracy"], label="Validation", color="#eb6834")
    axes[0].set_title("Model C — Akurasi per Epoch"); axes[0].set_xlabel("Epoch"); axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(hist_C["loss"], label="Train", color="#2a78d6")
    axes[1].plot(hist_C["val_loss"], label="Validation", color="#eb6834")
    axes[1].set_title("Model C — Loss per Epoch"); axes[1].set_xlabel("Epoch"); axes[1].legend()
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(config.FIGURES_DIR / "model_C_training_curves.png", dpi=150)
    plt.show()

    n_epochs_used = len(hist_C["loss"])
    print(f"Epoch terpakai: {n_epochs_used} dari maksimum {config.EPOCHS} (patience={config.PATIENCE})")


def plot_probability_distribution_C(results: dict):
    y_prob_C = results["C"]["y_prob"]
    y_ts_C = results["C"]["y_true"]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(y_prob_C[y_ts_C == 0], bins=30, alpha=0.6, label="Aktual TURUN", color="#e74c3c")
    ax.hist(y_prob_C[y_ts_C == 1], bins=30, alpha=0.6, label="Aktual NAIK", color="#2ecc71")
    ax.axvline(0.5, color="black", linestyle="--", label="Threshold 0.5")
    ax.set_xlabel("Probabilitas Prediksi (P=NAIK)"); ax.set_ylabel("Jumlah Hari")
    ax.set_title("Model C — Distribusi Probabilitas Prediksi vs Label Aktual")
    ax.legend(); plt.tight_layout()
    fig.savefig(config.FIGURES_DIR / "model_C_probability_distribution.png", dpi=150)
    plt.show()

    gap = y_prob_C[y_ts_C == 1].mean() - y_prob_C[y_ts_C == 0].mean()
    print(f"Selisih rata-rata probabilitas NAIK vs TURUN: {gap:+.3f}")


# ============================================================================
# Tahap 1: LogReg vs LSTM independen (A vs C)
# ============================================================================

def compare_stage1(results: dict) -> pd.DataFrame:
    compare_df = pd.DataFrame([
        {"Model": "A - Logistic Regression", "Accuracy": results["A"]["accuracy"],
         "F1-Weighted": results["A"]["f1_weighted"]},
        {"Model": "C - LSTM", "Accuracy": results["C"]["accuracy"],
         "F1-Weighted": results["C"]["f1_weighted"]},
    ])
    print(compare_df)

    gap_arsitektur_pp = (results["C"]["f1_weighted"] - results["A"]["f1_weighted"]) * 100
    print(f"\nSelisih F1 murni karena arsitektur (C - A), seed tunggal: {gap_arsitektur_pp:+.2f} poin persentase")

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(compare_df["Model"], compare_df["F1-Weighted"], color=["#e74c3c", "#3498db"])
    ax.set_ylabel("F1-Weighted"); ax.set_title("Tahap 1 — LR Independen vs LSTM Independen (seed tunggal)")
    plt.xticks(rotation=10); plt.tight_layout()
    fig.savefig(config.FIGURES_DIR / "stage1_lr_vs_lstm.png", dpi=150)
    plt.show()
    return compare_df


# ============================================================================
# 8. Ringkasan Ablation Study
# ============================================================================

def build_ablation_summary(results: dict) -> pd.DataFrame:
    ablation_rows = []
    for m in ["A", "B", "C", "D", "E", "F"]:
        r = results[m]
        ablation_rows.append({
            "Model": m, "Deskripsi": r["model_name"], "N Fitur": r["n_features"],
            "Accuracy": round(r["accuracy"], 4), "Precision": round(r["precision"], 4),
            "Recall": round(r["recall"], 4), "F1-Weighted": round(r["f1_weighted"], 4),
        })
    ablation_df = pd.DataFrame(ablation_rows)
    print(ablation_df)
    ablation_df.to_csv(config.RESULTS_PATH, index=False)

    f1_C = ablation_df.loc[ablation_df["Model"] == "C", "F1-Weighted"].values[0]
    f1_F = ablation_df.loc[ablation_df["Model"] == "F", "F1-Weighted"].values[0]
    gap_pp = (f1_F - f1_C) * 100
    print(f"\nGap F1 (F - C), seed tunggal: {gap_pp:+.2f} poin persentase (target proposal: >= +5.0 pp)")
    return ablation_df


def plot_ablation_bar(ablation_df: pd.DataFrame):
    f1_C = ablation_df.loc[ablation_df["Model"] == "C", "F1-Weighted"].values[0]
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = ["#e74c3c", "#e67e22", "#3498db", "#2ecc71", "#9b59b6", "#1abc9c"]
    bars = ax.bar(ablation_df["Model"], ablation_df["F1-Weighted"], color=colors)
    ax.axhline(f1_C, color="gray", linestyle="--", linewidth=1, label=f"F1 Model C = {f1_C:.3f}")
    for b, v in zip(bars, ablation_df["F1-Weighted"]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)
    ax.set_ylabel("F1-Weighted"); ax.set_title("Ablation Study (Seed Tunggal) — F1-Weighted per Model")
    ax.legend(); plt.tight_layout()
    fig.savefig(config.FIGURES_DIR / "ablation_f1_chart.png", dpi=150)
    plt.show()


def plot_learning_curves_all(histories: dict, results: dict):
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes = axes.flatten()
    for idx, (m, hist) in enumerate(histories.items()):
        ax = axes[idx]
        ax.plot(hist["loss"], label="Train Loss")
        ax.plot(hist["val_loss"], label="Val Loss")
        ax.set_title(f"Model {m} — F1={results[m]['f1_weighted']:.3f}", fontsize=9)
        ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    for idx in range(len(histories), len(axes)):
        axes[idx].set_visible(False)
    plt.suptitle("Learning Curves (Seed Tunggal) — Model B sampai F", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(config.FIGURES_DIR / "learning_curves.png", dpi=150)
    plt.show()


def plot_confusion_matrices(results: dict):
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes = axes.flatten()

    for idx, m in enumerate(["A", "B", "C", "D", "E", "F"]):
        cm = confusion_matrix(results[m]["y_true"], results[m]["y_pred"])
        ax = axes[idx]
        ax.imshow(cm, cmap="Blues")
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                color = "white" if cm[i, j] > cm.max() / 2 else "black"
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color=color, fontsize=13, fontweight="bold")
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["TURUN", "NAIK"]); ax.set_yticklabels(["TURUN", "NAIK"])
        ax.set_xlabel("Prediksi"); ax.set_ylabel("Aktual")
        ax.set_title(f"Model {m} — F1={results[m]['f1_weighted']:.3f}", fontsize=11)

    plt.suptitle("Confusion Matrix — Model A sampai F", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(config.FIGURES_DIR / "confusion_matrices.png", dpi=150)
    plt.show()

    print("\nRingkasan Arah Kecenderungan Prediksi per Model:")
    for m in ["A", "B", "C", "D", "E", "F"]:
        cm = confusion_matrix(results[m]["y_true"], results[m]["y_pred"])
        recall_turun = cm[0, 0] / cm[0].sum()
        recall_naik = cm[1, 1] / cm[1].sum()
        if recall_turun > 0.7 and recall_naik < 0.3:
            arah = "condong TURUN"
        elif recall_naik > 0.7 and recall_turun < 0.3:
            arah = "condong NAIK"
        else:
            arah = "relatif seimbang"
        print(f"  Model {m}: Recall TURUN={recall_turun:.3f}, Recall NAIK={recall_naik:.3f} -> {arah}")


# ============================================================================
# 9. McNemar's Test (seed tunggal)
# ============================================================================

def run_mcnemar(name1, y_true1, y_pred1, name2, y_true2, y_pred2):
    n = min(len(y_true1), len(y_true2))
    y_true1, y_pred1 = y_true1[-n:], y_pred1[-n:]
    y_true2, y_pred2 = y_true2[-n:], y_pred2[-n:]
    assert np.array_equal(y_true1, y_true2), "y_true dua model tidak sinkron -- cek alignment sequence!"

    c1 = (y_pred1 == y_true1)
    c2 = (y_pred2 == y_true2)
    n10 = np.sum(c1 & ~c2)
    n01 = np.sum(~c1 & c2)
    n11 = np.sum(c1 & c2)
    n00 = np.sum(~c1 & ~c2)
    table = [[n11, n10], [n01, n00]]
    res = mcnemar(table, exact=True)
    sig = "SIGNIFIKAN" if res.pvalue < 0.05 else "tidak signifikan"
    print(f"{name1} vs {name2}: p-value={res.pvalue:.4f} ({sig}) "
          f"| hanya {name1} benar={n10}, hanya {name2} benar={n01}")
    return res.pvalue


def run_mcnemar_suite(results: dict) -> dict:
    pairs = [("A", "C"), ("B", "C"), ("C", "D"), ("C", "E"), ("D", "E"), ("F", "D"), ("F", "E"), ("C", "F")]
    mcnemar_results = {}
    for m1, m2 in pairs:
        p = run_mcnemar(m1, results[m1]["y_true"], results[m1]["y_pred"],
                         m2, results[m2]["y_true"], results[m2]["y_pred"])
        mcnemar_results[f"{m1} vs {m2}"] = p
    return mcnemar_results


# ============================================================================
# 9b. Validasi Multi-Seed
# ============================================================================

def plot_multiseed(multiseed_results: dict) -> pd.DataFrame:
    multiseed_df = pd.DataFrame([
        {"Model": m, "F1 Mean": np.mean(v), "F1 Std": np.std(v)}
        for m, v in multiseed_results.items()
    ])
    print(multiseed_df)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(multiseed_df["Model"], multiseed_df["F1 Mean"], yerr=multiseed_df["F1 Std"],
           capsize=6, color=["#e67e22", "#3498db", "#2ecc71", "#9b59b6", "#1abc9c"])
    ax.set_ylabel("F1-Weighted (mean ± std, 5 seed)")
    ax.set_title("Validasi Multi-Seed — Model B–F (Hasil Utama)")
    plt.tight_layout()
    fig.savefig(config.FIGURES_DIR / "multiseed_f1.png", dpi=150)
    plt.show()
    return multiseed_df


# ============================================================================
# 9c. Wilcoxon Signed-Rank Test
# ============================================================================

def run_wilcoxon_suite(multiseed_results: dict) -> dict:
    print("Wilcoxon Signed-Rank Test (berpasangan per seed, pelengkap McNemar's Test):\n")
    wilcoxon_pairs = [("C", "D"), ("C", "E"), ("C", "F"), ("D", "E"), ("F", "D"), ("F", "E")]
    wilcoxon_results = {}
    for m1, m2 in wilcoxon_pairs:
        scores1 = np.array(multiseed_results[m1])
        scores2 = np.array(multiseed_results[m2])
        try:
            stat, p = wilcoxon(scores1, scores2)
            sig = "SIGNIFIKAN" if p < 0.05 else "tidak signifikan"
            print(f"{m1} vs {m2}: statistic={stat:.4f}, p-value={p:.4f} ({sig}) "
                  f"| mean {m1}={scores1.mean():.4f}, mean {m2}={scores2.mean():.4f}")
            wilcoxon_results[f"{m1} vs {m2}"] = p
        except ValueError as e:
            print(f"{m1} vs {m2}: tidak dapat dihitung ({e})")

    print("\nCatatan keterbatasan: dengan hanya 5 seed, power statistik Wilcoxon rendah.")
    return wilcoxon_results


# ============================================================================
# Orkestrasi
# ============================================================================

def run() -> dict:
    data = load_results()
    results = data["results"]
    histories = data["histories"]
    multiseed_results = data["multiseed_results"]

    plot_training_curves_C(histories)
    plot_probability_distribution_C(results)

    compare_stage1(results)

    ablation_df = build_ablation_summary(results)
    plot_ablation_bar(ablation_df)
    plot_learning_curves_all(histories, results)
    plot_confusion_matrices(results)

    mcnemar_results = run_mcnemar_suite(results)
    multiseed_df = plot_multiseed(multiseed_results)
    wilcoxon_results = run_wilcoxon_suite(multiseed_results)

    return {
        "ablation_df": ablation_df,
        "multiseed_df": multiseed_df,
        "mcnemar_results": mcnemar_results,
        "wilcoxon_results": wilcoxon_results,
    }


if __name__ == "__main__":
    run()
