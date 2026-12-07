"""
Training model untuk pipeline prediksi tren Bitcoin.

Diporting dari notebook, Bagian 5-7 & 9b:
  5. Perancangan Model & Fungsi Training Bersama (LogReg + LSTM biner)
  5b/6. Tahap 1 — LSTM Independen (Model C) vs Logistic Regression (Model A)
  6b. Threshold optimal (ROC / Youden's J) dari validation set Model C
  7. Tahap 2 — Model B, D, E, F (fitur tambahan: sentimen, Fear & Greed)
  9b. Validasi Multi-Seed (5 seed) untuk Model B-F

Butuh artefak dari `preprocessing.py` (`config.ARTIFACT_DIR/preprocessed.pkl`).
Jalankan langsung (`python3 train.py`) untuk melatih seluruh model A-F satu
seed + validasi multi-seed, lalu simpan model & hasil ke `config.ARTIFACT_DIR`
supaya `evaluate.py` bisa dijalankan terpisah tanpa training ulang.
"""
import pickle

import numpy as np
import tensorflow as tf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, f1_score,
                              precision_score, recall_score, roc_curve)
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import LSTM, BatchNormalization, Dense, Dropout
from tensorflow.keras.models import Sequential
from tensorflow.keras.regularizers import l2

import config


def build_logistic_regression():
    return LogisticRegression(solver="lbfgs", max_iter=1000,
                               class_weight="balanced", random_state=config.SEED)


def build_lstm_binary(n_features: int):
    model = Sequential([
        LSTM(config.UNITS, return_sequences=True, input_shape=(config.SEQ_LEN, n_features),
             kernel_regularizer=l2(config.L2_REG)),
        BatchNormalization(),
        Dropout(config.DROPOUT),
        LSTM(config.UNITS, return_sequences=False, kernel_regularizer=l2(config.L2_REG)),
        BatchNormalization(),
        Dropout(config.DROPOUT),
        Dense(32, activation="relu"),
        Dense(1, activation="sigmoid"),
    ], name=f"LSTM_bin_{n_features}feat")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=config.LR, clipnorm=1.0),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def make_early_stop():
    return EarlyStopping(monitor="val_loss", patience=config.PATIENCE,
                          restore_best_weights=True, min_delta=0.0005, verbose=0)


def train_lstm_model(model_name, desc, sequences, class_weights, results, histories,
                      threshold=0.5, seed=config.SEED):
    tf.random.set_seed(seed)
    np.random.seed(seed)
    print("=" * 60, f"\nTraining Model {model_name} - {desc} (seed={seed})\n" + "=" * 60)
    X_tr, y_tr = sequences[model_name]["train"]
    X_vl, y_vl = sequences[model_name]["val"]
    X_ts, y_ts = sequences[model_name]["test"]

    model = build_lstm_binary(X_tr.shape[2])
    history = model.fit(X_tr, y_tr, validation_data=(X_vl, y_vl),
                         epochs=config.EPOCHS, batch_size=config.BATCH_SIZE,
                         class_weight=class_weights,
                         callbacks=[make_early_stop()], verbose=0)

    y_prob = model.predict(X_ts, verbose=0).flatten()
    y_pred = (y_prob > threshold).astype(int)

    histories[model_name] = history.history
    results[model_name] = {
        "model_name": desc, "n_features": X_tr.shape[2],
        "y_true": y_ts, "y_pred": y_pred, "y_prob": y_prob, "model_obj": model,
        "accuracy": accuracy_score(y_ts, y_pred),
        "precision": precision_score(y_ts, y_pred, zero_division=0),
        "recall": recall_score(y_ts, y_pred, zero_division=0),
        "f1_weighted": f1_score(y_ts, y_pred, average="weighted", zero_division=0),
    }
    print(f"Model {model_name} | F1-weighted: {results[model_name]['f1_weighted']:.4f} "
          f"| epochs terpakai: {len(history.history['loss'])}")
    print(classification_report(y_ts, y_pred, target_names=["TURUN", "NAIK"], zero_division=0))
    return results[model_name]


def train_logreg_model(logreg_data, results):
    print("=" * 60, "\nTraining Model A - Logistic Regression (Baseline)\n" + "=" * 60)
    model_A = build_logistic_regression()
    model_A.fit(logreg_data["X_train_A"], logreg_data["y_train_A"])
    y_pred_A = model_A.predict(logreg_data["X_test_A"])
    y_test_A = logreg_data["y_test_A"]
    results["A"] = {
        "model_name": "Logistic Regression", "n_features": logreg_data["X_train_A"].shape[1],
        "y_true": y_test_A, "y_pred": y_pred_A, "y_prob": None, "model_obj": model_A,
        "accuracy": accuracy_score(y_test_A, y_pred_A),
        "precision": precision_score(y_test_A, y_pred_A, zero_division=0),
        "recall": recall_score(y_test_A, y_pred_A, zero_division=0),
        "f1_weighted": f1_score(y_test_A, y_pred_A, average="weighted", zero_division=0),
    }
    print(f"Model A | F1-weighted: {results['A']['f1_weighted']:.4f}")
    print(classification_report(y_test_A, y_pred_A, target_names=["TURUN", "NAIK"], zero_division=0))
    return results["A"]


def compute_threshold_optimal(results, sequences):
    """Youden's J dari validation set Model C -- threshold ini dipakai seragam
    untuk seluruh model LSTM (B-F), bukan 0.5 default."""
    model_C = results["C"]["model_obj"]
    X_vl_C, y_vl_C = sequences["C"]["val"]
    y_prob_val_C = model_C.predict(X_vl_C, verbose=0).flatten()

    fpr, tpr, thresholds_roc = roc_curve(y_vl_C, y_prob_val_C)
    youden_j = tpr - fpr
    threshold_optimal = float(thresholds_roc[np.argmax(youden_j)])
    print(f"Threshold optimal (Youden's J, dari validation set): {threshold_optimal:.4f}")
    return threshold_optimal


def apply_threshold(results, model_name, threshold):
    y_true = results[model_name]["y_true"]
    y_prob = results[model_name]["y_prob"]
    y_pred = (y_prob > threshold).astype(int)
    f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    print(classification_report(y_true, y_pred, target_names=["TURUN", "NAIK"], zero_division=0))
    print(f"F1-weighted (threshold optimal): {f1:.4f} (threshold 0.5: {results[model_name]['f1_weighted']:.4f})")
    results[model_name]["y_pred"] = y_pred
    results[model_name]["accuracy"] = accuracy_score(y_true, y_pred)
    results[model_name]["precision"] = precision_score(y_true, y_pred, zero_division=0)
    results[model_name]["recall"] = recall_score(y_true, y_pred, zero_division=0)
    results[model_name]["f1_weighted"] = f1
    return results[model_name]


def train_lstm_once(model_name, seed, sequences, class_weights, threshold):
    tf.random.set_seed(seed)
    np.random.seed(seed)
    X_tr, y_tr = sequences[model_name]["train"]
    X_vl, y_vl = sequences[model_name]["val"]
    X_ts, y_ts = sequences[model_name]["test"]

    model = build_lstm_binary(X_tr.shape[2])
    model.fit(X_tr, y_tr, validation_data=(X_vl, y_vl),
              epochs=config.EPOCHS, batch_size=config.BATCH_SIZE,
              class_weight=class_weights, callbacks=[make_early_stop()], verbose=0)
    y_prob = model.predict(X_ts, verbose=0).flatten()
    y_pred = (y_prob > threshold).astype(int)
    return f1_score(y_ts, y_pred, average="weighted", zero_division=0)


def run_multiseed(sequences, class_weights, threshold, multiseed_results, on_model_done=None):
    for model_name in ["B", "C", "D", "E", "F"]:
        f1_list = [
            train_lstm_once(model_name, s, sequences, class_weights, threshold)
            for s in config.MULTISEED_LIST
        ]
        multiseed_results[model_name] = f1_list
        print(f"Model {model_name} | F1 per seed: {[f'{v:.4f}' for v in f1_list]} "
              f"| mean={np.mean(f1_list):.4f} +/- std={np.std(f1_list):.4f}")
        if on_model_done:
            on_model_done()

    tf.random.set_seed(config.SEED)
    np.random.seed(config.SEED)
    return multiseed_results


def _model_desc(model_name, sentiment_feature):
    return {
        "A": "Logistic Regression (Baseline)",
        "B": "LSTM + Daily Return Only",
        "C": "LSTM + 11 Indikator Teknikal",
        "D": f"LSTM + Teknikal + News Sentiment ({sentiment_feature})",
        "E": "LSTM + Teknikal + Fear/Greed",
        "F": f"LSTM + Teknikal + Sentiment ({sentiment_feature}) + Fear/Greed",
    }[model_name]


def _save_checkpoint(results, histories, multiseed_results, threshold_optimal, sentiment_feature):
    for m, r in results.items():
        model_obj = r["model_obj"]
        if hasattr(model_obj, "save"):
            model_obj.save(config.MODELS_DIR / f"model_{m}.keras")
        else:
            with open(config.MODELS_DIR / f"model_{m}.pkl", "wb") as f:
                pickle.dump(model_obj, f)

    results_meta = {
        m: {k: v for k, v in r.items() if k != "model_obj"}
        for m, r in results.items()
    }
    with open(config.ARTIFACT_DIR / "train_results.pkl", "wb") as f:
        pickle.dump({
            "results": results_meta,
            "histories": histories,
            "multiseed_results": multiseed_results,
            "threshold_optimal": threshold_optimal,
            "sentiment_feature": sentiment_feature,
        }, f)
    print(f"  [checkpoint disimpan -> {config.ARTIFACT_DIR}]")


def run(save: bool = True) -> dict:
    with open(config.ARTIFACT_DIR / "preprocessed.pkl", "rb") as f:
        artifacts = pickle.load(f)
    sequences = artifacts["sequences"]
    logreg_data = artifacts["logreg_data"]
    class_weights = artifacts["class_weights"]
    sentiment_feature = artifacts["sentiment_feature"]

    results, histories, multiseed_results = {}, {}, {}
    threshold_optimal = 0.5

    def checkpoint():
        if save:
            _save_checkpoint(results, histories, multiseed_results, threshold_optimal, sentiment_feature)

    # Tahap 1: LogReg independen vs LSTM independen (Model C, 11 fitur teknikal)
    train_logreg_model(logreg_data, results)
    checkpoint()
    train_lstm_model("C", _model_desc("C", sentiment_feature), sequences, class_weights, results, histories)
    checkpoint()

    # Threshold optimal dari validation set Model C, dipakai untuk semua model LSTM
    threshold_optimal = compute_threshold_optimal(results, sequences)
    apply_threshold(results, "C", threshold_optimal)
    checkpoint()

    # Tahap 2: Model B, D, E, F (fitur tambahan sentimen & Fear/Greed)
    for m in ["B", "D", "E", "F"]:
        train_lstm_model(m, _model_desc(m, sentiment_feature), sequences, class_weights, results, histories,
                          threshold=threshold_optimal)
        checkpoint()

    # Validasi multi-seed (hasil utama untuk pelaporan performa, Bagian 9b) -- checkpoint
    # setelah tiap model selesai 5 seed-nya, bukan cuma di akhir semuanya.
    run_multiseed(sequences, class_weights, threshold_optimal, multiseed_results, on_model_done=checkpoint)

    if save:
        print(f"\nModel & hasil training final tersimpan di {config.ARTIFACT_DIR}")

    return {
        "results": results, "histories": histories,
        "multiseed_results": multiseed_results, "threshold_optimal": threshold_optimal,
    }


if __name__ == "__main__":
    run(save=True)
