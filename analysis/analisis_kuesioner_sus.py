"""Analisis kuesioner usabilitas: skor SUS dan skor pemahaman objektif.

Menghitung ulang skor SUS dari 10 butir (rumus baku), skor pemahaman dari kunci jawaban, statistik ringkas
(rata-rata, SD, median, CI95, uji t terhadap acuan), tabel per pernyataan, dan gambar dua panel
(a) skor SUS per responden dan (b) sebaran skor pemahaman.

Pemakaian:
    python analisis_kuesioner_sus.py
    python analisis_kuesioner_sus.py --csv "feedback_flat_rows (1).csv" --keluar hasil_sus
Di Colab / Jupyter, salin isi berkas ini ke satu sel dan ubah CSV_PATH.

Berkas data memuat nama dan jawaban terbuka; skrip ini TIDAK mencetak nama maupun teks bebas.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")                      # tanpa layar bila dijalankan sebagai skrip
import matplotlib.pyplot as plt

# ------------------------------------------------------------------ konfigurasi
CSV_PATH = "feedback_flat_rows.csv"             # data mentah memuat nama responden dan tidak ikut repositori
ACUAN_SUS = 68                                 # rata-rata acuan SUS (Sauro, 2011)
PELUANG_ACAK = 2                               # 6 pernyataan x peluang 1/3 (benar, salah, tidak tahu)

SUS_ITEM = [                                   # urutan butir 1..10 (ganjil = positif, genap = negatif)
    "sus_sering_pakai", "sus_terlalu_rumit", "sus_mudah_digunakan", "sus_butuh_bantuan_teknis",
    "sus_fungsi_terintegrasi", "sus_tidak_konsisten", "sus_cepat_dipelajari", "sus_merepotkan",
    "sus_percaya_diri", "sus_banyak_dipelajari",
]
KUNCI = {                                      # jawaban yang benar untuk tiap pernyataan pemahaman
    "paham_prediksi_angka_harga": "salah",
    "paham_probabilitas_60_persen": "salah",
    "paham_lebih_akurat_dari_acak": "salah",
    "paham_naik_di_bawah_50": "benar",
    "paham_batang_hijau_sebab": "salah",
    "paham_keyakinan_tinggi_akurat": "salah",
}
PENJELASAN = ["penjelasan_paham_cara_kerja", "penjelasan_memuaskan", "penjelasan_detail_cukup", "penjelasan_lengkap",
              "penjelasan_cara_pakai", "penjelasan_berguna", "penjelasan_tunjukkan_akurasi", "penjelasan_kapan_percaya"]
SIKAP = ["percaya_probabilitas", "akan_ikuti_prediksi", "tahu_batas_keandalan", "lebih_berhati_hati"]


def hitung_sus(df: pd.DataFrame) -> np.ndarray:
    """Skor SUS 0-100: butir ganjil (s-1), butir genap (5-s), jumlah dikali 2,5."""
    x = df[SUS_ITEM].to_numpy(dtype=float)
    ganjil = x[:, 0::2] - 1
    genap = 5 - x[:, 1::2]
    return (ganjil.sum(axis=1) + genap.sum(axis=1)) * 2.5


def ringkas(x: np.ndarray, acuan: float):
    n, m, sd = len(x), float(np.mean(x)), float(np.std(x, ddof=1))
    t = stats.t.ppf(0.975, n - 1)
    se = sd / np.sqrt(n)
    return n, m, sd, float(np.median(x)), float(x.min()), float(x.max()), (m - t * se, m + t * se), stats.ttest_1samp(x, acuan).pvalue


def main(csv_path: str, keluar: str) -> None:
    d = pd.read_csv(csv_path)
    if "setuju_ikut" in d.columns:
        d = d[d["setuju_ikut"].astype(str).str.lower() == "ya"].reset_index(drop=True)

    # ---------------------------------------------------------------- SUS
    sus = hitung_sus(d)
    if "skor_sus" in d.columns:
        print(f"Selisih maks terhadap skor_sus di database: {np.abs(sus - d['skor_sus'].to_numpy(float)).max()}")
    n, m, sd, med, lo, hi, ci, p = ringkas(sus, ACUAN_SUS)
    print(f"SUS: n={n} | rata-rata {m:.1f} | SD {sd:.1f} | median {med:.1f} | min-maks {lo:.1f}-{hi:.1f}")
    print(f"CI95 [{ci[0]:.1f}; {ci[1]:.1f}] | uji-t satu sampel terhadap {ACUAN_SUS}: p = {p:.3f}")
    print(f"Responden dengan skor >= {ACUAN_SUS}: {(sus >= ACUAN_SUS).sum()} dari {n} ({(sus >= ACUAN_SUS).mean() * 100:.1f}%)")
    print(f"Interpretasi: CI {'memuat' if ci[0] <= ACUAN_SUS <= ci[1] else 'TIDAK memuat'} acuan {ACUAN_SUS} "
          f"-> {'tidak dapat dibedakan dari rata-rata acuan' if ci[0] <= ACUAN_SUS <= ci[1] else 'berbeda dari acuan'}")

    # ---------------------------------------------------------------- pemahaman
    benar = pd.DataFrame({k: (d[k] == v).astype(int) for k, v in KUNCI.items()})
    skor = benar.sum(axis=1).to_numpy()
    if "skor_pemahaman" in d.columns:
        print(f"Selisih maks terhadap skor_pemahaman di database: {np.abs(skor - d['skor_pemahaman'].to_numpy(float)).max():.0f}")
    print(f"Pemahaman: rata-rata {skor.mean():.2f} dari 6 | SD {skor.std(ddof=1):.2f} | median {np.median(skor):.0f} | "
          f"semua benar: {(skor == 6).sum()} dari {len(skor)} | benar <= 2: {(skor <= 2).sum()} dari {len(skor)}")
    print(f"Uji-t satu sampel terhadap tebakan acak ({PELUANG_ACAK} dari 6): p = {stats.ttest_1samp(skor, PELUANG_ACAK).pvalue:.3f}")
    tabel = pd.DataFrame({
        "pernyataan": list(KUNCI),
        "kunci": list(KUNCI.values()),
        "benar_n": benar.sum().to_numpy(),
        "benar_%": (benar.mean() * 100).round(1).to_numpy(),
        "tidak_tahu_%": [round((d[k] == "tidak_tahu").mean() * 100, 1) for k in KUNCI],
    })
    print(tabel.to_string(index=False))

    # ---------------------------------------------------------------- karakteristik dan penilaian subjektif (agregat)
    print("\nKarakteristik responden (jumlah):")
    for kol in ["pengalaman_kripto", "pakai_indikator_teknikal", "akses_lewat"]:
        if kol in d.columns:
            print(f"  {kol}: {d[kol].value_counts().to_dict()}")
    if "familiar_ml" in d.columns:
        print(f"  familiar_ml: rata-rata {d['familiar_ml'].mean():.2f} dari 5")
    if "lihat_panel_penjelasan" in d.columns:
        buka = d[d["lihat_panel_penjelasan"].astype(str).str.lower() == "ya"]
        print(f"\nPenilaian panel penjelasan (skala 1-5; n = {len(buka)} responden yang membuka panel):")
        for kol in PENJELASAN:
            print(f"  {kol:32s} {buka[kol].mean():.2f}")
    print("\nSikap terhadap prediksi (skala 1-5; n = %d):" % len(d))
    for kol in SIKAP:
        print(f"  {kol:32s} {d[kol].mean():.2f}")

    # ---------------------------------------------------------------- gambar
    urut = np.sort(sus)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.4))
    a.bar(range(1, n + 1), urut, color="#3b6fb0")
    a.axhline(ACUAN_SUS, color="#c8693a", ls="--", lw=1.4, label=f"Acuan {ACUAN_SUS}")
    a.axhline(m, color="#444444", ls=":", lw=1.4, label=f"Rata-rata {m:.1f}")
    a.set(xlabel="Responden (diurutkan)", ylabel="Skor SUS (0-100)", ylim=(0, 105), xticks=range(1, n + 1))
    a.set_title("(a) Skor SUS per responden", fontsize=11)
    a.legend(loc="upper left", fontsize=9)
    a.tick_params(axis="x", labelsize=7)

    hitung = np.bincount(skor, minlength=7)
    b.bar(range(7), hitung, color="#d6a13a")
    b.axvline(PELUANG_ACAK, color="#888888", ls=":", lw=1.2, label=f"Tebakan acak ({PELUANG_ACAK} dari 6)")
    b.set(xlabel="Skor pemahaman (jawaban benar dari 6)", ylabel="Jumlah responden", xticks=range(7))
    b.set_title("(b) Sebaran skor pemahaman", fontsize=11)
    b.legend(fontsize=9)
    plt.tight_layout()
    out = Path(keluar).with_suffix(".png")
    fig.savefig(out, dpi=300)
    print(f"\nGambar disimpan: {out}")

    # gambar tambahan: persentase benar per pernyataan
    fig2, ax = plt.subplots(figsize=(8, 4))
    ax.barh(list(KUNCI)[::-1], (benar.mean() * 100).to_numpy()[::-1], color="#3b6fb0")
    ax.axvline(100 / 3, color="#c8693a", ls="--", lw=1.2, label="Tebakan acak (33,3%)")
    ax.set(xlabel="Responden menjawab benar (%)", xlim=(0, 100))
    ax.legend(fontsize=9)
    plt.tight_layout()
    out2 = Path(keluar + "_per_pernyataan").with_suffix(".png")
    fig2.savefig(out2, dpi=300)
    print(f"Gambar disimpan: {out2}")
    if "ipykernel" in sys.modules:
        plt.show()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=CSV_PATH, help="berkas CSV umpan balik")
    ap.add_argument("--keluar", default="Gambar_sebaran_SUS_pemahaman", help="awalan nama berkas gambar")
    args, _ = ap.parse_known_args()
    main(args.csv, args.keluar)
