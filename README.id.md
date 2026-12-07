# Bitcoin Trend

🇮🇩 Bahasa Indonesia · [🇬🇧 English](README.md)

**Prediksi arah harian harga Bitcoin dengan LSTM, sentimen berita berbasis LLM, dan Fear and Greed Index, lengkap dengan evaluasi yang tidak menyenangkan hati.**

Repositori ini adalah kode, data, dan situs web dari Tugas Akhir *Sistem Prediksi Tren Harga Bitcoin Berbasis LSTM dengan Integrasi Sentimen Berita Berbasis LLM dan Fear and Greed Index* (Departemen Sistem Informasi, ITS). Pertanyaannya sederhana: apakah sentimen berita membantu LSTM menebak apakah Bitcoin naik atau turun besok? Jawaban penelitian ini jujur dan ketat: **pada data ini, tidak terbukti.** Nilai proyek ini ada pada protokol evaluasinya, bukan pada klaim akurasi.

> **Bukan saran investasi.** Keluaran sistem tidak lebih baik daripada tebakan acak dan tidak boleh dipakai sebagai sinyal transaksi.

## Tampilan

Tangkapan layar situs (tema gelap emas, grafik harga dan latar tiga dimensi dengan three.js). Data yang tampil adalah data contoh di repositori ini, dengan penutupan terakhir 22 Oktober 2026.

<p align="center">
  <img src="docs/images/beranda-splash.png" alt="Halaman pembuka Bitcoin Trend" width="100%">
</p>

| | |
|---|---|
| ![Beranda](docs/images/beranda.png) | ![Prediksi arah harga](docs/images/prediksi.png) |
| **Beranda:** harga penutupan, sentimen berita, Fear & Greed | **Prediksi arah harga** pada sembilan horizon (1 sampai 35 hari) |
| ![Grafik harga](docs/images/grafik.png) | ![Retrospektif](docs/images/retrospektif.png) |
| **Grafik harga** dengan MA, Bollinger, RSI, dan MACD | **Retrospektif:** simulasi hari demi hari pada data uji |
| ![Hasil riset](docs/images/riset.png) | ![Metodologi](docs/images/metodologi.png) |
| **Hasil riset:** ablation Model A sampai F, multi-seed, signifikansi, backtest | **Metodologi:** cara data, model, dan evaluasi disusun |

<p align="center">
  <img src="docs/images/beranda-ponsel.png" alt="Tampilan ponsel" width="280"><br>
  <sub>Tampilan ponsel</sub>
</p>

## Temuan utama

| Pertanyaan | Hasil |
|---|---|
| Apakah skor sentimen LLM konsisten? | Ya. Kappa berbobot antar-prompt 0,842 sampai 0,897 pada 1.826 hari berberita |
| Apakah sesuai dengan penilaian manusia? | Sedang. Kappa berbobot 0,487 pada 654 hari berlabel manual; FinBERT 0,325, CryptoBERT 0,031 |
| Apakah sentimen meningkatkan prediksi? | Tidak terdeteksi. Pada rata-rata 10 seed, Model F (semua fitur) lawan Model C (teknikal) selisih −1,0 poin F1; 15 uji Wilcoxon-Holm tidak ada yang signifikan |
| Seberapa baik model? | Di sekitar AUC acak (0,488 sampai 0,521); walk-forward 0,506 |
| Backtesting 433 hari uji | Model F −1,47% (−4,65% setelah biaya) lawan Buy and Hold −20,56%; tidak berbeda dari sinyal acak (p = 0,36) |
| Apakah penjelasan dipahami pengguna? | Belum terbukti. SUS 62,9 (n = 30), pemahaman objektif 1,9 dari 6 |

Satu seed dapat menampilkan peningkatan +9,54 poin F1 untuk sentimen, yang hilang pada 10 seed. Itu inti sumbangan penelitian ini: evaluasi multi-seed, ambang keputusan beku, kontrol label diacak, block bootstrap, walk-forward, dan uji permutasi.

## Model apa yang dijalankan situs?

Situs memakai **Model F**, sistem terpadu penuh: 13 fitur yang menggabungkan indikator teknikal, sentimen berita LLM, dan Fear and Greed Index, lalu diberikan ke LSTM (2 lapis × 64 unit, jendela 20 hari). Model ini dipakai karena itulah sistem yang hendak dibangun dalam Tugas Akhir, **bukan karena terbukti sebagai model terbaik.** Ablation study (Model A sampai F) tidak menemukan model yang andal lebih baik daripada yang lain:

| Perbandingan (data uji, 433 hari) | Hasil |
|---|---|
| Model F lawan Model C (teknikal saja), seed acuan | +9,54 poin F1, tampak seperti peningkatan |
| Perbandingan yang sama pada rata-rata 10 seed | −1,0 poin F1, peningkatan itu hilang |
| AUC, F lawan C | 0,495 lawan 0,488; interval selisih [−0,014; +0,110] |
| Uji McNemar, F lawan C | p = 0,839 |
| Uji Wilcoxon-Holm berpasangan (15 pasang) | tidak ada yang signifikan |

Ambang keputusan (0,4768) dibekukan dari data validasi dan sama untuk semua model, sehingga label "NAIK" / "TURUN" dinilai terhadap ambang itu, bukan terhadap 50%.

## Hasil backtesting

Strategi long-only pada periode uji 433 hari (data uji berjalan 2 Februari 2025 sampai 29 April 2026, dikurangi jendela masukan 20 hari), yang merupakan pasar turun. Biaya transaksi adalah asumsi 0,15% per sisi.

| Strategi | Return tanpa biaya | Return setelah biaya |
|---|---|---|
| **Model F** (seed acuan) | −1,47% | −4,65% |
| Buy and Hold | −20,56% | −20,68% |
| Model F, probabilitas rata-rata 10 seed | n/a | −17,87% (median per seed −16,49%) |

Baca dengan hati-hati:

- Model F rugi lebih kecil daripada Buy and Hold hanya karena sebagian waktu berada di luar posisi saat pasar turun. Selisihnya **tidak berbeda nyata dari sinyal acak berpola sama** (p = 0,36).
- Hasil ini bertumpu pada satu seed, satu periode, dan sekitar 11 putaran beli-jual, sehingga bukan bukti kemampuan prediksi.
- Rata-rata 10 seed menghilangkan sebagian besar keunggulan itu (−17,87% setelah biaya), sejalan dengan hasil ablation di atas.

## Cara kerja

```
Berita (GDELT, CoinDesk)  ──►  Skor sentimen −10..+10 (Claude Haiku 4.5, zero-shot, 3 prompt)  ─┐
Harga & metrik (Coin Metrics) ► 11 indikator teknikal                                          ├─► LSTM 2×64, jendela 20 hari ─► P(naik) ─► penjelasan
Fear and Greed Index  ───────►  skala 0..1                                                     ─┘      (13 fitur, Model A–F)           (oklusi + LLM + validator)
```

- **Model A sampai F** menguji kombinasi fitur teknikal, sentimen, dan FGI (ablation study), masing-masing 10 seed.
- **Validasi manusia** untuk skor sentimen: 654 hari berlabel manual, label ulang buta, dua penilai tamu, pembanding FinBERT dan CryptoBERT.
- **Lapisan penjelas** memakai atribusi oklusi, narasi LLM, dan validator angka, dengan templat cadangan.

## Struktur repositori

| Folder | Isi |
|---|---|
| `notebooks/` | Notebook utama: pengambilan data, sentimen, pelatihan Model A–F, evaluasi, dan backtesting |
| `scripts/` | Pipeline data (pembersihan berita, GDELT, sentimen harian) dan modul model |
| `data/` | Data bersih dan hasil: berita, sentimen harian, label manual, metrik harga, artefak model |
| `tools/` | Alat pelabelan manual (`labeler`) dan evaluasi kesepakatan skor (`sentiment_eval`) |
| `analysis/` | Analisis kuesioner SUS dan pemahaman |
| `webapp/` | Situs web prediksi (FastAPI), tes, dan konfigurasi deploy |
| `docs/` | Rancangan dan rencana pengembangan situs |

## Mulai cepat

### Situs web

```bash
cd webapp
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements-dev.txt
echo 'ANTHROPIC_API_KEY=...' > .env            # tidak ikut git
python -m app.jobs --prices-only               # harga dan grafik tanpa model dan tanpa API key
uvicorn app.main:app --port 8000               # http://127.0.0.1:8000
```

Prediksi penuh membutuhkan artefak model di `data/model_artifacts/`; rinciannya di [webapp/README.md](webapp/README.md).

### Menjalankan ulang penelitian

```bash
pip install -r scripts/model/requirements.txt
jupyter lab notebooks/Tugas_Akhir_Hans_Bitcoin_Prediction_Trend.ipynb
```

Notebook semula dijalankan di Google Colab; jalur Drive di sel awal perlu disesuaikan bila dijalankan lokal. Skor sentimen disimpan di cache (`data/sentiment_cache*.csv`) sehingga hasil dapat direplikasi tanpa memanggil ulang LLM. Claude Haiku 4.5 berstatus legacy dengan penghentian paling cepat 15 Oktober 2026.

### Tes

```bash
cd webapp && pytest && npm install && npm run test:js
```

## Data dan privasi

- Data kuesioner mentah dan identitas responden **tidak** disertakan; hanya hasil agregat.
- Label manual berisi penilaian peneliti atas judul berita; judul berasal dari sumber publik.
- Berkas besar (`data/news_combined.csv`, `data/model_artifacts/`) dapat dipindah ke Git LFS sebelum diunggah.

## Catatan model dan lisensi data

- FinBERT (`ProsusAI/finbert`) berlisensi CC BY-NC-SA 4.0 dan CryptoBERT (`ElKulako/cryptobert`) MIT; keduanya hanya dipakai sebagai pembanding.
- Kode dan dokumentasi berlisensi [MIT](LICENSE). Lisensi ini tidak mencakup judul berita dan data pihak ketiga (GDELT, CoinDesk, Coin Metrics, Fear and Greed Index), yang tetap tunduk pada ketentuan sumbernya.

## Lisensi

MIT. Lihat [LICENSE](LICENSE).

## Sitasi

Jika memakai repositori ini, kutip Tugas Akhir: Hans Christian Cakrawangsa, *Sistem Prediksi Tren Harga Bitcoin Berbasis LSTM dengan Integrasi Sentimen Berita Berbasis LLM dan Fear and Greed Index*, Institut Teknologi Sepuluh Nopember, 2026.
