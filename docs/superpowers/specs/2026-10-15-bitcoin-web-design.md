# Website Prediksi Tren Bitcoin — Desain

Tanggal: 2026-10-15
Sumber: notebook `[NEW_DATA]_TA_Bitcoin_FINAL_Documented_(Heading_vs_Content) (10).ipynb`

## 1. Tujuan

Website publik agar pengguna dapat (a) melihat prediksi tren Bitcoin terkini dan (b) membaca hasil riset
tugas akhir (ablation A–F, uji signifikansi, multi-horizon, feature importance, backtesting).

Kriteria sukses:
- Prediksi 1 hari dan multi-horizon (3, 5, 7, 15, 20, 25, 30, 35 hari) tampil dan diperbarui otomatis sekali sehari.
- Angka di web sama dengan notebook (tes paritas), bukan pendekatan ulang.
- Presentasi jujur: prediksi multi-horizon diberi label "belum terbukti lebih baik dari tebakan acak"
  (AUC uji F: 0,500 / 0,497 / 0,515 / 0,578 / 0,622 untuk H = 3/5/7/15/30; semua CI95 memuat 0,5; p_Holm = 1,0).
- Bukan saran investasi; disclaimer tampil jelas.

## 2. Keputusan

- Stack: Python FastAPI + frontend HTML/JS (Chart.js untuk grafik data, three.js untuk visual 3D), satu servis.
  Tipografi: Geist Variable (teks) dan Geist Mono Variable (angka, label, kode). Detail di bagian 12.
- Pendekatan: **snapshot harian**. Job harian menghitung prediksi dan menulis JSON; web hanya membaca JSON.
  Tidak ada pemanggilan model atau LLM per kunjungan.
- Model 1-hari: Model F (13 fitur: 11 teknikal + `news_sentiment` + `fear_greed_index_scaled`), `SEQ_LEN = 20`.
- Model multi-horizon: Model F per horizon, ensemble 3 seed (47, 123, 2024), probabilitas dirata-rata.
  Threshold per horizon = ambang Youden dari validasi Model C (`THR_M[H]`).
- Model H>1 diunduh pengguna dari Google Drive (folder `multihorizon`, file `F_h{H}_s{seed}.keras` dan
  `C_h{H}_s{seed}.npz` untuk menghitung threshold, serta `threshold_beku.json`). Tidak dilatih ulang.

## 3. Struktur

```
webapp/
  app/
    main.py        FastAPI: API + serve static
    inference.py   muat model + scaler, bangun window, prediksi 1-hari & multi-horizon
    features.py    11 indikator (disalin identik dari notebook sel 2.1)
    sentiment.py   Claude Haiku, prompt sama dengan notebook
    sources.py     harga BTC, Fear & Greed, berita (dengan fallback)
    jobs.py        update harian -> data/latest.json, data/history.json
  static/          index.html, riset.html, metodologi.html, JS, CSS
  content/         hasil riset hasil ekspor (CSV/JSON/PNG)
  scripts/export_research.py
  tests/
```

## 4. Halaman

1. **Prediksi Hari Ini**: arah dan probabilitas 1 hari; pilihan horizon; badge status bukti per horizon;
   grafik harga; skor sentimen dan Fear & Greed; riwayat prediksi vs kenyataan.
2. **Hasil Riset**: tabel ablation A–F, multi-seed, McNemar/Wilcoxon, multi-horizon (AUC, CI, p_Holm),
   permutation importance, backtesting, gambar dari `figures/`.
3. **Metodologi**: pipeline dan penjelasan model.
4. **Disclaimer**.

## 5. Alur job harian (`jobs.py`)

1. Ambil harga BTC harian (minimal 120 hari terakhir agar MA90 dan Vol_30 valid).
2. Hitung 11 indikator (`features.py`).
3. Ambil Fear & Greed hari ini; skalakan seperti saat pelatihan (rescale terpisah, bukan RobustScaler fitur teknikal).
4. Ambil maksimal 5 judul berita Bitcoin hari itu; Claude Haiku memberi skor -10..+10 (prompt sama dengan notebook).
5. Skalakan dengan `scaler.pkl`, susun window 20 hari, prediksi Model F (1 hari) dan model multi-horizon.
6. Tulis `latest.json` (arah, probabilitas, tanggal, input fitur, status bukti per horizon); tambahkan ke
   `history.json`. Prediksi lama dievaluasi terhadap harga aktual setelah H hari; sebelum itu statusnya "menunggu".

## 6. API (hanya baca)

- `GET /api/prediction/latest` → `{date, horizons: {"1": {...}, "3": {...}, ...}}`
- `GET /api/prediction/history`
- `GET /api/research/*`
- `GET /healthz`

## 7. Error handling

- Sumber data atau Claude gagal: retry dengan backoff; bila tetap gagal, `latest.json` lama tidak ditimpa dan UI
  menampilkan "data per <tanggal>" dengan peringatan.
- Berita kosong: sentimen = 0 (sesuai notebook).
- Sentimen NaN: prediksi live tidak dibuat; tidak ada nilai tebakan.
- `ANTHROPIC_API_KEY` hanya dari environment variable; tidak pernah ke frontend atau repo.

## 8. Pengujian

- Paritas: indikator dan prediksi di web sama dengan output notebook untuk tanggal yang diketahui (toleransi numerik).
- Unit: `sources` dengan respons mock; job (sumber gagal, berita kosong, sentimen NaN).
- API: bentuk respons.
- Verifikasi akhir: jalankan aplikasi dan buka halaman di browser.

## 9. Ekspor hasil riset

`export_research.py` menyalin artefak yang ada (`ablation_results.csv`, `permutation_importance.csv`, `figures/*.png`,
dll.) ke `content/`. Angka McNemar, Wilcoxon, multi-horizon, dan backtesting diekstrak dari output sel notebook.
Notebook tidak diubah. Bila ada yang tidak bisa diekstrak, itu dilaporkan.

## 10. Risiko dan hal terbuka

- Model 1-hari lokal (`data/model_artifacts/models`, 23 Sep) lebih lama daripada notebook (10) (15 Okt). Perlu dikonfirmasi
  bahwa itu model final; bila tidak, pengguna menyediakan versi terbaru.
- Versi TensorFlow/Keras harus sama dengan saat pelatihan agar `.keras` termuat benar.
- Sumber berita live: GDELT (sama dengan data latih). Batas laju dan ketersediaannya perlu diuji saat implementasi.
- **Keputusan (dikonfirmasi pengguna):** artefak lokal bertanggal 23 Sep dilatih dengan `news_sentiment_detail` (satu prompt,
  threshold 0,4557) dan TIDAK sama dengan notebook (10). Pengguna mengekspor ulang dari notebook (10):
  `model_F.keras`, `scaler.pkl`, `threshold_beku.json`, `preprocessed.pkl` ke `data/model_artifacts/`.
  Notebook (10) memakai `news_sentiment` = rata-rata 3 prompt (pemahaman, detail, bullbear; Claude Haiku 4.5), dengan
  `ffill(limit=2)` lalu isi 0. Job live harus meniru persis (3 panggilan Haiku per hari).
- Sumber harga live harus sama dengan data latih: Coin Metrics (`PriceUSD`, "BTC / USD Denominated Closing Price").
- Output sel backtest (bagian 12) di notebook (10) kosong. Halaman Riset menampilkan backtesting hanya bila output tersebut
  diekspor ke `content/backtest.json`; bila tidak ada, bagian itu ditampilkan sebagai "belum tersedia".
- Distribusi berita live (GDELT, filter judul sebut Bitcoin/BTC dan buang kata kunci sponsor) hanyalah pendekatan dari
  korpus latih yang dibersihkan lebih ketat; ini pergeseran distribusi yang diketahui dan dicatat di halaman Metodologi.

## 12. Desain visual

Tujuan: tampilan yang menarik dan berkesan "wow" tanpa mengorbankan keterbacaan dan kejujuran data.

**Tipografi.** Geist Variable untuk judul dan teks, Geist Mono Variable untuk angka, probabilitas, tanggal, dan label teknis
(`font-variant-numeric: tabular-nums`). Font di-self-host (`static/fonts/`, format woff2 variable) agar tidak bergantung CDN.

**Tema (acuan: gambar referensi dari pengguna, aplikasi pasar saham gelap-emas).** Gelap sebagai utama, dengan mode terang.
- Latar hitam hangat (mendekati `#0d0c0a`, bukan abu kebiruan), permukaan kartu sedikit lebih terang dengan garis tepi tipis.
- Aksen tunggal kuning keemasan (sekitar `#e6c068`): logo, judul ticker, tombol dan tab aktif, garis harga/MA utama, glow di adegan 3D.
- Teks utama putih gading, teks sekunder abu hangat. Naik hijau-teal, turun merah-koral, tanpa mengambil peran aksen emas.
  Naik/turun juga diberi panah atau ikon, bukan warna saja, agar aman bagi buta warna.
- Hierarki angka seperti referensi: harga atau probabilitas besar dalam Geist Mono/Geist, perubahan berwarna di sampingnya,
  baris statistik kecil (Buka/Tertinggi/Terendah, rentang 52 minggu) di bawahnya.
- Token warna didefinisikan sebagai CSS variable sehingga mode terang tinggal mengganti nilainya.

**Grafik harga (halaman Prediksi).** Gaya seperti referensi, tetapi berupa **grafik garis/area emas, bukan candlestick**,
karena sumber data model (Coin Metrics) hanya menyediakan harga penutupan, tanpa Open/High/Low. Overlay MA7/MA30/MA90 dan
Bollinger Band (20, 2), panel indikator di bawahnya (RSI14 dan MACD, yaitu fitur yang benar-benar dipakai model), pemilih
rentang (1M 3M 6M YTD 1Y 5Y MAX), dan garis harga terakhir berlabel. Prediksi model ditandai di grafik sebagai penanda pada
tanggal prediksi. Library: lightweight-charts 4.2.0, di-self-host.

**three.js.** Versi dipin, di-self-host (ESM lewat import map), tanpa CDN.
- *Hero (halaman Prediksi):* adegan 3D pada kanvas penuh di belakang konten. Medan partikel atau permukaan gelombang yang
  bergerak berdasarkan data nyata: arah (naik/turun) menentukan kemiringan atau aliran, probabilitas menentukan
  kecerahan atau amplitudenya, dan skor sentimen memengaruhi warna. Visual ini tidak boleh terlihat lebih yakin daripada
  datanya; saat probabilitas dekat 50%, adegan tenang dan netral.
- *Pemilih horizon:* sumbu waktu 3D dengan satu simpul per horizon (1, 3, 5, … 35 hari). Memilih simpul memperbarui
  panel prediksi. Badge "belum terbukti lebih baik dari acak" tetap tampil di panel.
- *Halaman Riset:* permukaan 3D ablation (model × metrik) sebagai pelengkap tabel, bukan pengganti. Tabel dan angka
  tetap tersedia dalam teks.
- Interaksi: parallax lembut mengikuti pointer, transisi kamera antarbagian saat scroll.

**Performa dan aksesibilitas (wajib).**
- `prefers-reduced-motion` mematikan animasi dan menampilkan versi statis.
- Tanpa WebGL, atau di perangkat lemah (deteksi sederhana + pengukur FPS), jatuh ke latar CSS statis; seluruh data tetap bisa dibaca.
- Jumlah partikel dan `devicePixelRatio` dibatasi; render dijeda saat tab tidak aktif atau kanvas tidak terlihat.
- Semua informasi penting ada di DOM biasa (bukan hanya di kanvas); kontras teks memenuhi WCAG AA; fokus keyboard terlihat.
- Responsif sampai lebar ponsel dengan adegan yang disederhanakan.

**Pengujian visual.** Buka di browser nyata: periksa desktop dan lebar ponsel, mode reduced-motion, dan tanpa WebGL
sebelum dinyatakan selesai.

## 11. Di luar cakupan

Login pengguna, retraining otomatis, notifikasi, input data oleh pengguna.
