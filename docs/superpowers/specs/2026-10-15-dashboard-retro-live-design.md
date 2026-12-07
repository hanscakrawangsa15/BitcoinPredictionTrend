# Dashboard Retrospektif dan Dashboard Live yang Dilengkapi Penjelasan — Desain

Tanggal: 2026-10-15
Melanjutkan: `2026-10-15-bitcoin-web-design.md` (website prediksi yang sudah ada di `webapp/`)

## 1. Tujuan dan pemahaman

Pengguna meminta (a) dashboard **live** yang memakai data nyata dan terhubung dengan prediksi Model F miliknya, dan (b) dashboard **"sintesis"** dari data yang sudah di-scrap beserta hasil prediksinya. Dikonfirmasi pengguna:

- "Sintesis" = **ulang-putar retrospektif periode uji** (2 Feb 2025 – 29 Apr 2026), selaras dengan "dasbor simulasi retrospektif" di draf proposal. Bukan data sintetis buatan.
- Panel yang diminta (selain dua panel dasar): **berita & sentimen hari terpilih, kontribusi fitur, keandalan historis, narasi penjelas LLM**.
- Probabilitas tetap **resmi harian** (keputusan sebelumnya); tidak ada probabilitas intraday.
- Cakupan awal: horizon **1 hari**. Multi-horizon retrospektif ditunda.

Kriteria sukses:
- Halaman `/retrospektif`: pilih tanggal uji mana pun, semua panel menampilkan keadaan hari itu, berlabel jelas "simulasi retrospektif, bukan prediksi masa depan".
- Prediksi periode uji dihitung ulang dari model yang diekspor dan **cocok dengan tabel notebook** (Model F: akurasi 0,5012, F1-weighted 0,4994, toleransi 0,002). Bila tidak cocok, pembangunan data berhenti dan melaporkannya.
- Halaman Prediksi (live) menampilkan panel berita, kontribusi fitur, narasi, dan keandalan untuk prediksi hari ini.
- Setiap narasi menyatakan model belum terbukti lebih baik dari tebakan acak, dan lulus validator (bagian 5).

## 2. Pendekatan (dipilih: hitung sekali, tampilkan statis)

Skrip membangun JSON sekali; halaman membaca JSON. Tidak ada TensorFlow atau panggilan LLM pada saat kunjungan. Dashboard Live memakai komponen tampilan yang sama, diisi snapshot harian dari job. (Ditolak: hitung saat diminta, karena lambat, mahal, dan membawa TensorFlow ke server web.)

## 3. Data dan skrip pembangun (`scripts/build_retro.py`)

Masukan lokal: `data/coin_metrics.tsv` (harga s.d. 30 Apr 2026), `data/sentiment_cache_new.csv` (3 prompt, s.d. 29 Apr 2026), `data/news_bitcoin_clean.csv` (judul, 67.650 baris), riwayat Fear & Greed dari API alternative.me (di-cache ke `webapp/data/cache/fear_greed_full.csv`), serta artefak ekspor notebook (10): `scaler.pkl`, `models/model_F.keras`, `threshold_beku.json`.

Langkah (meniru notebook (10), sel 2.1–2.3, 3.3, 4.1–4.4):
1. Hitung 11 indikator (`app.features.compute_features`), gabungkan Fear & Greed (ffill maks 2 hari, lalu 50, dibagi 100).
2. `news_sentiment` = rata-rata 3 skor prompt; NaN pada hari tanpa berita bersih; `ffill(limit=2)`; lalu 0.
3. Label `next_return > 0`; rentang 2018-02-01..2026-04-30; split kronologis 70/15/15 (`round`).
4. Skalakan dengan `scaler.pkl` (RobustScaler, klip ±5), Fear & Greed tidak diskalakan; bangun jendela 20 hari **di dalam split uji** (jendela tidak melewati batas val/uji, seperti `create_sequences`). Tanggal prediksi = baris terakhir jendela.
5. Prediksi Model F; keputusan `prob > THRESHOLD_OPTIMAL`.
6. **Cek paritas**: akurasi dan F1-weighted hasil hitung ulang vs baris Model F di `content/ablation.json`. Gagal bila selisih > 0,002 kecuali `--allow-mismatch`, dan hasilnya tercatat di blok `parity` pada keluaran.
7. Statistik latih (median, persentil, min/maks per fitur, median Fear & Greed) disimpan ke `content/retro/train_stats.json`.

Keluaran:
- `content/retro/series.json`: larik per hari uji `{date, close, prob, pred, actual, correct}`, `threshold`, `parity`, dan tabel keandalan.
- `content/retro/days/<YYYY-MM-DD>.json`: nilai 13 fitur (mentah dan persentil terhadap data latih), tiga skor prompt dan rata-ratanya, judul berita hari itu (lima judul pertama menurut urutan berkas, sama dengan yang dinilai), kontribusi fitur, narasi (boleh kosong).

## 4. Penjelasan (`app/explain.py`)

- **Kontribusi fitur lokal:** untuk fitur `j`, seluruh jendela diganti nilai median data latih (dalam ruang terskala: 0 untuk 12 fitur RobustScaler karena median latih memetakan ke 0; median Fear & Greed/100 untuk Fear & Greed). `Δj = 100 × [p(X) − p(X^(j→median))]` (poin persentase). Dilaporkan semua fitur terurut |Δ|; tiga teratas dipakai narasi.
- **Keandalan historis:** margin keyakinan = `|prob − ambang|`; tiga tingkat (rendah, sedang, tinggi) memakai tersil margin periode uji; akurasi per tingkat dengan interval Wilson 95%. Tabel disertai kalimat "interval yang memuat 0,5 berarti belum terbukti lebih baik dari tebakan acak".
- **Blok fakta** per prediksi: tanggal, probabilitas, ambang, selisih, tingkat keyakinan, tiga fitur teratas (nilai, kategori, persentil, penanda di luar rentang latih), AUC uji historis Model F.
- **Narasi:** Claude Haiku 4.5 hanya boleh memakai blok fakta, menyebut angka persis, tanpa klaim sebab-akibat, tanpa ajakan membeli atau menjual, dengan disclaimer dan pengakuan ketidakpastian. Suhu 0,1 dicoba; bila API menolak, dilanjutkan dengan suhu bawaan dan statusnya dicatat.
- **Validator objektif (10 pemeriksaan):** tanggal valid, angka hanya dari blok fakta, skor disebut, label prediksi benar, minimal dua fitur teratas disebut, tanpa kata terlarang, ada disclaimer, keterbatasan model diakui, ketidakpastian diakui, panjang 40–170 kata. Hingga 3 percobaan dengan umpan balik kegagalan; bila gagal semua, narasi template yang sudah diberi aturan (`narrative_source: "template"`).
- Narasi dibuat sekali per hari uji oleh skrip (dapat dilanjutkan, di-cache), dan satu per hari oleh job untuk dashboard live. Perkiraan biaya: ≈433 hari × 1–3 panggilan Haiku untuk uji.

## 5. Antarmuka

- **`/retrospektif`** (tautan navigasi baru "Retrospektif", seluruh tautan dan tampilan seluler tetap muat):
  1. Harga dengan penanda prediksi (panah sesuai arah prediksi; hijau bila benar, merah bila salah), hari terpilih disorot.
  2. Probabilitas harian terhadap garis ambang sepanjang periode uji, hari terpilih bertanda.
  3. Berita & sentimen hari terpilih: judul, tiga skor prompt, rata-rata, status "tidak ada berita (diisi forward-fill/0)".
  4. Kontribusi fitur: batang bercabang positif/negatif.
  5. Keandalan historis (tabel bagian 4).
  6. Narasi penjelas, dengan label bila berasal dari template.
  Pemilih tanggal: slider, tombol panah kiri/kanan, kalender; hanya tanggal yang punya prediksi.
- **Halaman Prediksi (live):** menambah panel 3, 4, 6 untuk prediksi hari ini (data dari `latest.json`) dan panel 5 dari data uji. Panel dirender oleh modul bersama `static/js/panels.js` yang juga dipakai halaman retrospektif.
- **Job harian** (`app/jobs.py`) menyimpan pada `latest.json` blok `explain`: judul berita, skor per prompt, kontribusi fitur, narasi, `narrative_source`. Penyimpanan judul memerlukan `daily_sentiment` mengembalikan skor per prompt (kompatibel dengan pemakaian lama).
- API baru: `GET /api/retro/series`, `GET /api/retro/day/{date}` (tanggal divalidasi `^\d{4}-\d{2}-\d{2}$`, 404 bila tidak ada), seluruhnya baca-saja.

## 6. Penanganan galat

- Data retrospektif belum dibangun → halaman menampilkan petunjuk langkah (jalankan `build_retro`), bukan halaman kosong.
- Narasi kosong → panel tetap menampilkan fakta dan kontribusi, dengan keterangan "narasi belum dibuat".
- Hari tanpa berita → ditandai jelas; tidak ada skor yang dikarang.
- Parity gagal → skrip berhenti dengan angka yang dibandingkan.
- Kunci API hilang → skrip meminta kunci; job tidak mematikan server (perilaku yang sudah ada).

## 7. Pengujian

- `explain`: atribusi dengan model tiruan yang bergantung pada satu fitur (hanya fitur itu yang punya Δ ≠ 0); interval Wilson terhadap nilai acuan; tiap aturan validator dengan satu narasi lulus dan satu gagal; pembangkit narasi dengan klien tiruan (coba ulang, cadangan template, penolakan suhu).
- `build_retro`: dataset mini sintetis + model tiruan; cek paritas lulus dan gagal; jendela tidak melewati batas split; judul berita lima pertama; sentimen NaN/ffill/0.
- API retro: bentuk respons, validasi tanggal, 404.
- e2e: memilih tanggal mengubah semua panel; label retrospektif tampil; keadaan "belum dibangun"; panel penjelasan pada halaman live dari `latest.json` yang diisi; seluler tanpa gulir horizontal.
- Verifikasi akhir (setelah pengguna menyediakan `web_export`): jalankan `build_retro` sungguhan, paritas harus lulus, periksa di browser.

## 8. Risiko

- Paritas bisa gagal (nondeterminisme GPU/versi pustaka, atau cache sentimen berbeda dari saat pelatihan). Keputusan: gagal keras dan laporkan.
- Riwayat Fear & Greed bergantung pada API publik; di-cache lokal.
- Urutan "lima judul pertama" mengikuti urutan berkas. Notebook mengurutkan berita dengan `sort_values('date')` (quicksort tidak stabil), jadi lima judul yang dulu dinilai belum tentu sama dengan lima judul yang ditampilkan; halaman retrospektif melabelinya "contoh judul". Halaman live menampilkan judul yang benar-benar dinilai job.
- Pembangkitan narasi menelan waktu dan biaya API; dibuat dapat dilanjutkan.
- Data retrospektif asli baru ada setelah artefak ekspor notebook (10) dipasang; sebelum itu hanya pengujian dengan model tiruan.

## 9. Di luar cakupan

Retrospektif multi-horizon; uji faithfulness dan uji usabilitas; skor per judul; probabilitas intraday; perubahan pada model atau pelatihan.
