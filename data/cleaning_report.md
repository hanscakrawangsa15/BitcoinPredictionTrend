# Laporan Pembersihan Data (Stage 1)

Sumber: `data/news_combined.csv` (353,854 baris)

## Baris yang dibuang

| Alasan | Jumlah |
|---|---|
| Tidak punya URL (tidak bisa diverifikasi sebagai artikel asli) | 248,461 |
| Punya URL tapi judul bukan tentang Bitcoin (altcoin/NFT/dll) | 27,966 |
| Tidak punya URL dan bukan tentang Bitcoin | 224,544 |
| Judul kosong setelah dibersihkan | 0 |
| Duplikat URL | 11 |
| Duplikat judul (tanggal + judul sama) | 7 |
| URL dengan skema tidak valid (bukan http/https) | 0 |

## Hasil Stage 1

77,409 baris tersisa dari 353,854 baris awal (21.9%).

Rentang tanggal: 2013-01-01 s/d 2026-04-29

Selanjutnya: setiap URL akan dicek hidup/mati (Stage 2) sebelum menjadi dataset final.

## Stage 1b: Filter Spam, Iklan, dan Konten Bukan-Murni-Bitcoin

Input: 77,409 baris (`data/news_bitcoin_stage1.csv`)

### Dibuang - kategori spam/iklan pasti

| Kategori | Jumlah |
|---|---|
| Casino / judi online | 146 |
| Airdrop / presale / ICO promo koin lain | 391 |
| Iklan cloud mining | 236 |
| Sponsored / press release / paid content | 11 |
| Listicle promosi ("Top N coins to buy/presale") | 56 |
| **Total baris terkena filter spam/iklan** | **836** |

### Dibuang - artikel sebenarnya tentang koin lain (Bitcoin cuma disebut sambil lalu)

Aturan: kalau judul menyebut koin lain (termasuk fork "Bitcoin" yang BUKAN Bitcoin asli,
seperti Bitcoin Cash/Gold/SV/Diamond), baris hanya dipertahankan jika kata "Bitcoin/BTC"
(yang asli) muncul di posisi yang sama atau lebih awal dari sebutan koin lain tsb.

Dibuang: 3,841 baris (contoh: "XRP Could Beat Bitcoin...",
"Bitcoin Cash Price Analysis...", "Solana Price Prediction: ...over BTC...")

### Hasil Stage 1b

**72,732 baris** tersisa dari 77,409 (94.0%) -> `data/news_bitcoin_stage1b.csv`

Rentang tanggal: 2013-01-01 s/d 2026-04-29

## Stage 2: Pengecekan Link Hidup/Mati

Total URL dicek: 72,732

| Klasifikasi | Jumlah | Keterangan |
|---|---|---|
| alive | 38,586 | HTTP 200 dan tidak ada tanda halaman dihapus |
| dead | 11,497 | HTTP 404/410 - dibuang dari dataset final |
| dead_soft404 | 5,099 | HTTP 200 tapi isi halaman bilang "not found"/"removed" - dibuang |
| unverified_blocked | 16,023 | HTTP 401/403/451 (situs blokir bot), TIDAK dibuang karena bukan bukti link mati |
| unverified_ratelimited | 19 | Masih kena rate-limit setelah retry, TIDAK dibuang |
| unverified_unreachable | 1,508 | Timeout/error jaringan setelah retry, TIDAK dibuang |
| unverified_other | 0 | Status HTTP lain, TIDAK dibuang |
| (belum dicek / hilang) | 0 | Tidak sempat dicek |

## Hasil Akhir

**56,136 baris** di `data/news_bitcoin_clean.csv` — berita Bitcoin dengan judul relevan, URL valid,
dan link terverifikasi TIDAK 404/removed.

Rentang tanggal: 2013-01-01 s/d 2026-04-29

## Salvage 2018-2024 (dari cryptopanic_public, TANPA URL - tidak bisa diverifikasi link)

Input: 213,417 baris cryptopanic_public tahun 2018-2024

| Alasan dibuang | Jumlah |
|---|---|
| Retweet (RT @) | 49,163 |
| Menyebut @akun (postingan medsos, bukan headline) | 27,050 |
| Terpotong di tengah kalimat (diakhiri "...") | 44,672 |
| Judul terlalu pendek setelah dibersihkan | 905 |
| Bukan tentang Bitcoin | 78,201 |
| Spam/iklan (casino/presale/cloud mining/sponsored/staking-APY) | 77 |
| Sebenarnya tentang koin lain (Bitcoin cuma disebut sambil lalu) | 1,365 |
| Duplikat | 101 |

**Hasil: 11,883 baris** -> `data/news_bitcoin_salvage_2018_2024.csv`

PENTING: baris ini TIDAK punya URL (sumber aslinya memang tidak menyimpan link),
jadi tidak bisa diverifikasi hidup/mati seperti data lainnya. Kualitasnya
lebih rendah dari data 2013-2017 dan 2025-2026 yang sudah tervalidasi link-nya.
Bisa dibedakan lewat kolom `source_db == 'cryptopanic_public'` dan `url` kosong.

## Hasil Akhir (Gabungan)

Data hasil link-check (56,136 baris, url tervalidasi) digabung dengan hasil
salvage 2018-2024 (11,883 baris, tanpa url), lalu dibuang 369 judul yang
ternyata duplikat lintas-sumber (contoh: judul yang sama persis muncul di
cryptopanic_public dan cryptocompare/crypto_parsed - baris ber-URL yang
diprioritaskan dipertahankan). Hasil akhir: **67,650 baris** di
`data/news_bitcoin_clean.csv`.

| Tahun | Jumlah baris (approx) | Sumber |
|---|---|---|
| 2013-2017 | ~8,900 | crypto_parsed_2013_2017 (url tervalidasi) |
| 2018-2020 | ~95 | cryptopanic_public salvage (tanpa url, tipis - hampir tidak ada liputan di data mentah) |
| 2021-2024 | ~11,700 | cryptopanic_public salvage (tanpa url) |
| 2025-2026 | ~47,000 | cryptocompare (url tervalidasi) |

Catatan: 2018-2020 tetap sangat tipis liputannya karena di data mentah
memang nyaris tidak ada entri sama sekali untuk periode itu (lihat tabel
sumber-per-tahun di awal analisis) - bukan karena difilter kelewat ketat.

### Kolom untuk membedakan tingkat kepercayaan data

- `url` terisi + `source_db` in (`crypto_parsed_2013_2017`, `cryptocompare`) -> link sudah diverifikasi hidup (bukan 404/removed)
- `url` kosong + `source_db` == `cryptopanic_public` -> hasil salvage 2018-2024, TIDAK ada URL untuk diverifikasi, kualitas lebih rendah, gunakan dengan hati-hati (atau exclude kalau butuh data yang sepenuhnya terverifikasi)

## Fitur Sentimen Harian (dari bitcoin_sentiments_21_24.csv)

Sumber: `bitcoin_sentiments_21_24.csv` (11,295 baris, 2021-11-05 s/d 2024-09-12),
feed berita/pasar ber-timestamp dengan skor sentimen per event.

- Duplikat (tanggal+deskripsi sama) dibuang: 2
- Baris yang benar-benar menyebut Bitcoin/BTC: 7,347 / 11,293
  (65.1%). Sisanya soal crypto/regulasi umum
  (tetap dipakai untuk sentimen pasar umum, dipisah di kolom sendiri).

**Hasil: 887 baris (satu baris per tanggal)** -> `data/bitcoin_sentiment_daily.csv`

Kolom:
| Kolom | Keterangan |
|---|---|
| date | tanggal (join key ke data harga / news_bitcoin_clean.csv) |
| sentiment_mean | rata-rata skor sentimen semua event hari itu (termasuk crypto umum) |
| sentiment_count | jumlah event hari itu |
| btc_sentiment_mean | rata-rata skor sentimen event yang eksplisit menyebut Bitcoin/BTC (NaN jika tidak ada) |
| btc_sentiment_count | jumlah event yang menyebut Bitcoin/BTC hari itu |

Ini file terpisah (bukan menyatu ke `news_bitcoin_clean.csv`) karena skemanya
beda: yang satu katalog judul+URL per artikel, yang ini fitur numerik
per-tanggal. Gabungkan lewat `pd.merge(..., on='date', how='left')` saat
membangun dataset training.

## Percobaan Backfill GDELT untuk Gap 2018-2020 (dihentikan, TIDAK dipakai)

Dicoba menambal gap 2018-2020 (lihat bagian Salvage) pakai GDELT DOC 2.0 API
(sumber berita global gratis, cakupan sejak ~2017, kasih judul+URL+tanggal asli).

Hasil: GDELT menerapkan rate-limit yang tidak stabil ke jaringan ini - kecepatan
turun dari ~5 menit/hari jadi ~3 jam/hari seiring waktu berjalan, bukan karena
kesalahan script (sudah pakai jeda antar-request + retry/backoff + cooldown).
Diperkirakan perlu berbulan-bulan untuk cakupan penuh 2018-2020 (1.096 hari).

**Dihentikan setelah 12/1.096 hari (2018-01-01 s/d 2018-01-12), ~3.000 baris
mentah tersimpan di `data/news_gdelt_gap.csv` TAPI BELUM difilter (Bitcoin-primacy,
spam, dedup) dan BELUM digabung ke `news_bitcoin_clean.csv`.** File ini disimpan
untuk referensi/lanjutan di masa depan, bukan bagian dari dataset final.

Kesimpulan: keterbatasan data 2018-2020 (lihat tabel di bagian Salvage) tetap
berlaku. Dataset final yang dipakai adalah `news_bitcoin_clean.csv` (67,650 baris)
dan `bitcoin_sentiment_daily.csv`, tanpa tambahan dari GDELT.
