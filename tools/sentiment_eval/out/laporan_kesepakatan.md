# Laporan kesepakatan: label manual vs pemberi skor otomatis

Gold: 4620 judul berlabel pada 1000 hari (2023-03-11 sampai 2026-04-29). Rata-rata label 2,04, SD 3,46; 27% negatif, 1% nol, 72% positif. 63% judul tanpa URL (dinilai dari judul saja).

Selang 95% adalah bootstrap per hari. Satu penilai (Anda), sehingga batas atas kesepakatan yang mungkin dicapai belum diketahui (butuh label ulang buta untuk kappa intra-penilai).

## Ringkasan tingkat hari

| Pemberi skor | Satuan | n | Spearman [95%] | QWK [95%] | kappa 3 kelas | MAE | bias | MAE tanpa bias |
|---|---|---|---|---|---|---|---|---|
| haiku_v1 | day | 525 | 0,68 [0,62; 0,73] | 0,57 [0,52; 0,61] | 0,33 | 2,21 | 0,23 | 2,19 |
| sonnet_v2 | day | 525 | 0,64 [0,58; 0,69] | 0,53 [0,47; 0,58] | 0,30 | 1,65 | -1,27 | 1,23 |
| notebook | day | 1000 | 0,51 [0,45; 0,55] | 0,46 [0,41; 0,51] | 0,28 | 2,48 | 0,36 | 2,44 |

## Label manual per periode dan dasar penilaian

Pemisah: pengembangan < 2025-01-01 <= uji. Prompt dikunci dari pengembangan; uji dilihat sekali.

| Periode | Dasar | Judul | Hari | Rata-rata | SD | % negatif | % nol | % positif |
|---|---|---|---|---|---|---|---|---|
| pengembangan | judul | 2827 | 650 | 2,13 | 3,44 | 23% | 1% | 76% |
| pengembangan | judul+isi | 63 | 35 | 0,92 | 2,93 | 38% | 2% | 60% |
| uji | judul+isi | 1730 | 346 | 1,93 | 3,50 | 32% | 1% | 67% |

## Kesepakatan per periode (rata-rata prompt, tingkat hari)

n adalah jumlah hari yang punya skor otomatis; hari tanpa skor tidak dihitung.

| Periode | Pemberi skor | n hari | Spearman [95%] | QWK [95%] | kappa 3 kelas | MAE | bias |
|---|---|---|---|---|---|---|---|
| pengembangan | haiku_v1 | 179 | 0,68 [0,58; 0,76] | 0,47 [0,40; 0,54] | 0,31 | 2,42 | 0,67 |
| pengembangan | sonnet_v2 | 179 | 0,60 [0,49; 0,69] | 0,46 [0,35; 0,56] | 0,26 | 1,46 | -1,09 |
| pengembangan | notebook | 654 | 0,57 [0,51; 0,62] | 0,52 [0,46; 0,58] | 0,35 | 2,31 | 0,51 |
| uji | haiku_v1 | 346 | 0,69 [0,62; 0,75] | 0,61 [0,55; 0,67] | 0,34 | 2,10 | -0,01 |
| uji | sonnet_v2 | 346 | 0,67 [0,60; 0,73] | 0,55 [0,49; 0,61] | 0,31 | 1,76 | -1,36 |
| uji | notebook | 346 | 0,38 [0,28; 0,47] | 0,34 [0,26; 0,43] | 0,15 | 2,81 | 0,10 |

## Per prompt (tingkat hari)

| Pemberi skor | Satuan | Prompt | Spearman | QWK | bias |
|---|---|---|---|---|---|
| haiku_v1 | day | pemahaman | 0,68 | 0,47 | -0,27 |
| haiku_v1 | day | detail | 0,66 | 0,60 | 0,15 |
| haiku_v1 | day | bullbear | 0,65 | 0,54 | 0,80 |
| sonnet_v2 | day | pemahaman | 0,65 | 0,54 | -1,29 |
| sonnet_v2 | day | detail | 0,66 | 0,58 | -1,05 |
| sonnet_v2 | day | bullbear | 0,50 | 0,36 | -1,46 |
| notebook | day | pemahaman | 0,50 | 0,41 | 0,05 |
| notebook | day | detail | 0,51 | 0,48 | 0,27 |
| notebook | day | bullbear | 0,46 | 0,41 | 0,77 |
