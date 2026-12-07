"""
Stage 3: merge link-check results into stage1 data, drop confirmed-dead links,
and write the final clean dataset.
"""
import pandas as pd

STAGE1 = "data/news_bitcoin_stage1b.csv"
LINKCHECK = "data/linkcheck_results.csv"
OUT_CSV = "data/news_bitcoin_clean.csv"
REPORT = "data/cleaning_report.md"

df = pd.read_csv(STAGE1, low_memory=False)
lc = pd.read_csv(LINKCHECK, low_memory=False)

# if a url was checked more than once (resume), keep the last result
lc = lc.drop_duplicates(subset=["url"], keep="last")

merged = df.merge(lc[["url", "status", "classification"]], on="url", how="left")

dead_mask = merged["classification"].isin(["dead", "dead_soft404"])
missing_check = merged["classification"].isna()

final = merged[~dead_mask].copy()
final = final.drop(columns=["status", "classification"])
final = final.sort_values("date").reset_index(drop=True)
final.to_csv(OUT_CSV, index=False)

class_counts = merged["classification"].value_counts(dropna=False)

with open(REPORT, "a") as f:
    f.write(f"""
## Stage 2: Pengecekan Link Hidup/Mati

Total URL dicek: {len(merged):,}

| Klasifikasi | Jumlah | Keterangan |
|---|---|---|
| alive | {class_counts.get('alive',0):,} | HTTP 200 dan tidak ada tanda halaman dihapus |
| dead | {class_counts.get('dead',0):,} | HTTP 404/410 - dibuang dari dataset final |
| dead_soft404 | {class_counts.get('dead_soft404',0):,} | HTTP 200 tapi isi halaman bilang "not found"/"removed" - dibuang |
| unverified_blocked | {class_counts.get('unverified_blocked',0):,} | HTTP 401/403/451 (situs blokir bot), TIDAK dibuang karena bukan bukti link mati |
| unverified_ratelimited | {class_counts.get('unverified_ratelimited',0):,} | Masih kena rate-limit setelah retry, TIDAK dibuang |
| unverified_unreachable | {class_counts.get('unverified_unreachable',0):,} | Timeout/error jaringan setelah retry, TIDAK dibuang |
| unverified_other | {class_counts.get('unverified_other',0):,} | Status HTTP lain, TIDAK dibuang |
| (belum dicek / hilang) | {int(missing_check.sum()):,} | Tidak sempat dicek |

## Hasil Akhir

**{len(final):,} baris** di `{OUT_CSV}` — berita Bitcoin dengan judul relevan, URL valid,
dan link terverifikasi TIDAK 404/removed.

Rentang tanggal: {final['date'].min()} s/d {final['date'].max()}
""")

print(f"Final dataset: {len(final):,} rows -> {OUT_CSV}")
print(class_counts)
