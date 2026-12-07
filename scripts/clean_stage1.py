"""
Stage 1 cleaning for news_combined.csv:
- Keep only rows whose title is genuinely about Bitcoin (not other altcoins/NFT/social spam)
- Keep only rows that have a real article URL (no URL = can't verify / not a real article)
- Decode HTML entities, strip stray whitespace
- Drop exact/near duplicate rows (same URL, or same normalized title+date)
- Sort by date

Output: data/news_bitcoin_stage1.csv (pre link-check)
        data/cleaning_report.md (stats)
"""
import html
import re
import pandas as pd

SRC = "data/news_combined.csv"
OUT_CSV = "data/news_bitcoin_stage1.csv"
REPORT = "data/cleaning_report.md"

BTC_RE = re.compile(r"bitcoin|btc\b", re.IGNORECASE)

df = pd.read_csv(SRC, low_memory=False)
n_total = len(df)

has_url = df["url"].notna() & df["url"].str.strip().ne("")
is_btc = df["title"].str.contains(BTC_RE, regex=True, na=False)

kept = df[has_url & is_btc].copy()
dropped_no_url = int((~has_url).sum())
dropped_not_btc_but_has_url = int((has_url & ~is_btc).sum())
dropped_not_btc_no_url = int((~has_url & ~is_btc).sum())

# --- Clean text fields ---
def clean_title(t: str) -> str:
    t = html.unescape(t)
    t = t.replace("\r", " ").replace("\n", " ")
    t = re.sub(r"\s+", " ", t).strip()
    return t

kept["title"] = kept["title"].map(clean_title)
kept["url"] = kept["url"].str.strip()
kept["source"] = kept["source"].str.strip()

# drop rows where title became empty after cleaning
before = len(kept)
kept = kept[kept["title"].str.len() > 0]
dropped_empty_title = before - len(kept)

# --- Deduplicate ---
before = len(kept)
kept = kept.drop_duplicates(subset=["url"], keep="first")
dedup_url = before - len(kept)

kept["_norm_title"] = kept["title"].str.lower().str.strip()
before = len(kept)
kept = kept.drop_duplicates(subset=["date", "_norm_title"], keep="first")
dedup_title_date = before - len(kept)
kept = kept.drop(columns=["_norm_title"])

# sanity: url must look like http(s)
before = len(kept)
kept = kept[kept["url"].str.match(r"^https?://", na=False)]
dropped_bad_url_scheme = before - len(kept)

kept = kept.sort_values("date").reset_index(drop=True)

kept.to_csv(OUT_CSV, index=False)

with open(REPORT, "w") as f:
    f.write(f"""# Laporan Pembersihan Data (Stage 1)

Sumber: `{SRC}` ({n_total:,} baris)

## Baris yang dibuang

| Alasan | Jumlah |
|---|---|
| Tidak punya URL (tidak bisa diverifikasi sebagai artikel asli) | {dropped_no_url:,} |
| Punya URL tapi judul bukan tentang Bitcoin (altcoin/NFT/dll) | {dropped_not_btc_but_has_url:,} |
| Tidak punya URL dan bukan tentang Bitcoin | {dropped_not_btc_no_url:,} |
| Judul kosong setelah dibersihkan | {dropped_empty_title:,} |
| Duplikat URL | {dedup_url:,} |
| Duplikat judul (tanggal + judul sama) | {dedup_title_date:,} |
| URL dengan skema tidak valid (bukan http/https) | {dropped_bad_url_scheme:,} |

## Hasil Stage 1

{len(kept):,} baris tersisa dari {n_total:,} baris awal ({len(kept)/n_total*100:.1f}%).

Rentang tanggal: {kept['date'].min()} s/d {kept['date'].max()}

Selanjutnya: setiap URL akan dicek hidup/mati (Stage 2) sebelum menjadi dataset final.
""")

print(f"Stage 1 done: {len(kept):,} rows kept -> {OUT_CSV}")
print(f"Report -> {REPORT}")
