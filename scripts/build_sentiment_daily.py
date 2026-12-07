"""
Build a daily Bitcoin sentiment feature from bitcoin_sentiments_21_24.csv.

The source file is a timestamped market/news feed (Date, Short Description,
Accurate Sentiments) covering 2021-11-05 to 2024-09-12. About 65% of rows
explicitly mention bitcoin/btc; the rest are general crypto/regulatory blurbs
that still move the same market. We keep both but expose separate columns so
downstream modeling can choose to use only the Bitcoin-specific signal.

Output: data/bitcoin_sentiment_daily.csv, one row per date, meant to be
joined by `date` against price data or data/news_bitcoin_clean.csv. This does
NOT modify news_bitcoin_clean.csv.
"""
import re
import pandas as pd

SRC = "bitcoin_sentiments_21_24.csv"
OUT_CSV = "data/bitcoin_sentiment_daily.csv"
REPORT = "data/cleaning_report.md"

BTC_RE = re.compile(r"bitcoin|\bbtc\b", re.IGNORECASE)

df = pd.read_csv(SRC)
n_start = len(df)

before = len(df)
df = df.drop_duplicates(subset=["Date", "Short Description"])
dedup_count = before - len(df)

df["date"] = pd.to_datetime(df["Date"]).dt.date
df["is_bitcoin"] = df["Short Description"].str.contains(BTC_RE, na=False)
df = df.rename(columns={"Accurate Sentiments": "sentiment"})

daily_all = df.groupby("date")["sentiment"].agg(
    sentiment_mean="mean", sentiment_count="count"
)

btc_only = df[df["is_bitcoin"]]
daily_btc = btc_only.groupby("date")["sentiment"].agg(
    btc_sentiment_mean="mean", btc_sentiment_count="count"
)

daily = daily_all.join(daily_btc, how="left").reset_index()
daily["date"] = daily["date"].astype(str)
daily = daily.sort_values("date").reset_index(drop=True)
daily.to_csv(OUT_CSV, index=False)

with open(REPORT, "a") as f:
    f.write(f"""
## Fitur Sentimen Harian (dari bitcoin_sentiments_21_24.csv)

Sumber: `{SRC}` ({n_start:,} baris, {df['date'].min()} s/d {df['date'].max()}),
feed berita/pasar ber-timestamp dengan skor sentimen per event.

- Duplikat (tanggal+deskripsi sama) dibuang: {dedup_count:,}
- Baris yang benar-benar menyebut Bitcoin/BTC: {int(df['is_bitcoin'].sum()):,} / {len(df):,}
  ({df['is_bitcoin'].mean()*100:.1f}%). Sisanya soal crypto/regulasi umum
  (tetap dipakai untuk sentimen pasar umum, dipisah di kolom sendiri).

**Hasil: {len(daily):,} baris (satu baris per tanggal)** -> `{OUT_CSV}`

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
""")

print(f"Daily sentiment done: {len(daily):,} rows -> {OUT_CSV}")
print(daily.head())
print(daily.tail())
