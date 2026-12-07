"""
Salvage usable Bitcoin headlines from the 2018-2024 gap.

The only source covering 2018-2024 in the raw data is `cryptopanic_public`,
which has NO url column and is a mix of (a) real news headlines pulled into
the CryptoPanic feed and (b) raw tweets/social posts (RT @, hashtags,
@mentions, mid-sentence truncation with "...").

We cannot verify links for this source (there are none), so this tier is
lower-confidence than the rest of the dataset. We keep it as separate rows
(source_db stays 'cryptopanic_public', url stays empty) so it can be
filtered out downstream if needed. Rules:

1. Drop retweets (title starts with "RT @") - reposts, not original headlines
2. Drop titles containing "@mentions" - social-media addressing, not headlines
3. Drop titles truncated mid-sentence (ending in an ellipsis)
4. Clean text: decode HTML entities, strip hashtags' "#" (keep the word),
   collapse whitespace/newlines, strip leading emoji/symbol junk
5. Apply the same spam/promo and Bitcoin-primacy filters as stage1b
6. Dedupe
"""
import html
import re
import pandas as pd

SRC = "data/news_combined.csv"
OUT_CSV = "data/news_bitcoin_salvage_2018_2024.csv"
REPORT = "data/cleaning_report.md"

YEARS = [str(y) for y in range(2018, 2025)]

df = pd.read_csv(SRC, low_memory=False)
df["year"] = df["date"].str[:4]
sub = df[(df["source_db"] == "cryptopanic_public") & (df["year"].isin(YEARS))].copy()
n_start = len(sub)

# 1. drop retweets
is_rt = sub["title"].str.contains(r"^RT @", na=False)
sub = sub[~is_rt]
dropped_rt = int(is_rt.sum())

# 2. drop @mentions (social addressing)
has_mention = sub["title"].str.contains(r"@\w", na=False)
sub = sub[~has_mention]
dropped_mention = int(has_mention.sum())

# 3. drop truncated mid-sentence
is_truncated = sub["title"].str.contains(r"…$|\.\.\.$", regex=True, na=False)
sub = sub[~is_truncated]
dropped_truncated = int(is_truncated.sum())


# 4. clean text
def clean_title(t: str) -> str:
    t = html.unescape(t)
    t = t.replace("\r", " ").replace("\n", " ")
    t = re.sub(r"#(\w)", r"\1", t)  # #Bitcoin -> Bitcoin
    t = re.sub(r"[\U0001F000-\U0001FFFF☀-➿️‍]", "", t)  # strip emoji
    t = re.sub(r"^[^\w(\"']+", "", t)  # strip leading junk symbols
    t = re.sub(r"\s+", " ", t).strip()
    return t


sub["title"] = sub["title"].map(clean_title)
before = len(sub)
sub = sub[sub["title"].str.len() >= 15]
dropped_too_short = before - len(sub)

# 5. Bitcoin relevance + spam/promo + primacy filter (same rules as stage1b)
BTC_RE = re.compile(r"\b(?:bitcoin(?!\s*(?:cash|gold|sv|diamond))|btc)\b", re.IGNORECASE)
OTHER_RE = re.compile(
    r"\b(ethereum|eth|xrp|ripple|solana|sol|dogecoin|doge|cardano|ada|"
    r"shiba\s*inu|shib|litecoin|ltc|polkadot|chainlink|avalanche|avax|"
    r"polygon|matic|tron|trx|bnb|binance coin|pepe|floki|bonk|"
    r"near protocol|\bnear\b|aptos|\bapt\b|\bsui\b|arbitrum|\barb\b|"
    r"optimism|\bop\b|uniswap|\buni\b|toncoin|\bton\b|stellar|\bxlm\b|"
    r"monero|\bxmr\b|algorand|\balgo\b|cosmos|\batom\b|injective|\binj\b|"
    r"\bsei\b|render|\brndr\b|worldcoin|\bwld\b|celestia|\btia\b|\bpyth\b|"
    r"jupiter|\bjup\b|hedera|\bhbar\b|hyperliquid|\bhype\b|"
    r"bitcoin\s*(?:cash|gold|sv|diamond)|\bbch\b|\bbsv\b|\bbtg\b)\b",
    re.IGNORECASE,
)
SPAM_PATTERNS = {
    "casino_gambling": r"\b(casino|free spins|gambling|sportsbook|bet(?:ting)? (?:now|site|platform))\b",
    "airdrop_presale": r"\b(airdrop|pre-?sale|whitelist spot|ico launch|token sale)\b",
    "cloud_mining": r"cloud mining",
    "sponsored_pr": r"\b(sponsored|partner content|press release|paid partnership|advertorial)\b",
    "promo_listicle": r"^(top \d+|best \d+|\d+ best|\d+ top).{0,120}\b(buy|coins?|altcoins?|presale|invest|roi|x\b)",
    "yield_promo": r"\b(stake .* (to )?earn|apy\b|earn free|double rewards|claim your|giveaway)\b",
}

is_btc = sub["title"].str.contains(BTC_RE, na=False)
sub = sub[is_btc]
dropped_not_btc = before - dropped_too_short - len(sub)

spam_mask = pd.Series(False, index=sub.index)
spam_counts = {}
for name, pat in SPAM_PATTERNS.items():
    m = sub["title"].str.contains(pat, case=False, regex=True, na=False)
    spam_counts[name] = int(m.sum())
    spam_mask |= m
sub = sub[~spam_mask]


def bitcoin_is_primary(title: str) -> bool:
    other_m = OTHER_RE.search(title)
    if other_m is None:
        return True
    btc_m = BTC_RE.search(title)
    if btc_m is None:
        return False
    return btc_m.start() <= other_m.start()


primary_mask = sub["title"].map(bitcoin_is_primary)
dropped_altcoin_primary = int((~primary_mask).sum())
sub = sub[primary_mask]

# dedupe
before = len(sub)
norm = sub["title"].str.lower().str.strip()
sub = sub[~norm.duplicated()]
dedup_count = before - len(sub)

sub = sub.drop(columns=["year"]).sort_values("date").reset_index(drop=True)
sub.to_csv(OUT_CSV, index=False)

with open(REPORT, "a") as f:
    f.write(f"""
## Salvage 2018-2024 (dari cryptopanic_public, TANPA URL - tidak bisa diverifikasi link)

Input: {n_start:,} baris cryptopanic_public tahun 2018-2024

| Alasan dibuang | Jumlah |
|---|---|
| Retweet (RT @) | {dropped_rt:,} |
| Menyebut @akun (postingan medsos, bukan headline) | {dropped_mention:,} |
| Terpotong di tengah kalimat (diakhiri "...") | {dropped_truncated:,} |
| Judul terlalu pendek setelah dibersihkan | {dropped_too_short:,} |
| Bukan tentang Bitcoin | {dropped_not_btc:,} |
| Spam/iklan (casino/presale/cloud mining/sponsored/staking-APY) | {int(spam_mask.sum()):,} |
| Sebenarnya tentang koin lain (Bitcoin cuma disebut sambil lalu) | {dropped_altcoin_primary:,} |
| Duplikat | {dedup_count:,} |

**Hasil: {len(sub):,} baris** -> `{OUT_CSV}`

PENTING: baris ini TIDAK punya URL (sumber aslinya memang tidak menyimpan link),
jadi tidak bisa diverifikasi hidup/mati seperti data lainnya. Kualitasnya
lebih rendah dari data 2013-2017 dan 2025-2026 yang sudah tervalidasi link-nya.
Bisa dibedakan lewat kolom `source_db == 'cryptopanic_public'` dan `url` kosong.
""")

print(f"Salvage done: {len(sub):,} rows (from {n_start:,}) -> {OUT_CSV}")
print("spam breakdown:", spam_counts)
