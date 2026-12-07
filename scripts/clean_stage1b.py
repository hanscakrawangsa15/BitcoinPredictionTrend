"""
Stage 1b: stricter content filter on top of stage1.

Goal (per user): dataset should be PURELY about Bitcoin itself, not spam/ads,
and not articles that are actually about other coins (including Bitcoin forks
like Bitcoin Cash/Gold/SV, which contain the word "Bitcoin" but are different
assets) with Bitcoin only mentioned in passing.

Rules, applied to data/news_bitcoin_stage1.csv:

1. Drop definite spam/promo categories regardless of topic:
   - casino / gambling promo
   - airdrop / presale / ICO / token-sale promo
   - cloud-mining ads (a well-known spam/scam genre in crypto news feeds)
   - sponsored / press-release / paid-partnership content
   - "Top N / Best N ... (buy/coins/presale/altcoin)" promo listicles
2. Bitcoin-primacy heuristic for multi-coin titles: if another coin (or a
   Bitcoin fork: Bitcoin Cash/Gold/SV/Diamond, which is NOT Bitcoin) is named
   in the title, keep the row only if real "Bitcoin/BTC" is mentioned at or
   before the first other-coin mention. This keeps genuine Bitcoin-led market
   news ("Bitcoin, Ethereum and XRP sink...") while dropping altcoin-led
   articles that just namedrop Bitcoin ("XRP Could Beat Bitcoin, Analyst
   Says...", "Bitcoin Cash Price Analysis...").

Output: data/news_bitcoin_stage1b.csv, appended report section.
"""
import re
import pandas as pd

STAGE1 = "data/news_bitcoin_stage1.csv"
OUT_CSV = "data/news_bitcoin_stage1b.csv"
REPORT = "data/cleaning_report.md"

df = pd.read_csv(STAGE1, low_memory=False)
n_start = len(df)

# --- Definite spam/promo categories ---
SPAM_PATTERNS = {
    "casino_gambling": r"\b(casino|free spins|gambling|sportsbook|bet(?:ting)? (?:now|site|platform))\b",
    "airdrop_presale": r"\b(airdrop|pre-?sale|whitelist spot|ico launch|token sale)\b",
    "cloud_mining": r"cloud mining",
    "sponsored_pr": r"\b(sponsored|partner content|press release|paid partnership|advertorial)\b",
    "promo_listicle": r"^(top \d+|best \d+|\d+ best|\d+ top).{0,120}\b(buy|coins?|altcoins?|presale|invest|roi|x\b)",
}
spam_mask = pd.Series(False, index=df.index)
spam_counts = {}
for name, pat in SPAM_PATTERNS.items():
    m = df["title"].str.contains(pat, case=False, regex=True, na=False)
    spam_counts[name] = int(m.sum())
    spam_mask |= m

after_spam = df[~spam_mask].copy()

# --- Bitcoin-primacy heuristic ---
# "bitcoin"/"btc" but NOT when it's actually a different fork coin
BTC_RE = re.compile(
    r"\b(?:bitcoin(?!\s*(?:cash|gold|sv|diamond))|btc)\b", re.IGNORECASE
)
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


def bitcoin_is_primary(title: str) -> bool:
    other_m = OTHER_RE.search(title)
    if other_m is None:
        return True
    btc_m = BTC_RE.search(title)
    if btc_m is None:
        return False
    return btc_m.start() <= other_m.start()


primary_mask = after_spam["title"].map(bitcoin_is_primary)
final = after_spam[primary_mask].copy()
dropped_altcoin_primary = int((~primary_mask).sum())

final = final.sort_values("date").reset_index(drop=True)
final.to_csv(OUT_CSV, index=False)

with open(REPORT, "a") as f:
    f.write(f"""
## Stage 1b: Filter Spam, Iklan, dan Konten Bukan-Murni-Bitcoin

Input: {n_start:,} baris (`{STAGE1}`)

### Dibuang - kategori spam/iklan pasti

| Kategori | Jumlah |
|---|---|
| Casino / judi online | {spam_counts['casino_gambling']:,} |
| Airdrop / presale / ICO promo koin lain | {spam_counts['airdrop_presale']:,} |
| Iklan cloud mining | {spam_counts['cloud_mining']:,} |
| Sponsored / press release / paid content | {spam_counts['sponsored_pr']:,} |
| Listicle promosi ("Top N coins to buy/presale") | {spam_counts['promo_listicle']:,} |
| **Total baris terkena filter spam/iklan** | **{int(spam_mask.sum()):,}** |

### Dibuang - artikel sebenarnya tentang koin lain (Bitcoin cuma disebut sambil lalu)

Aturan: kalau judul menyebut koin lain (termasuk fork "Bitcoin" yang BUKAN Bitcoin asli,
seperti Bitcoin Cash/Gold/SV/Diamond), baris hanya dipertahankan jika kata "Bitcoin/BTC"
(yang asli) muncul di posisi yang sama atau lebih awal dari sebutan koin lain tsb.

Dibuang: {dropped_altcoin_primary:,} baris (contoh: "XRP Could Beat Bitcoin...",
"Bitcoin Cash Price Analysis...", "Solana Price Prediction: ...over BTC...")

### Hasil Stage 1b

**{len(final):,} baris** tersisa dari {n_start:,} ({len(final)/n_start*100:.1f}%) -> `{OUT_CSV}`

Rentang tanggal: {final['date'].min()} s/d {final['date'].max()}
""")

print(f"Stage 1b done: {len(final):,} rows kept (from {n_start:,}) -> {OUT_CSV}")
print("spam breakdown:", spam_counts)
print("dropped altcoin-primary:", dropped_altcoin_primary)
