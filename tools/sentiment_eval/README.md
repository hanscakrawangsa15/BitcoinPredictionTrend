# Skor ulang dan analisis kesepakatan

Membandingkan label manual (`news_labeled_manual.csv`) dengan FinBERT, Haiku 4.5 (prompt v1) dan Sonnet 5.5 (prompt v2).
Prompt diekstrak dari notebook (`make_prompts.py` -> `prompts.json`), tidak diketik ulang. Hasil ada di `out/`.

```bash
cd tools/sentiment_eval
PY=../../webapp/.venv/bin/python
export ANTHROPIC_API_KEY=...        # ketik sendiri di terminal ini; jangan ditempel ke chat

# 0. hitung dulu panggilan dan token, tanpa memanggil apa pun
$PY score.py --scorer sonnet_v2 --unit day --dry-run

# 1. pilot 30 hari (hari yang sama untuk semua pemberi skor)
$PY score.py --scorer haiku_v1  --unit day --limit-days 30
$PY score.py --scorer sonnet_v2 --unit day --limit-days 30
$PY analyze.py

# 2. penuh per hari (525 hari); jalankan ulang bila terhenti, hanya mengisi yang belum ada
$PY score.py --scorer haiku_v1  --unit day
$PY score.py --scorer sonnet_v2 --unit day

# 3. per judul (satuan yang sama dengan label Anda; jauh lebih banyak panggilan)
$PY score.py --scorer haiku_v1  --unit headline
```

FinBERT berjalan lokal dan butuh `torch` dan `transformers` (belum terpasang), serta unduhan model ProsusAI/finbert sekitar 440 MB:

```bash
../../webapp/.venv/bin/pip install transformers
../../webapp/.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
$PY score.py --scorer finbert --unit headline
```

Tes: `../../webapp/.venv/bin/python -m pytest -q tests`
