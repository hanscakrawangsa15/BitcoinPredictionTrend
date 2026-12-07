# Bitcoin Trend

🇬🇧 English · [🇮🇩 Bahasa Indonesia](README.id.md)

**Predicting Bitcoin's daily direction with an LSTM, LLM-derived news sentiment, and the Fear and Greed Index, with an evaluation that does not flatter the result.**

This repository holds the code, data, and web app of the undergraduate thesis *A Bitcoin Price Trend Prediction System Based on LSTM with LLM-Based News Sentiment and the Fear and Greed Index* (Department of Information Systems, Institut Teknologi Sepuluh Nopember, ITS). The question is simple: does news sentiment help an LSTM guess whether Bitcoin will go up or down tomorrow? The answer is honest and strict: **on this data, no, not demonstrably.** The value of the project lies in its evaluation protocol, not in an accuracy claim.

> **Not investment advice.** The system's output is no better than random guessing and must not be used as a trading signal.

## Screenshots

The web app, with a dark-and-gold theme, price charts, and a three-dimensional background built with three.js. The interface is in Indonesian. The data shown is the sample data included in this repository, with the latest close on 22 October 2026.

<p align="center">
  <img src="docs/images/beranda-splash.png" alt="Bitcoin Trend splash screen" width="100%">
</p>

| | |
|---|---|
| ![Home](docs/images/beranda.png) | ![Price direction forecast](docs/images/prediksi.png) |
| **Home:** closing price, news sentiment, Fear & Greed | **Direction forecast** across nine horizons (1 to 35 days) |
| ![Price chart](docs/images/grafik.png) | ![Retrospective](docs/images/retrospektif.png) |
| **Price chart** with MA, Bollinger bands, RSI, and MACD | **Retrospective:** a day-by-day replay on the test set |
| ![Research results](docs/images/riset.png) | ![Methodology](docs/images/metodologi.png) |
| **Research results:** Model A to F ablation, multi-seed, significance, backtest | **Methodology:** how the data, models, and evaluation are built |

<p align="center">
  <img src="docs/images/beranda-ponsel.png" alt="Mobile view" width="280"><br>
  <sub>Mobile view</sub>
</p>

## Key findings

| Question | Result |
|---|---|
| Are the LLM sentiment scores consistent? | Yes. Inter-prompt weighted kappa 0.842 to 0.897 on 1,826 days with news |
| Do they agree with human judgment? | Moderately. Weighted kappa 0.487 on 654 manually labeled days; FinBERT 0.325, CryptoBERT 0.031 |
| Does sentiment improve prediction? | Not detected. Averaged over 10 seeds, Model F (all features) vs Model C (technical only) differs by −1.0 F1 points; none of 15 Wilcoxon-Holm tests is significant |
| How good are the models? | Around chance-level AUC (0.488 to 0.521); walk-forward 0.506 |
| Backtest over 433 test days | Model F −1.47% (−4.65% after costs) vs Buy and Hold −20.56%; not different from random signals (p = 0.36) |
| Do users understand the explanations? | Not demonstrated. SUS 62.9 (n = 30), objective comprehension 1.9 out of 6 |

A single seed can show a +9.54 point F1 gain for sentiment, which disappears across 10 seeds. That is the core contribution of this work: multi-seed evaluation, a frozen decision threshold, a shuffled-label control, block bootstrap, walk-forward validation, and permutation tests.

## Which model does the site run?

The web app serves **Model F**, the full integrated system: 13 features combining technical indicators, LLM news sentiment, and the Fear and Greed Index, fed to the LSTM (2 layers × 64 units, 20-day window). It is used because it is the system the thesis set out to build, **not because it was shown to be the best model.** The ablation study (Models A to F) found no model reliably better than another:

| Comparison (test set, 433 days) | Result |
|---|---|
| Model F vs Model C (technical only), reference seed | +9.54 F1 points, which looks like a gain |
| The same comparison averaged over 10 seeds | −1.0 F1 points, so the gain disappears |
| AUC, F vs C | 0.495 vs 0.488; difference interval [−0.014; +0.110] |
| McNemar test, F vs C | p = 0.839 |
| Pairwise Wilcoxon-Holm tests (15 pairs) | none significant |

The decision threshold (0.4768) is frozen from the validation set and is the same for every model, so the "UP" / "DOWN" label is judged against that threshold, not against 50%.

## Backtest results

Long-only strategy over the 433-day test period (the test set runs 2 February 2025 to 29 April 2026, minus the 20-day input window), which was a falling market. Transaction cost is an assumed 0.15% per side.

| Strategy | Return, no cost | Return, after cost |
|---|---|---|
| **Model F** (reference seed) | −1.47% | −4.65% |
| Buy and Hold | −20.56% | −20.68% |
| Model F, probability averaged over 10 seeds | n/a | −17.87% (median per seed −16.49%) |

Read this carefully:

- Model F lost less than Buy and Hold only because it spent part of a falling market out of the position. The gap is **not significantly different from random signals with the same pattern** (p = 0.36).
- It rests on a single seed, a single period, and about 11 round trips, so it is not evidence of predictive skill.
- Averaging the 10 seeds removes most of the advantage (−17.87% after costs), which matches the ablation result above.

## How it works

```
News (GDELT, CoinDesk)  ───►  Sentiment score −10..+10 (Claude Haiku 4.5, zero-shot, 3 prompts) ─┐
Prices & metrics (Coin Metrics) ► 11 technical indicators                                       ├─► LSTM 2×64, 20-day window ─► P(up) ─► explanation
Fear and Greed Index  ──────►  scaled 0..1                                                      ─┘     (13 features, Models A–F)      (occlusion + LLM + validator)
```

- **Models A to F** test combinations of technical features, sentiment, and FGI (an ablation study), each trained with 10 seeds.
- **Human validation** of the sentiment scores: 654 manually labeled days, a blind re-label, two guest raters, and FinBERT and CryptoBERT as comparators.
- **Explanation layer** uses occlusion attribution, an LLM-written narrative, and a numeric validator, with a template fallback.

## Repository layout

| Folder | Contents |
|---|---|
| `notebooks/` | Main notebook: data collection, sentiment, Model A–F training, evaluation, and backtesting |
| `scripts/` | Data pipeline (news cleaning, GDELT, daily sentiment) and model modules |
| `data/` | Clean data and results: news, daily sentiment, manual labels, price metrics, model artifacts |
| `tools/` | Manual labeling tool (`labeler`) and score-agreement evaluation (`sentiment_eval`) |
| `analysis/` | SUS and comprehension questionnaire analysis |
| `webapp/` | Prediction web app (FastAPI), tests, and deployment configuration |
| `docs/` | Design and implementation plans for the web app, and README images |

## Quick start

### Web app

```bash
cd webapp
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements-dev.txt
echo 'ANTHROPIC_API_KEY=...' > .env            # not tracked by git
python -m app.jobs --prices-only               # prices and charts only, no model and no API key
uvicorn app.main:app --port 8000               # http://127.0.0.1:8000
```

Full predictions need the model artifacts in `data/model_artifacts/`; details are in [webapp/README.md](webapp/README.md).

### Re-running the research

```bash
pip install -r scripts/model/requirements.txt
jupyter lab notebooks/Tugas_Akhir_Hans_Bitcoin_Prediction_Trend.ipynb
```

The notebook was originally run on Google Colab, so the Drive paths in the first cells need adjusting for a local run. Sentiment scores are cached (`data/sentiment_cache*.csv`), so results can be replicated without calling the LLM again. Claude Haiku 4.5 is a legacy model, with retirement no earlier than 15 October 2026.

### Tests

```bash
cd webapp && pytest && npm install && npm run test:js
```

## Data and privacy

- Raw questionnaire data and respondent identities are **not** included, only aggregate results.
- The manual labels are the researcher's ratings of news headlines; the headlines come from public sources.
- Large files (`data/news_combined.csv`, `data/model_artifacts/`) can be moved to Git LFS before uploading.

## Model and data licensing notes

- FinBERT (`ProsusAI/finbert`) is licensed CC BY-NC-SA 4.0 and CryptoBERT (`ElKulako/cryptobert`) is MIT; both are used only as comparators.
- The code and documentation are released under the [MIT license](LICENSE). That license does not cover news headlines or third-party data (GDELT, CoinDesk, Coin Metrics, Fear and Greed Index), which remain subject to their sources' terms.

## License

MIT. See [LICENSE](LICENSE).

## Citation

If you use this repository, please cite the thesis: Hans Christian Cakrawangsa, *A Bitcoin Price Trend Prediction System Based on LSTM with LLM-Based News Sentiment and the Fear and Greed Index* (Indonesian title: *Sistem Prediksi Tren Harga Bitcoin Berbasis LSTM dengan Integrasi Sentimen Berita Berbasis LLM dan Fear and Greed Index*), Institut Teknologi Sepuluh Nopember, 2026.
