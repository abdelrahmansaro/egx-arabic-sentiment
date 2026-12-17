# Does Language Matter? Arabic vs. Translation-Based Sentiment and EGX Stock Returns

Bachelor thesis project (B.Sc. Business Informatics, German International University Berlin), supervised by Prof. Dr. Martin Walther.

**Website:** [EGX Sentiment Lab](https://abdelrahmansaro.github.io/egx-arabic-sentiment/), an interactive view of the results.

**Question:** do native Arabic NLP models read Egyptian financial news better than translating it to English and scoring it with FinBERT, and does that sentiment explain stock returns on the Egyptian Exchange (EGX)?

| Route | Pipeline |
|---|---|
| A: native Arabic | CAMeLBERT-DA sentiment model, scored directly on the Arabic text |
| B: translation | opus-mt-ar-en (Arabic → English) + FinBERT |
| M: mix | mean of the standardised A and B scores |

The scores feed an **event study**: abnormal returns and abnormal volume around news days vs. matched no-news days, then out-of-sample tests per route.

## Key results (preliminary, December 2026)
- **News days carry larger moves:** +0.49 pp in absolute abnormal return on 11,460 matched news days. The abnormal return builds up before the news (+0.80 pp over days −5 to −1) and reverses after (−1.10 pp over days 1 to 21).
- **The routes read the same headline differently:** same label on 58.5% of headlines, Cohen's κ = 0.15.
- **No route predicts returns out of sample**, and no strategy survives an assumed 0.6% round-trip cost.

![Event profile](results/event_profile.png)

Full numbers: [`results/summary.md`](results/summary.md).

## Repository layout
| Folder | Contents |
|---|---|
| `scraping/` | Collectors for Arabic EGX news (Mubasher and other sources), cleaning and headline dataset building |
| `pipeline/` | Research pipeline, steps 01–09: events → prices → panel → news vs. no-news → translate & score → label evaluation → sentiment event study → event profile → strategy test |
| `notebooks/` | Google Colab notebooks for running the pipeline and the transformer models on GPU |
| `results/` | Current results: summary table and figures |
| `app.py`, `src/` | Demo app: paste an Arabic headline and see how both routes read it |
| `tests/`, `examples/` | Unit tests and invented sample headlines |
| `data/` | Small samples and reports (hand-labelling sample, trading calendar, coverage, cleaning report). The full scraped dataset (~100 MB) is not in the repo. |
| `docs/` | Exposé and proposal highlights |
| `website/` | Source of the EGX Sentiment Lab site (static HTML, published from the `gh-pages` branch). Run locally: `python3 -m http.server` in this folder |

## Methods
- Event study with CAR(1,2), CAR(3,5), CAR(10,21) and a day −5…+21 profile of abnormal returns and volume
- Matched no-news control days, cross-sectional regressions
- Classifier evaluation on a hand-labelled sample: accuracy, macro-F1, MCC per route
- Purged, embargoed walk-forward validation (no look-ahead) and a long-short strategy test net of transaction costs
- Synthetic-data test suite (`pipeline/run_all_synthetic.sh`) that plants known effects and checks they are recovered

## Try the demo
```bash
pip install -r requirements.txt   # models download on first run, about 1.2 GB
python app.py                     # http://127.0.0.1:7860
```

## Run the pipeline
```bash
cd pipeline
pip install -r requirements.txt
bash run_all_synthetic.sh        # end-to-end check on synthetic data
```
See `pipeline/README.md` for the run order on real data.

## Stack
Python · pandas · statsmodels · scikit-learn · Hugging Face Transformers (CAMeLBERT, opus-mt, FinBERT) · Gradio · Playwright / requests for scraping · Google Colab

Status: thesis in progress (2026).
