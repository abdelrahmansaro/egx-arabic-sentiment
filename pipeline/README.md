# EGX thesis pipeline: run order

Put these files in your `egx_thesis` folder next to `headlines_clean.csv` (the output of your `build_headline_dataset.py`),
activate the venv, `pip install -r requirements.txt`. Each script has a long docstring at the top that says what it does and why:
read it before you run it, you will be asked about these choices.

| Step | Command | Result |
|---|---|---|
| 1 | `python 02_download_prices.py` | `prices/<T>.csv`, `prices/_EGX30.csv`, `price_coverage.csv`, `trading_calendar.csv` (needs internet) |
| 2 | `python 01_prepare_events.py` | `events.csv`, `cleaning_report.txt` (the report goes into the data chapter) |
| 3 | `python 03_build_panel.py --cross-section` | `panel_events.csv`: abnormal returns for news days and matched no-news days; `match_quality.csv` |
| 4 | `python 04_news_vs_nonews.py` | RQ1: do news days differ from matched no-news days? (`results/`) |
| 5 | `python 05_translate_and_score.py --sample` | `labelling_sample.csv`: label about 800 texts by hand (pos / neg / neu) |
| 6 | `python 05_translate_and_score.py --limit 200`, then without `--limit` | `scores.csv`: Route A and Route B scores (needs the models, runs for a while, resumable) |
| 7 | `python 06_evaluate_labels.py` | accuracy, macro-F1, MCC per route on your labels; disagreements for RQ5 |
| 8 | `python 07_sentiment_event_study.py` | RQ2 to RQ4: regressions, walk-forward test with embargo, route comparison |

Steps 1 to 4 are what must be done this week. Steps 5 to 8 can follow.

## Testing without real data
`bash run_all_synthetic.sh` builds fake data with planted effects, runs steps 1 to 8 with fake models (`--dry-run`) and checks
that the planted effects are recovered and that the event-day rule, the no-look-ahead window and the CAR arithmetic are right.
It passed when I ran it. It uses its own folder `synth_run/`.

## What was and was not tested
- Tested on synthetic data: steps 2 to 4, 7, 8, and the dry-run version of 6. Passed.
- Not tested, because the sandbox has no internet: the real Yahoo download (step 1) and the real language models (step 6). Run `--only COMI` and `--limit 200` first and look at the output.
- Yahoo symbols: default is `<TICKER>.CA`. If a ticker is missing, add it to `ticker_map.csv` (`ticker,yahoo`) or save a file by hand in `manual_prices/<TICKER>.csv` (see the docstring of step 1).
- The model names in `05_translate_and_score.py` are the usual public ones. Check that they exist and write the exact names in the thesis.


## Added after the 22 Oct meeting (return-based design, three RQs)
* `03_build_panel.py`: windows CAR(1,2), CAR(3,5), CAR(10,21) plus the day -5...+21 profile of abnormal returns (`ar_*`) and abnormal volume (`av_*`), `pre_car5`, `ar_m1`.
* `01_prepare_events.py`: new topic `price_commentary` (technical-analysis articles written after a price move).
* `07_sentiment_event_study.py`: RQ2 - does sentiment matter (regressions per window), then which route (A native, B translated, M mix) predicts best out of sample (purged + embargoed walk-forward; embargo counts from the window end).
* `08_event_profile.py`: RQ1 - treated-minus-control profile, peak day, skew/negativity, attention ("news follows price") check.
* `09_strategy_test.py`: RQ3 - long-short / long-only per route and window, net of an ASSUMED round-trip cost (`--cost`, default 0.6%, verify).
Order on real data: 01, 02 --offline, 03 --cross-section, 04, 08, 05 (score), 07, 09.

## Added after the code check (December 2026)
* `make_proxy_index.py`, `03_build_panel.py`: set `EGX_RET_CLEAN=0.21` to remove returns beyond ±21% before the index and the betas, as in the reported results. Without it, no cleaning is applied.
* `07_sentiment_event_study.py`: Holm and Bonferroni corrected p-values.
* `09_strategy_test.py`: route M is standardised on earlier events only (removes a look-ahead), entry and exit days are written to the output.
