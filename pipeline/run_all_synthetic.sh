#!/usr/bin/env bash
# End-to-end test on fake data (no internet, no models needed).
# Everything happens in ./synth_run so your real files are never touched.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
rm -rf "$HERE/synth_run" && mkdir -p "$HERE/synth_run" && cd "$HERE/synth_run"
export PYTHONPATH="$HERE"
python "$HERE/make_synthetic_data.py" --out .
python "$HERE/02_download_prices.py" --offline          # coverage + trading_calendar.csv from prices/
python "$HERE/01_prepare_events.py"
python "$HERE/03_build_panel.py" --cross-section
python "$HERE/04_news_vs_nonews.py"
python "$HERE/05_translate_and_score.py" --sample
python "$HERE/05_translate_and_score.py" --dry-run
python "$HERE/07_sentiment_event_study.py"
python "$HERE/08_event_profile.py"
python "$HERE/09_strategy_test.py" --cost 0
python "$HERE/test_pipeline.py"
echo "ALL SYNTHETIC CHECKS PASSED"
