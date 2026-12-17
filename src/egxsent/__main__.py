"""Score a CSV of Arabic headlines with both routes.

    python -m egxsent examples/sample_headlines.csv scored.csv

The input needs a column named `text`. Prints the agreement summary.
"""
import argparse
import json

import pandas as pd

from .routes import Router, summarise


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="CSV with a `text` column")
    ap.add_argument("output", help="where to write the scored CSV")
    ap.add_argument("--dry", action="store_true", help="fake scores, no model download (for testing)")
    a = ap.parse_args()
    df = pd.read_csv(a.input, encoding="utf-8-sig")
    if "text" not in df.columns:
        raise SystemExit("input CSV needs a `text` column")
    router = Router(dry=True) if a.dry else Router()
    scored = router.score(df.text.tolist())
    scored.to_csv(a.output, index=False, encoding="utf-8-sig")
    print(json.dumps(summarise(scored), indent=2))


if __name__ == "__main__":
    main()
