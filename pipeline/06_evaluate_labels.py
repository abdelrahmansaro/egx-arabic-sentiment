"""
06_evaluate_labels.py - how good is each route on your hand labels?

Input : labelling_sample.csv (you filled 'label' with pos / neg / neu), scores.csv
Output: results/label_eval.csv  + printed table

For each route the predicted label is the class with the highest probability
(pos / neg / neu).  Reported: accuracy, macro-F1 and the multiclass Matthews
correlation coefficient (MCC; robust to class imbalance - most headlines are
neutral so plain accuracy flatters a model that always says 'neutral').
Cohen's kappa between route A and route B (do they agree beyond chance?) is
given on the labelled sample and on ALL scored texts.
Also written: the texts where the routes disagree (results/disagreements.csv),
the raw material for research question RQ5.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import cohen_kappa, macro_f1, mcc_multiclass, setup_logging

log = setup_logging("eval")


def argmax_label(df, r):
    P = df[[f"{r}_pos", f"{r}_neg", f"{r}_neu"]].to_numpy()
    return np.array(["pos", "neg", "neu"])[P.argmax(1)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", default="labelling_sample.csv")
    ap.add_argument("--scores", default="scores.csv")
    ap.add_argument("--outdir", default="results")
    a = ap.parse_args()
    Path(a.outdir).mkdir(exist_ok=True)

    sc = pd.read_csv(a.scores, encoding="utf-8-sig")
    routes = [r for r in "AB" if f"score_{r}" in sc]
    for r in routes:
        sc[f"label_{r}"] = argmax_label(sc, r)
    lab = pd.read_csv(a.sample, encoding="utf-8-sig")
    lab["label"] = lab["label"].astype(str).str.strip().str.lower().replace({"nan": ""})
    lab = lab[lab["label"].isin(["pos", "neg", "neu"])]
    log.info("%d hand-labelled rows", len(lab))
    m = lab.merge(sc.drop(columns=["text"], errors="ignore"), on="text_id", how="inner")
    log.info("%d of them found in scores.csv", len(m))

    rows = []
    for r in routes:
        yt, yp = m["label"].tolist(), m[f"label_{r}"].tolist()
        rows.append(dict(route=r, n=len(m), accuracy=np.mean(np.array(yt) == np.array(yp)),
                         macro_f1=macro_f1(yt, yp), mcc=mcc_multiclass(yt, yp),
                         majority_baseline=pd.Series(yt).value_counts(normalize=True).max()))
    res = pd.DataFrame(rows)
    if len(routes) == 2:
        res["kappa_A_vs_B_on_sample"] = cohen_kappa(m["label_A"], m["label_B"])
        res["kappa_A_vs_B_all_texts"] = cohen_kappa(sc["label_A"], sc["label_B"])
        dis = sc[sc["label_A"] != sc["label_B"]]
        dis[["text_id", "text", "text_en", "label_A", "label_B", "score_A", "score_B"]].to_csv(
            Path(a.outdir) / "disagreements.csv", index=False, encoding="utf-8-sig")
        log.info("routes disagree on %d of %d texts", len(dis), len(sc))
    res.to_csv(Path(a.outdir) / "label_eval.csv", index=False)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
