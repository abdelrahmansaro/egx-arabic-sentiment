import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from egxsent.routes import Router, agreement_table, cohen_kappa, probs_to_label, probs_to_score, summarise  # noqa: E402


def test_kappa_perfect_and_chance():
    a = ["positive", "negative", "neutral", "neutral"]
    assert cohen_kappa(a, a) == pytest.approx(1.0)
    # po = 0.70, pe = 0.7*0.6 + 0.3*0.4 = 0.54 -> kappa = 0.16 / 0.46
    x = ["y"] * 25 + ["y"] * 10 + ["n"] * 5 + ["n"] * 10
    y = ["y"] * 25 + ["n"] * 10 + ["y"] * 5 + ["n"] * 10
    po = np.mean(np.array(x) == np.array(y))
    assert po == pytest.approx(0.7)
    assert cohen_kappa(x, y) == pytest.approx(0.16 / 0.46, abs=1e-9)


def test_kappa_rejects_bad_input():
    with pytest.raises(ValueError):
        cohen_kappa([], [])
    with pytest.raises(ValueError):
        cohen_kappa(["a"], ["a", "b"])


def test_score_and_label():
    p = np.array([[0.7, 0.1, 0.2], [0.1, 0.6, 0.3], [0.2, 0.2, 0.6]])
    assert probs_to_label(p) == ["positive", "negative", "neutral"]
    assert probs_to_score(p) == pytest.approx([0.6, -0.5, 0.0])


def test_router_dry_mode():
    texts = pd.read_csv(Path(__file__).resolve().parents[1] / "examples" / "sample_headlines.csv").text.tolist()
    df = Router(dry=True, batch_size=3).score(texts)
    assert len(df) == len(texts)
    assert df.score_A.between(-1, 1).all() and df.score_B.between(-1, 1).all()
    assert np.allclose(df.score_M, (df.score_A + df.score_B) / 2)
    # deterministic
    df2 = Router(dry=True).score(texts)
    assert np.allclose(df.score_A, df2.score_A)
    s = summarise(df)
    assert s["n"] == len(texts) and 0 <= s["agreement"] <= 1
    t = agreement_table(list(df.label_A), list(df.label_B))
    assert t.to_numpy().sum() == pytest.approx(1.0)
