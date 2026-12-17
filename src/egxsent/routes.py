"""
Two ways to read an Arabic financial headline.

Route A (native):     Arabic text -> CAMeLBERT-DA sentiment model
Route B (translated): Arabic text -> opus-mt-ar-en -> FinBERT
Route M (mix):        mean of the A and B scores

Score = P(positive) - P(negative), so it runs from -1 to +1.

Models load lazily on first use. Set EGXSENT_DRY=1 to run without downloading any
model (a deterministic fake used by the tests and CI).
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

ARABIC_MODEL = "CAMeL-Lab/bert-base-arabic-camelbert-da-sentiment"
MT_MODEL = "Helsinki-NLP/opus-mt-ar-en"
FINBERT_MODEL = "ProsusAI/finbert"
LABELS = ("positive", "negative", "neutral")


# ------------------------------------------------------------------ helpers
def probs_to_label(p: np.ndarray) -> list[str]:
    """Rows of [pos, neg, neu] probabilities -> label with the highest probability."""
    return [LABELS[i] for i in np.asarray(p).argmax(axis=1)]


def probs_to_score(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    return p[:, 0] - p[:, 1]


def cohen_kappa(a: list[str], b: list[str]) -> float:
    """Cohen's kappa for two label lists (agreement beyond chance)."""
    a, b = np.asarray(a), np.asarray(b)
    if len(a) == 0 or len(a) != len(b):
        raise ValueError("label lists must be non-empty and of equal length")
    cats = np.union1d(a, b)
    po = float(np.mean(a == b))
    pe = float(sum(np.mean(a == c) * np.mean(b == c) for c in cats))
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def agreement_table(a: list[str], b: list[str]) -> pd.DataFrame:
    """Share of texts by route-A label (rows) and route-B label (columns)."""
    t = pd.crosstab(pd.Series(a, name="route A"), pd.Series(b, name="route B"), normalize="all")
    order = [l for l in ("negative", "neutral", "positive") if l in set(a) | set(b)]
    return t.reindex(index=order, columns=order, fill_value=0.0)


# ------------------------------------------------------------------ models
def _device():
    import torch
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _probs_from_logits(logits, id2label: dict) -> np.ndarray:
    """Softmax, re-ordered to [pos, neg, neu] by the model's own label names."""
    import torch
    p = torch.softmax(logits.float(), dim=-1).cpu().numpy()
    names = {i: str(n).lower() for i, n in id2label.items()}
    cols = []
    for prefix in ("pos", "neg", "neu"):
        idx = [i for i, n in names.items() if n.startswith(prefix)]
        if not idx:
            raise ValueError(f"model labels {list(names.values())} have no '{prefix}*' class")
        cols.append(int(idx[0]))
    return p[:, cols]


def _classifier(name: str, device) -> Callable[[list[str]], np.ndarray]:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    mdl = AutoModelForSequenceClassification.from_pretrained(name).to(device).eval()

    @torch.inference_mode()
    def run(texts: list[str]) -> np.ndarray:
        x = tok(texts, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
        return _probs_from_logits(mdl(**x).logits, mdl.config.id2label)
    return run


def _translator(name: str, device) -> Callable[[list[str]], list[str]]:
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    mdl = AutoModelForSeq2SeqLM.from_pretrained(name).to(device).eval()

    @torch.inference_mode()
    def run(texts: list[str]) -> list[str]:
        x = tok(texts, padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
        out = mdl.generate(**x, max_length=160)
        return [t.strip() for t in tok.batch_decode(out, skip_special_tokens=True)]
    return run


def _fake_probs(texts: list[str], salt: str) -> np.ndarray:
    """Deterministic pseudo-probabilities from a hash of the text (dry mode only)."""
    rows = []
    for t in texts:
        h = hashlib.sha256((salt + t).encode()).digest()
        v = np.frombuffer(h[:3], dtype=np.uint8).astype(float) + 1
        rows.append(v / v.sum())
    return np.vstack(rows)


@dataclass
class Router:
    """Scores texts with both routes. Models are loaded on the first call."""
    dry: bool = field(default_factory=lambda: os.environ.get("EGXSENT_DRY") == "1")
    batch_size: int = 16
    _a: Callable | None = None
    _mt: Callable | None = None
    _b: Callable | None = None

    def _load(self):
        if self._a is not None:
            return
        if self.dry:
            self._a = lambda t: _fake_probs(t, "A")
            self._mt = lambda t: [f"[dry translation] {x}" for x in t]
            self._b = lambda t: _fake_probs(t, "B")
            return
        dev = _device()
        self._a = _classifier(ARABIC_MODEL, dev)
        self._mt = _translator(MT_MODEL, dev)
        self._b = _classifier(FINBERT_MODEL, dev)

    def score(self, texts: list[str]) -> pd.DataFrame:
        """One row per text: translation, probabilities, scores and labels for routes A, B and M."""
        self._load()
        texts = [str(t).strip() for t in texts]
        pa, pb, en = [], [], []
        for i in range(0, len(texts), self.batch_size):
            chunk = texts[i:i + self.batch_size]
            pa.append(self._a(chunk))
            tr = self._mt(chunk)
            en.extend(tr)
            pb.append(self._b(tr))
        pa, pb = np.vstack(pa), np.vstack(pb)
        out = pd.DataFrame({"text": texts, "text_en": en})
        for r, p in (("A", pa), ("B", pb)):
            out[f"{r}_pos"], out[f"{r}_neg"], out[f"{r}_neu"] = p[:, 0], p[:, 1], p[:, 2]
            out[f"score_{r}"] = probs_to_score(p)
            out[f"label_{r}"] = probs_to_label(p)
        out["score_M"] = (out.score_A + out.score_B) / 2
        out["agree"] = out.label_A == out.label_B
        return out


def summarise(df: pd.DataFrame) -> dict:
    """Agreement statistics for a scored batch."""
    return {
        "n": int(len(df)),
        "agreement": float(df.agree.mean()),
        "kappa": cohen_kappa(list(df.label_A), list(df.label_B)),
        "corr_scores": float(df.score_A.corr(df.score_B)) if len(df) > 2 else float("nan"),
        "share_neutral_A": float((df.label_A == "neutral").mean()),
        "share_neutral_B": float((df.label_B == "neutral").mean()),
    }
