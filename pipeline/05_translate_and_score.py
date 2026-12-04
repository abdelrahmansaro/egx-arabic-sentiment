"""
05_translate_and_score.py - score every company-news text twice.

  Route A  Arabic text  -> Arabic sentiment model                    -> A_pos, A_neg, A_neu, score_A = A_pos - A_neg
  Route B  Arabic text  -> machine translation -> FinBERT (English)  -> B_pos, B_neg, B_neu, score_B = B_pos - B_neg
Input   events.csv (from 01_prepare_events.py; only is_company_news == 1, one row per unique text_id)
Output  scores.csv  (text_id, text, A_*, score_A, text_en, B_*, score_B). Saved after every batch; re-running continues.

Modes
  python 05_translate_and_score.py --sample          writes labelling_sample.csv (about 800 texts, spread over years and topics)
                                                     for you to label by hand: fill `label` with pos / neg / neu
  python 05_translate_and_score.py --limit 200       real models on the first 200 texts (look at the result before the full run)
  python 05_translate_and_score.py                   real models on everything
  python 05_translate_and_score.py --dry-run         NO models: fake keyword scores with noise (route B noisier). Only for testing
                                                     the rest of the pipeline. Never use these numbers for anything.

Needs for the real run:  pip install torch transformers sentencepiece   (models download once, a few hundred MB)
Works with transformers 4.x and 5.x: the models are called directly, not through pipeline("translation"),
which transformers 5 removed. Model names can be overridden with --arabic-model / --mt-model / --finbert-model
(or the env vars EGX_ARABIC_MODEL / EGX_MT_MODEL / EGX_FINBERT_MODEL); the resolved versions go to
model_versions.json so the exact commit can be cited in the thesis.
The three model names below are the usual public ones: check on huggingface.co that they exist, and write the exact names
in the thesis. Route A uses an Arabic model that is ALREADY fine-tuned for sentiment (AraBERT/MARBERT base models are not
classifiers); fine-tuning on your labelled sample comes later and replaces ARABIC_SENT.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from common import setup_logging
from utils.normalize import normalize_arabic

log = setup_logging("score")
ARABIC_SENT = os.environ.get("EGX_ARABIC_MODEL", "CAMeL-Lab/bert-base-arabic-camelbert-da-sentiment")   # env var: use a fine-tuned folder
MT_MODEL = os.environ.get("EGX_MT_MODEL", "Helsinki-NLP/opus-mt-ar-en")
FINBERT = os.environ.get("EGX_FINBERT_MODEL", "ProsusAI/finbert")
MODEL_INFO: dict[str, dict] = {}   # filled when models load; written to model_versions.json

POS_W = ["ارتفاع أرباح", "نموا", "ايجابية", "عقد جديد", "ارتفاع", "نمو", "تحقق", "ارباح قياسية", "توزيع"]
NEG_W = ["تراجع أرباح", "خسائر", "انخفاض", "تحذير", "تراجع", "عجز", "غرامة"]


def load_texts(path):
    ev = pd.read_csv(path, encoding="utf-8-sig")
    ev = ev[ev["is_company_news"] == 1]
    return ev.drop_duplicates("text_id")


def make_sample(ev, n=800, seed=42):
    ev = ev.copy(); ev["year"] = pd.to_datetime(ev["event_date"]).dt.year
    ev = ev.sample(frac=1, random_state=seed)                       # shuffle, then take turns across year x topic cells
    ev["turn"] = ev.groupby(["year", "topic"]).cumcount()
    s = ev.sort_values("turn", kind="stable").head(n).copy()
    s["label"] = ""
    s[["text_id", "ticker", "year", "topic", "text", "label"]].to_csv("labelling_sample.csv", index=False, encoding="utf-8-sig")
    log.info("%d texts -> labelling_sample.csv. Label by hand: pos / neg / neu (effect on the share price, not how cheerful the words are).", len(s))


def lexicon_signal(text):
    t = str(text)
    p = sum(w in t for w in POS_W); q = sum(w in t for w in NEG_W)
    return float(np.sign(p - q))


def dry_probs(texts, noise, seed_salt):
    out = []
    for t in texts:
        rng = np.random.default_rng(int(hashlib.md5((seed_salt + t).encode()).hexdigest()[:8], 16))
        s = lexicon_signal(t)
        z = np.array([1.2 * (s > 0), 1.2 * (s < 0), 0.6 * (s == 0)]) + rng.normal(0, noise, 3)
        e = np.exp(z - z.max()); out.append(e / e.sum())
    return np.array(out)


def _pick_device() -> "torch.device":
    """CUDA on Colab, Apple MPS on a Mac, CPU otherwise. EGX_DEVICE=cpu|cuda (set by the notebook) overrides.

    Never fails: a requested GPU that is not there falls back to the CPU with a warning.
    """
    import torch
    want = os.environ.get("EGX_DEVICE", "auto").lower()
    if want in ("auto", "cuda") and torch.cuda.is_available():
        return torch.device("cuda")
    if want == "cuda":
        log.warning("EGX_DEVICE=cuda but no GPU is visible: running on the CPU")
    if want == "auto" and getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    torch.set_num_threads(os.cpu_count() or 1)     # use every core; the default can leave some idle
    log.info("no GPU: scoring on the CPU with %d threads (slower; progress is saved after every batch)",
             torch.get_num_threads())
    return torch.device("cpu")


def _probs_from_logits(logits: "torch.Tensor", id2label: dict) -> np.ndarray:
    """Softmax over the classes, re-ordered to [pos, neg, neu] by the model's own label names.

    Same rule as the old pipeline code: a label counts as 'pos' if its name starts with 'pos', etc.
    A model whose labels are LABEL_0/1/2 would silently give all zeros, so that is an error now.
    """
    import torch
    p = torch.softmax(logits.float(), dim=-1).cpu().numpy()
    names = {i: str(n).lower() for i, n in id2label.items()}
    cols = []
    for prefix in ("pos", "neg", "neu"):
        idx = [i for i, n in names.items() if n.startswith(prefix)]
        if not idx:
            raise ValueError(f"model labels {list(names.values())} have no class starting with '{prefix}'. "
                             "Set config.id2label (e.g. 0: negative, 1: neutral, 2: positive) on the model.")
        cols.append(int(idx[0]))
    return p[:, cols]


def _classifier(name: str, device, revision: str | None, max_length: int = 128) -> Callable[[list[str]], np.ndarray]:
    """Sequence classifier -> probabilities [pos, neg, neu]. Tokenizer always comes from the same model name."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name, revision=revision)
    mdl = AutoModelForSequenceClassification.from_pretrained(name, revision=revision).to(device).eval()
    MODEL_INFO[name] = _model_info(mdl, name, revision)

    @torch.inference_mode()
    def run(texts: list[str]) -> np.ndarray:
        x = tok(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(device)
        return _probs_from_logits(mdl(**x).logits, mdl.config.id2label)
    return run


def _translator(name: str, device, revision: str | None, max_new_len: int = 160) -> Callable[[list[str]], list[str]]:
    """Arabic -> English with a seq2seq model (MarianMT).

    Replaces pipeline("translation"), which transformers v5 removed (the crash in the notebook).
    Decoding settings (beam size etc.) come from the model's own generation_config, exactly as the
    old pipeline did, and max_length=160 is the value the old code passed, so translations match.
    The input is truncated at the model limit (512 tokens); the old pipeline crashed on longer input.
    """
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name, revision=revision)
    mdl = AutoModelForSeq2SeqLM.from_pretrained(name, revision=revision).to(device).eval()
    MODEL_INFO[name] = _model_info(mdl, name, revision)
    limit = min(int(getattr(tok, "model_max_length", 512) or 512), 512)

    @torch.inference_mode()
    def run(texts: list[str]) -> list[str]:
        x = tok(texts, padding=True, truncation=True, max_length=limit, return_tensors="pt").to(device)
        out = mdl.generate(**x, max_length=max_new_len)
        return [t.strip() for t in tok.batch_decode(out, skip_special_tokens=True)]
    return run


def _model_info(mdl, name: str, revision: str | None) -> dict:
    """What to cite in the thesis: model name, requested revision and the resolved commit hash."""
    import transformers
    commit = getattr(mdl.config, "_commit_hash", None)      # set by transformers 4.x, gone in 5.x
    if commit is None and not Path(name).exists():          # local folders (fine-tuned model) have no commit
        try:
            from huggingface_hub import model_info
            commit = model_info(name, revision=revision).sha
        except Exception as e:                              # offline / rate-limited: record why, keep scoring
            log.warning("could not resolve the commit of %s (%s); write it down by hand", name, e)
    return {"model": name, "requested_revision": revision or "main", "resolved_commit": commit,
            "transformers": transformers.__version__}


def real_models(arabic_model: str, mt_model: str, finbert_model: str, revisions: dict[str, str | None]):
    import torch
    torch.manual_seed(int(os.environ.get("EGX_SEED", "42")))   # inference is deterministic; this only guards dropout misuse
    dev = _pick_device()
    log.info("device: %s", dev)
    fa = _classifier(arabic_model, dev, revisions.get("A"))
    tr = _translator(mt_model, dev, revisions.get("MT"))
    fb = _classifier(finbert_model, dev, revisions.get("B"))
    return fa, tr, fb


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--events", default="events.csv"); ap.add_argument("--out", default="scores.csv")
    ap.add_argument("--sample", action="store_true"); ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--arabic-model", default=ARABIC_SENT); ap.add_argument("--mt-model", default=MT_MODEL)
    ap.add_argument("--finbert-model", default=FINBERT)
    ap.add_argument("--revision-a", default=None); ap.add_argument("--revision-mt", default=None)
    ap.add_argument("--revision-b", default=None)
    ap.add_argument("--normalize-input", action="store_true",
                    help="apply utils.normalize.normalize_arabic to the Arabic text before the models "
                         "(changes the scores: off by default, which keeps the original results)")
    ap.add_argument("--versions-out", default="model_versions.json")
    a = ap.parse_args()
    ev = load_texts(a.events)
    if a.sample:
        make_sample(ev); return
    if a.limit:
        ev = ev.head(a.limit)
    done = pd.read_csv(a.out, encoding="utf-8-sig") if Path(a.out).exists() else pd.DataFrame()
    todo = ev[~ev["text_id"].isin(done["text_id"])] if len(done) else ev
    log.info("texts to score: %d (already done: %d)", len(todo), len(done))
    if a.dry_run:
        fa = lambda x: dry_probs(x, 0.25, "A"); tr = lambda x: ["[dry-run] " + t[:70] for t in x]
        fb = lambda x: dry_probs([t.replace("[dry-run] ", "") for t in x], 0.9, "B")
    elif len(todo):
        fa, tr, fb = real_models(a.arabic_model, a.mt_model, a.finbert_model,
                                 {"A": a.revision_a, "MT": a.revision_mt, "B": a.revision_b})
        info = {"route_A": MODEL_INFO.get(a.arabic_model), "translation": MODEL_INFO.get(a.mt_model),
                "route_B": MODEL_INFO.get(a.finbert_model), "normalize_input": a.normalize_input}
        Path(a.versions_out).write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding="utf-8")
        log.info("model versions -> %s", a.versions_out)
    for i in range(0, len(todo), a.batch):
        b = todo.iloc[i:i + a.batch]; ar = b["text"].fillna("").tolist()
        # the stored `text` stays the original; only the model input is (optionally) normalised
        ar_in = [normalize_arabic(t) for t in ar] if a.normalize_input else ar
        pa = fa(ar_in); en = tr(ar_in); pb = fb(en)
        r = pd.DataFrame({"text_id": b["text_id"].values, "text": ar,
                          "A_pos": pa[:, 0], "A_neg": pa[:, 1], "A_neu": pa[:, 2], "score_A": pa[:, 0] - pa[:, 1],
                          "text_en": en, "B_pos": pb[:, 0], "B_neg": pb[:, 1], "B_neu": pb[:, 2], "score_B": pb[:, 0] - pb[:, 1]})
        done = pd.concat([done, r], ignore_index=True)
        done.to_csv(a.out, index=False, encoding="utf-8-sig")
        if (i // a.batch) % 10 == 0:
            log.info("%d / %d", min(i + a.batch, len(todo)), len(todo))
    if len(done):
        log.info("sign agreement of the two routes: %.3f", float(((done.score_A > 0) == (done.score_B > 0)).mean()))


if __name__ == "__main__":
    main()
