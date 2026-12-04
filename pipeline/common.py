"""
common.py - small helpers shared by all the pipeline scripts.

Kept deliberately light (numpy + pandas only) so that it runs on a plain
Python 3.13 venv without statsmodels/scipy.  The regression helper below is a
plain OLS with (optionally two-way) cluster-robust standard errors; I wrote it
by hand so I can explain every line in the defense.
"""
import logging
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

# EGX trades Sunday-Thursday.  pandas weekday(): Mon=0 ... Sun=6
EGX_TRADING_WEEKDAYS = {6, 0, 1, 2, 3}


def setup_logging(name: str) -> logging.Logger:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    # the Hugging Face client logs every HTTP request at INFO level, which buried the real error
    # in the notebook output; keep only its warnings
    # (a handler filter, because transformers resets those loggers' levels when it loads)
    noisy = ("httpx", "httpcore", "huggingface_hub", "urllib3", "filelock")

    def keep(rec: logging.LogRecord) -> bool:
        return rec.levelno >= logging.WARNING or not rec.name.startswith(noisy)
    for h in logging.getLogger().handlers:
        if keep not in h.filters:
            h.addFilter(keep)
    return logging.getLogger(name)


# ----------------------------------------------------------------- Arabic text
from utils.normalize import matching_key


def norm_ar(s: object, digits: bool = True) -> str:
    """Key for DEDUPLICATION and keyword matching only (kept under its old name so
    01_prepare_events.py and the tests do not change). All rules live in
    utils/normalize.py; see matching_key there for why this key is aggressive."""
    return matching_key(s, digits=digits)


# ------------------------------------------------------------------- calendars
def fallback_calendar(start="2019-06-01", end="2027-12-31"):
    """Sunday-Thursday weekdays.  Ignores public holidays (a warning is
    logged when this is used because holidays then count as trading days)."""
    d = pd.date_range(start, end, freq="D")
    return pd.DatetimeIndex([x for x in d if x.weekday() in EGX_TRADING_WEEKDAYS])


def load_calendar(path, log=None):
    p = Path(path) if path else None
    if p is not None and p.exists():
        cal = pd.DatetimeIndex(pd.to_datetime(pd.read_csv(p)["date"])).sort_values().unique()
        if log:
            log.info("trading calendar from %s: %d days (%s .. %s)", p, len(cal), cal[0].date(), cal[-1].date())
        return cal
    if log:
        log.warning("no trading_calendar.csv found - using plain Sun-Thu weekdays (holidays NOT removed)")
    return fallback_calendar()


# ------------------------------------------------------------------ statistics
def norm_p(t):
    """Two-sided p-value from the normal distribution (fine for our cluster counts)."""
    return math.erfc(abs(t) / math.sqrt(2.0))


def _cluster_meat(X, u, groups):
    S = X * u[:, None]
    df = pd.DataFrame(S)
    sums = df.groupby(np.asarray(groups)).sum().to_numpy()
    return sums.T @ sums, sums.shape[0]


def ols(y, X, names=None, cluster=None):
    """OLS with cluster-robust (CR1) standard errors.
    cluster = None -> HC1; one array -> one-way; tuple/list of two arrays -> two-way
    (Cameron-Gelbach-Miller: V = V_a + V_b - V_ab, eigenvalues clipped at 0 if needed).
    Returns a dict with beta, se, t, p (arrays), n, k, r2, names."""
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    u = y - X @ beta

    def vc(groups):
        if groups is None:
            meat = (X * u[:, None]).T @ (X * u[:, None])
            return XtX_inv @ meat @ XtX_inv * n / max(n - k, 1)
        meat, G = _cluster_meat(X, u, groups)
        c = (G / max(G - 1, 1)) * ((n - 1) / max(n - k, 1))
        return c * XtX_inv @ meat @ XtX_inv

    if cluster is None:
        V = vc(None)
    elif isinstance(cluster, (tuple, list)):
        a, b = cluster
        ab = pd.factorize(pd.Series(a).astype(str) + "|" + pd.Series(b).astype(str))[0]
        V = vc(a) + vc(b) - vc(ab)
        w, Q = np.linalg.eigh((V + V.T) / 2)
        if w.min() < 0:
            V = Q @ np.diag(np.clip(w, 0, None)) @ Q.T
    else:
        V = vc(cluster)
    se = np.sqrt(np.clip(np.diag(V), 0, None))
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(se > 0, beta / se, np.nan)
    p = np.array([norm_p(x) if np.isfinite(x) else np.nan for x in t])
    tss = ((y - y.mean()) ** 2).sum()
    r2 = 1 - (u @ u) / tss if tss > 0 else np.nan
    return dict(beta=beta, se=se, t=t, p=p, n=n, k=k, r2=r2,
                names=names if names is not None else [f"x{i}" for i in range(k)])


def mean_test(x, cluster=None):
    """Mean of x with clustered SE (intercept-only regression)."""
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    cl = None
    if cluster is not None:
        cl = tuple(np.asarray(c)[ok] for c in cluster) if isinstance(cluster, (tuple, list)) else np.asarray(cluster)[ok]
    r = ols(x[ok], np.ones((ok.sum(), 1)), cluster=cl)
    return dict(mean=r["beta"][0], se=r["se"][0], t=r["t"][0], p=r["p"][0], n=int(ok.sum()))


def mcc_binary(y_true, y_pred):
    y_true = np.asarray(y_true, bool)
    y_pred = np.asarray(y_pred, bool)
    tp = float((y_true & y_pred).sum()); tn = float((~y_true & ~y_pred).sum())
    fp = float((~y_true & y_pred).sum()); fn = float((y_true & ~y_pred).sum())
    den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return (tp * tn - fp * fn) / den if den > 0 else 0.0


def mcc_multiclass(y_true, y_pred):
    """Gorodkin's multiclass MCC from the confusion matrix."""
    labs = sorted(set(y_true) | set(y_pred))
    ix = {l: i for i, l in enumerate(labs)}
    C = np.zeros((len(labs), len(labs)))
    for a, b in zip(y_true, y_pred):
        C[ix[a], ix[b]] += 1
    t = C.sum(1); p = C.sum(0); c = np.trace(C); s = C.sum()
    num = c * s - (t * p).sum()
    den = math.sqrt((s ** 2 - (p ** 2).sum()) * (s ** 2 - (t ** 2).sum()))
    return num / den if den > 0 else 0.0


def macro_f1(y_true, y_pred):
    labs = sorted(set(y_true) | set(y_pred))
    f = []
    for l in labs:
        tp = sum(1 for a, b in zip(y_true, y_pred) if a == l and b == l)
        fp = sum(1 for a, b in zip(y_true, y_pred) if a != l and b == l)
        fn = sum(1 for a, b in zip(y_true, y_pred) if a == l and b != l)
        f.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
    return float(np.mean(f))


def cohen_kappa(a, b):
    a = list(a); b = list(b)
    labs = sorted(set(a) | set(b))
    n = len(a)
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    pe = sum((a.count(l) / n) * (b.count(l) / n) for l in labs)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def winsor(s, lo=0.01, hi=0.99):
    s = pd.Series(s)
    return s.clip(s.quantile(lo), s.quantile(hi))
