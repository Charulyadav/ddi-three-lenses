"""Bootstrap confidence intervals and paired bootstrap significance tests.

Uses the shared metric (eval/evaluate.py: micro F1 over the four positive types),
so the numbers match the master results table. Written to work for any methods'
prediction files (Day 5: classical models; Day 6: across methods).

Resampling unit
  instance  resample test pairs with replacement (the usual NLP bootstrap,
            Berg-Kirkpatrick et al. 2012). Primary numbers.
  document  resample whole test documents (191). Pairs from the same sentence or
            document are correlated, so this gives wider, more conservative
            intervals. Reported as a robustness check.

Paired test: every resample is applied to both systems at once; the two-sided
p-value is 2 x the share of resamples where the sign of the F1 difference flips
(Koehn 2004 style), capped at 1.
"""
import numpy as np

POSITIVE = ["mechanism", "effect", "advise", "int"]
_POS = {l: i for i, l in enumerate(POSITIVE)}


def _counts_per_item(gold, pred):
    """Per-instance (tp, fp, fn) so resampled micro F1 is a fast weighted sum."""
    g, p = np.asarray(gold, dtype=object), np.asarray(pred, dtype=object)
    gpos, ppos = np.isin(g, POSITIVE), np.isin(p, POSITIVE)
    tp = (ppos & (g == p)).astype(np.int64)
    fp = ppos.astype(np.int64) - tp
    fn = gpos.astype(np.int64) - tp
    return np.stack([tp, fp, fn], axis=1)


def _f1_from_weights(counts, w):
    """Micro F1 from per-item counts weighted by w (one weight vector, or one row per resample)."""
    tp, fp, fn = (w @ counts).T if w.ndim == 2 else w @ counts
    denom = 2 * tp + fp + fn
    return np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)


def resample_weights(n_items, groups=None, n_boot=2000, seed=0):
    """(n_boot x n_items) count matrix: how often each item is drawn per resample."""
    rng = np.random.RandomState(seed)
    if groups is None:
        idx = rng.randint(0, n_items, size=(n_boot, n_items))
        W = np.zeros((n_boot, n_items), dtype=np.int32)
        for b in range(n_boot):
            W[b] = np.bincount(idx[b], minlength=n_items)
        return W
    groups = np.asarray(groups)
    uniq, inv = np.unique(groups, return_inverse=True)
    G = len(uniq)
    W = np.zeros((n_boot, n_items), dtype=np.int32)
    for b in range(n_boot):
        gcount = np.bincount(rng.randint(0, G, size=G), minlength=G)
        W[b] = gcount[inv]
    return W


def bootstrap_ci(gold, pred, W, alpha=0.05):
    """Return (micro F1, CI low, CI high) for pred, using the resample weights W."""
    counts = _counts_per_item(gold, pred)
    point = float(_f1_from_weights(counts, np.ones(len(gold))))
    boots = _f1_from_weights(counts, W)
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return point, float(lo), float(hi)


def paired_test(gold, pred_a, pred_b, W):
    """Paired bootstrap test of system A vs B: return (F1 difference, CI low, CI high, two-sided p-value)."""
    ca, cb = _counts_per_item(gold, pred_a), _counts_per_item(gold, pred_b)
    ones = np.ones(len(gold))
    delta = float(_f1_from_weights(ca, ones) - _f1_from_weights(cb, ones))
    d = _f1_from_weights(ca, W) - _f1_from_weights(cb, W)
    lo, hi = np.percentile(d, [2.5, 97.5])
    if delta >= 0:
        p = 2 * np.mean(d <= 0)
    else:
        p = 2 * np.mean(d >= 0)
    return delta, float(lo), float(hi), float(min(1.0, p))
