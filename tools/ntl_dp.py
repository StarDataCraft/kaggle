"""Variable-size prompt groups + exact distinct-author marginals for NTL.
capped_agglo: average-link clustering with a size cap and similarity floor (idea and thresholds from the public
NTL lineage: lightningv08 / kozykappa / kirilltym / kalidenaiarys). Marginal DP: own implementation."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


def capped_agglo(S, cap=18, thr=0.02):
    n = len(S); lab = np.arange(n)
    if n < 2:
        return lab
    S = S.astype(np.float32).copy(); np.fill_diagonal(S, -np.inf); size = np.ones(n, int)
    nb = S.argmax(1); best = S[np.arange(n), nb].copy()
    while True:
        a = int(best.argmax())
        if not np.isfinite(best[a]) or best[a] < thr:
            break
        b = int(nb[a]); m = size[a] + size[b]
        row = (size[a] * S[a] + size[b] * S[b]) / m
        S[a] = row; S[:, a] = row; S[a, a] = -np.inf; S[b] = -np.inf; S[:, b] = -np.inf
        size[a] = m; size[b] = 0; lab[lab == b] = a; best[b] = -np.inf
        alive = size > 0
        for r in np.flatnonzero(alive & ((nb == a) | (nb == b) | (np.arange(n) == a))):
            v = np.where(alive & (size[r] + size <= cap), S[r], -np.inf)
            v[r] = -np.inf
            nb[r] = v.argmax(); best[r] = v[nb[r]]
        better = alive & (size + m <= cap) & (S[:, a] > best)
        better[a] = False
        nb[better] = a; best[better] = S[better, a]
    return np.unique(lab, return_inverse=True)[1]


def group_texts(texts, thr=0.09):
    """word 1-2 gram TF-IDF; thr tuned on train subsamples (pair precision/recall >= 0.86/0.94 for group sizes 1-18)."""
    v = TfidfVectorizer(sublinear_tf=True, stop_words='english', ngram_range=(1, 2), min_df=2,
                        max_df=0.05 if len(texts) > 360 else 18.0 / max(len(texts), 18) + 0.02)
    try:
        X = v.fit_transform(texts)
    except ValueError:
        return np.arange(len(texts))
    return capped_agglo((X @ X.T).toarray(), 18, thr)


_LV = {}


def _levels(C):
    if C not in _LV:
        m = np.arange(1 << C); cnt = np.zeros(1 << C, int)
        for j in range(C):
            cnt[1 << j: 2 << j] = cnt[:1 << j] + 1
        _LV[C] = [m[cnt == k] for k in range(C + 1)]
    return _LV[C]


def marginals(logp):
    """P(item i has label j | all items in the group have distinct labels)."""
    n, C = logp.shape
    if n == 1:
        p = np.exp(logp - logp.max(1, keepdims=True)); return p / p.sum()
    assert n <= C
    p = np.exp(logp - logp.max(1, keepdims=True)); lv = _levels(C)
    F = [np.zeros(1 << C) for _ in range(1)]
    fwd = np.zeros(1 << C); fwd[0] = 1.0; scale = []
    fs = [(lv[0], fwd[lv[0]].copy())]
    for i in range(n):
        s = fs[i][0]; val = fs[i][1]; nxt = np.zeros(1 << C)
        for j in range(C):
            free = (s >> j) & 1 == 0
            nxt[s[free] | (1 << j)] += val[free] * p[i, j]
        v = nxt[lv[i + 1]]; v /= v.sum()
        fs.append((lv[i + 1], v))
    bwd = np.zeros(1 << C); bwd[lv[n]] = 1.0
    out = np.zeros((n, C))
    for i in range(n - 1, -1, -1):
        s, val = fs[i]; new = np.zeros(len(s))
        for j in range(C):
            free = (s >> j) & 1 == 0
            b = bwd[s[free] | (1 << j)] * p[i, j]
            out[i, j] = (val[free] * b).sum()
            new[free] += b
        new /= new.max()
        bwd[s] = new
    return out / out.sum(1, keepdims=True)


def predict(logp, groups, T=1.0):
    pred = logp.argmax(1).copy(); prob = np.exp(logp - logp.max(1, keepdims=True)); prob /= prob.sum(1, keepdims=True)
    for g in np.unique(groups):
        ii = np.flatnonzero(groups == g)
        if len(ii) > 1:
            prob[ii] = marginals(logp[ii] / T); pred[ii] = prob[ii].argmax(1)
    return pred, prob
