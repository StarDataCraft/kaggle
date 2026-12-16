import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.feature_extraction.text import TfidfVectorizer
def group_prompts(texts, size=18, iters=30, seed=0):
    """Capacity-constrained clustering of passages into groups that answer the same prompt."""
    n = len(texts)
    k = max(1, int(round(n / size)))
    if k == 1:
        return np.zeros(n, int)
    cap = int(np.ceil(n / k))
    Xw = TfidfVectorizer(sublinear_tf=True, stop_words='english', ngram_range=(1, 2), min_df=1, max_df=0.5).fit_transform(texts)
    Xc = TfidfVectorizer(sublinear_tf=True, analyzer='char_wb', ngram_range=(4, 5), min_df=2, max_df=0.5).fit_transform(texts)
    S = 0.6 * (Xw @ Xw.T).toarray() + 0.4 * (Xc @ Xc.T).toarray()
    np.fill_diagonal(S, 0)
    # greedy seeding: densest unassigned passage plus its nearest unassigned neighbours
    lab = -np.ones(n, int)
    top = np.sort(S, axis=1)[:, -(size - 1):].sum(1)
    g = 0
    for i in np.argsort(-top):
        if lab[i] >= 0 or g >= k:
            continue
        free = np.where(lab < 0)[0]
        free = free[free != i]
        nb = free[np.argsort(-S[i, free])][:size - 1]
        lab[i] = g
        lab[nb] = g
        g += 1
    # refine with a balanced assignment (each cluster has `cap` slots)
    for it in range(iters):
        M = np.zeros((n, k), np.float32)
        m = lab >= 0
        M[np.where(m)[0], lab[m]] = 1
        cnt = M.sum(0)
        A = (S @ M) / np.maximum(cnt - M, 1)
        cost = -np.repeat(A, cap, axis=1)
        r, c = linear_sum_assignment(cost)
        new = lab.copy()
        new[r] = c // cap
        if (new == lab).all():
            break
        lab = new
    return lab

