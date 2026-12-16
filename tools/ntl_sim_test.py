"""Simulate test sets with variable prompt-group sizes from holdout log-probs (30 prompts x 18)."""
import sys, numpy as np, pandas as pd
from scipy.optimize import linear_sum_assignment
from ntl_dp import group_texts, predict
train = pd.read_csv(sys.argv[1]); out = sys.argv[2]
lp = np.load(out + '/ens_logp.npy'); forced = np.load(out + '/groups.npy')
prompts = np.array(sorted(train.prompt_id.unique())); r = np.random.default_rng(2026); r.shuffle(prompts)
ev = train[train.prompt_id.isin(set(prompts[:30]))].reset_index(drop=True)
labels = sorted(train.model.unique()); y = ev.model.map({m: i for i, m in enumerate(labels)}).to_numpy()
bacc = lambda p, yy: float(np.mean([np.mean(p[yy == c] == c) for c in np.unique(yy)]))
def hung(l, g):
    pred = l.argmax(1).copy()
    for k in np.unique(g):
        ii = np.flatnonzero(g == k); a, c = linear_sum_assignment(-l[ii]); pred[ii[a]] = c
    return pred
for name, sizes in [('k=1', [1]), ('k=2', [2]), ('k=3', [3]), ('k=6', [6]), ('k=9', [9]), ('k=18', [18]), ('mix1-18', list(range(1, 19))), ('mix1-6', list(range(1, 7)))]:
    res = []
    for seed in range(3):
        rng = np.random.default_rng(seed); idx = []
        for p, ii in ev.groupby('prompt_id').indices.items():
            k = rng.choice(sizes); idx += list(rng.choice(ii, k, replace=False))
        idx = np.array(sorted(idx, key=lambda i: rng.random()))
        yy = y[idx]; l = lp[idx]; texts = list(ev.text.astype(str).to_numpy()[idx]); true = ev.prompt_id.to_numpy()[idx]
        g = group_texts(texts)
        G = pd.factorize(true)[0]
        same = lambda a: (a[:, None] == a[None])
        iu = np.triu_indices(len(idx), 1)
        tp = (same(g) & same(G))[iu].sum(); prec = tp / max(same(g)[iu].sum(), 1); rec = tp / max(same(G)[iu].sum(), 1)
        sys.path.insert(0, '.')
        from ntl_forced import group_prompts
        res.append([bacc(l.argmax(1), yy), bacc(hung(l, group_prompts(texts)), yy), bacc(hung(l, g), yy), bacc(predict(l, g)[0], yy),
                    bacc(predict(l, g, T=2.0)[0], yy), bacc(predict(l, G)[0], yy), prec, rec])
    m = np.mean(res, 0)
    print(f'{name:8s} raw {m[0]:.3f} forced18 {m[1]:.3f} agglo+hung {m[2]:.3f} agglo+marg {m[3]:.3f} margT2 {m[4]:.3f} truegroups+marg {m[5]:.3f} pairP {m[6]:.2f} pairR {m[7]:.2f}', flush=True)
