# Evaluate equal-weight log-prob ensembles + per-prompt one-to-one assignment on saved NTL log-probs.
# Usage: python3 ntl_ensemble_eval.py train.csv metrics_q17.json a_logp.npy [b_logp.npy ...]  (each (n_train,18) or holdout-only (540,18))
import sys, json, numpy as np, pandas as pd
from scipy.optimize import linear_sum_assignment
tr=pd.read_csv(sys.argv[1]); meta=json.load(open(sys.argv[2])); L={m:i for i,m in enumerate(meta['labels'])}
y=tr.model.map(L).to_numpy(); pid=tr.prompt_id.to_numpy(dtype=object); H=np.isin(pid,meta['holdout_prompts'])
def norm(a):
    a=a-a.max(1,keepdims=True); p=np.exp(a); p/=p.sum(1,keepdims=True); return np.log(p+1e-12)
tot=0
for f in sys.argv[3:]:
    a=np.load(f); full=np.zeros((len(y),len(L)))
    if len(a)==len(y): full[H]=norm(a[H])
    else: full[H]=norm(a)
    tot=tot+full
lp=tot/len(sys.argv[3:]); pred=lp.argmax(1)
for p in np.unique(pid[H]):
    i=np.where((pid==p)&H)[0]; r,c=linear_sum_assignment(-lp[i]); pred[i[r]]=c
print('holdout bacc_hung', np.mean([(pred[H&(y==c)]==c).mean() for c in range(len(L))]))
