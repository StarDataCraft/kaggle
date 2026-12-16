import numpy as np, math, time
from scipy.optimize import linprog
d=np.load('errs.npz'); bt=d['bits']; N=len(bt)
err=np.load('err.npy'); tol=np.load('tol.npy'); SC=1e8
B=np.empty((N,33),np.float32)
for k in range(33): B[:,k]=((bt>>np.uint64(k))&np.uint64(1)).astype(np.float32)
e=err/SC; t=tol/SC
rng=np.random.default_rng(0)
def solve(cols, extra=None, iters=60):
    # cols: rotation indices kept (dropped ones are removed from the circuit); extra: list of added 0/1 columns
    angles=[float(a) for a in d['angles']]
    drop=[k for k in range(33) if k not in cols]
    base=e.copy()
    for k in drop:
        a=d['angles'][k]
        from fractions import Fraction
        v=Fraction(str(a))/2            # turns
        v=float(v-round(v))*2.0**64/SC
        base=base-v*B[:,k]
    X=B[:,cols]
    if extra is not None: X=np.column_stack([X]+extra).astype(np.float32)
    n=X.shape[1]
    idx=np.unique(np.concatenate([np.argsort(t-np.abs(e))[:3000],np.argsort(t-np.abs(base))[:2000],rng.integers(0,N,4000)]))
    for it in range(iters):
        A=X[idx].astype(np.float64)
        # |base + A d| + m <= t
        Aub=np.vstack([np.column_stack([A,np.ones(len(idx))]),np.column_stack([-A,np.ones(len(idx))])])
        bub=np.concatenate([t[idx]-base[idx], t[idx]+base[idx]])
        c=np.zeros(n+1); c[-1]=-1
        r=linprog(c,A_ub=Aub,b_ub=bub,bounds=[(None,None)]*(n+1),method='highs')
        if r.status!=0: return None,None,None
        dv=r.x[:n]; m=r.x[n]
        full=base+X@dv.astype(np.float32) if False else base+X.astype(np.float64)@dv if X.shape[0]<0 else None
        full=base.copy()
        for j in range(n):
            if dv[j]!=0: full+=dv[j]*X[:,j]
        slack=t-np.abs(full); real=slack.min()
        if real>=m-1e-4*abs(m)-1e-7: return real*SC, dv, full
        if m<0: return m*SC, dv, full      # already infeasible on a subset
        bad=np.where(slack<m-1e-7)[0]
        bad=bad[np.argsort(slack[bad])[:3000]]
        idx=np.unique(np.concatenate([idx,bad]))
    return real*SC, dv, full
