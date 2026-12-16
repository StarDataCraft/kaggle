# Gradients + KKT test for the dfthcsos refit (continuous w, W; angle words fixed)
import sys, time, numpy as np
sys.path.insert(0,'../v'); sys.path.insert(1,'../run')
from dfthcsos.verify import load_inputs, evaluate_words
from dfthcsos.scoreinfra import dfthc_math as M
from scipy.optimize import linear_sum_assignment, nnls
t0=time.time()
inp=load_inputs('../best/c/dfthcsos/submission.npz'); z=np.load('../best/c/dfthcsos/submission.npz')
words=z['angle_words']; edges=z['tree_edges']; BROT=7
ref=inp.ref; S=np.asarray(inp.S,float); beta=float(inp.beta_1); eta=ref['electrons']; N=76
w0=np.asarray(inp.w,float).copy(); W0=np.asarray(inp.W,float).copy(); R,B,C=w0.shape
import os
if os.path.exists('ob_words.npy'): words=words.copy(); words[:76]=np.load('ob_words.npy')
U=M.reconstruct_u_vectors(words/(1<<(BROT-1)),edges); U=U/np.linalg.norm(U,axis=1,keepdims=True)
V1=U[:N]; u=U[N:].reshape(R,B,N)
P=np.einsum('rbp,rbq->rbpq',u,u).reshape(R,B,N*N)          # projectors
tei=np.asarray(ref['tei'],float); oei=np.asarray(ref['oei'],float)
h1=oei-0.5*np.einsum('prrq->pq',tei)
T=tei.reshape(N*N,N*N).copy(); I=np.eye(N)
T+=0.5*(np.outer(S.ravel(),I.ravel())+np.outer(I.ravel(),S.ravel()))
del tei
Eu=inp.energy_upper; FLOOR=3.914898
def state(w,W,grad=False):
    F=np.concatenate([w[r].T@P[r] for r in range(R)])     # (R*C, N*N)
    X=F.reshape(R*C,N,N)
    Wf=W.ravel()
    h1p=h1-0.5*eta*S+beta*I-np.tensordot(Wf,X,1)
    ev,E=np.linalg.eigh(h1p)
    qi,ii=linear_sum_assignment(-np.abs(V1@E)); perm=np.empty(N,int); perm[qi]=ii
    lam_j=ev[perm]; rec=(V1.T*lam_j)@V1; res1=rec-h1p; e1=np.linalg.norm(res1)
    G=F@F.T
    FT=F@T
    e2sq=np.sum(G*G)-2*np.sum(FT*F)+np.sum(T*T)
    lh1=np.abs(ev).sum()
    wB=W+w.sum(1); Src=np.abs(w).sum(1)+np.abs(wB)
    lam=lh1+0.25*np.sum(Src**2)
    Esos=ref['ecore']-eta*beta-(lh1-ev.sum())-0.5*np.sum(W**2); Eg=Eu-Esos
    obj=np.sqrt(Eg*(2*lam-Eg))
    out=dict(obj=obj,perm=perm,E=E,e1=e1,e2=float(np.sqrt(max(e2sq,0))),Eg=Eg,lam=lam,F=F,G=G,FT=FT)
    if not grad: return out
    def chain(dX=None,dh=None,dW=None):
        gX=np.zeros((R*C,N*N)) if dX is None else dX.copy()
        gW=np.zeros(R*C) if dW is None else dW.ravel().copy()
        if dh is not None:
            gX-=np.outer(Wf,dh.ravel()); gW-=F@dh.ravel()
        gw=np.stack([P[r]@gX[r*C:(r+1)*C].T for r in range(R)])   # (R,B,C)
        return gw, gW.reshape(R,C)
    # error_2
    e2=out['e2']; g2=chain(dX=(2.0/e2)*(G@F-FT))
    # error_1
    a=np.einsum('jp,pq,jq->j',V1,res1,V1)
    Ep=E[:,perm]
    g1=chain(dh=((Ep*a)@Ep.T-res1)/e1)
    # one-norm pieces
    dlh1=(E*np.sign(ev))@E.T
    sw=0.5*Src[:,None,:]*np.sign(w); sB=0.5*Src*np.sign(wB)
    base1=chain(dh=dlh1)
    dlam=(base1[0]+sw+sB[:,None,:], base1[1]+sB)
    t=chain(dh=dlh1-I, dW=W)
    dEg=(t[0],t[1])
    cl=Eg/obj; ce=(lam-Eg)/obj
    gobj=(cl*dlam[0]+ce*dEg[0], cl*dlam[1]+ce*dEg[1])
    out.update(g1=g1,g2=g2,gEg=dEg,gobj=gobj,l1w=cl*0.5*Src)
    return out
