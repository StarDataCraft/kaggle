# alternate (a) w,W descent under e2/E_gap(/e1) and (b) one-body word coordinate descent
from chem import *
import os
TE2=0.02-3e-11; TEG=FLOOR+1.5e-11; TE1=0.02-2e-6
feas=lambda s: s['e1']<=0.02-1e-9 and s['e2']<=0.02-1e-11 and s['Eg']>FLOOR+5e-12
dot=lambda a,b: np.vdot(a[0],b[0])+np.vdot(a[1],b[1])
dec=lambda row: (lambda u: u/np.linalg.norm(u))(M.reconstruct_u_vectors(row[None,:]/(1<<(BROT-1)),edges)[0])
wd=words[:N].copy()
def descend(w,W,secs):
    """one-body words -> lower e1 for the current w,W (verifier's own matching)"""
    global wd
    F=np.concatenate([w[r].T@P[r] for r in range(R)])
    h=h1-0.5*eta*S+beta*I-np.tensordot(W.ravel(),F.reshape(R*C,N,N),1); ev,E=np.linalg.eigh(h)
    V=V1.copy(); t=time.time()
    O=np.abs(V@E); qi,ii=linear_sum_assignment(-O); perm=np.empty(N,int); perm[qi]=ii
    lam=ev[perm]; res=(V.T*lam)@V-h; e=np.vdot(res,res)
    for j in np.argsort(-np.abs(lam)):
        for k in range(N-1):
            for d in (1,-1,2,-2):
                row=wd[j].copy(); row[k]=(row[k]+d)%(1<<BROT); v=dec(row)
                new=res+lam[j]*(np.outer(v,v)-np.outer(V[j],V[j])); en=np.vdot(new,new)
                if en<e-1e-12: e=en; res=new; V[j]=v; wd[j]=row; break
        if time.time()-t>secs: break
    V1[:]=V
w,W=w0.copy(),W0.copy()
if os.path.exists('opt_wW.npz'): d_=np.load('opt_wW.npz'); w,W=d_['w'],d_['W']
s=state(w,W,True); t=3e-4; t1=time.time(); it=0; LIM=float(sys.argv[1]); start=46.86222090584498; acc=0
while time.time()-t1<LIM:
    it+=1; nz=w!=0; free=lambda a:(a[0]*nz,a[1])
    cons=[free(s['g2']),free((-s['gEg'][0],-s['gEg'][1]))]
    if s['e1']>0.02-4e-4: cons.append(free(s['g1']))
    g=free(s['gobj'])
    while True:
        J=np.array([[dot(a,b) for b in cons] for a in cons]); sc=np.sqrt(np.diag(J))
        mu=-np.linalg.solve(J/np.outer(sc,sc),np.array([dot(a,g) for a in cons])/sc)/sc
        if len(cons)==3 and mu[2]<0: cons=cons[:2]; continue
        break
    p=(g[0]+sum(m*a[0] for m,a in zip(mu,cons)), g[1]+sum(m*a[1] for m,a in zip(mu,cons)))
    wn=w-t*p[0]; wn[(np.sign(wn)!=np.sign(w))&nz]=0; Wn=W-t*p[1]
    n=state(wn,Wn)
    for k in range(3):
        if feas(n): break
        ng=state(wn,Wn,True); fz=wn!=0; fr=lambda a:(a[0]*fz,a[1])
        A=[fr(ng['g2']),fr((-ng['gEg'][0],-ng['gEg'][1]))]; c=[ng['e2']-TE2,TEG-ng['Eg']]
        if ng['e1']>TE1: A.append(fr(ng['g1'])); c.append(ng['e1']-TE1)
        J2=np.array([[dot(a,b) for b in A] for a in A]); sc=np.sqrt(np.diag(J2))
        lm=np.linalg.solve(J2/np.outer(sc,sc),np.array(c)/sc)/sc
        new=wn-sum(m*a[0] for m,a in zip(lm,A)); new[(np.sign(new)!=np.sign(wn))&fz]=0
        wn=new; Wn=Wn-sum(m*a[1] for m,a in zip(lm,A)); n=state(wn,Wn)
    ok=feas(n) and n['obj']<s['obj']
    print(it,f"t {t:.1e} |p| {np.sqrt(dot(p,p)):.3f} obj {n['obj']:.9f} gain {start-n['obj']:+.3e} e1 {n['e1']:.6f} e2 {n['e2']-0.02:+.1e} eg {n['Eg']-FLOOR:+.1e} ok {ok} {time.time()-t1:.0f}s",flush=True)
    if ok:
        w,W=wn,Wn; t*=1.7; acc+=1
        if n['e1']>0.02-1.5e-3 and acc%3==0: descend(w,W,6)
        s=state(w,W,True); np.savez('opt_wW.npz',w=w,W=W); np.save('ob_words.npy',wd)
    else:
        t*=0.4
        if n['e1']>0.02-4e-4 or t<3e-6:
            descend(w,W,8); s=state(w,W,True); np.save('ob_words.npy',wd); t=max(t,1e-4); print('  descend -> e1',s['e1'],flush=True)
print('final gain',start-s['obj'],'obj',s['obj'],'e1',s['e1'],'e2',s['e2'],'Eg',s['Eg'],'iters',it)
