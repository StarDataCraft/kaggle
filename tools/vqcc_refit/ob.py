# coordinate descent on the one-body angle words (eigen-decomposition unchanged) to lower error_1
from chem import *
s=state(w0,W0)
h=h1-0.5*eta*S+beta*I-np.tensordot(W0.ravel(),s['F'].reshape(R*C,N,N),1); ev,E=np.linalg.eigh(h)
perm=s['perm']; lam=ev[perm]
wd=words[:N].copy()
dec=lambda row: (lambda u: u/np.linalg.norm(u))(M.reconstruct_u_vectors(row[None,:]/(1<<(BROT-1)),edges)[0])
V=np.stack([dec(wd[j]) for j in range(N)])
res=(V.T*lam)@V-h
e=np.sum(res**2); print('e1 start',np.sqrt(e))
t1=time.time(); best=e
for sweep in range(20):
    acc=0
    for j in np.argsort(-np.abs(lam)):
        for k in range(N-1):
            for d in (1,-1,2,-2):
                row=wd[j].copy(); row[k]=(row[k]+d)%(1<<BROT)
                v=dec(row)
                new=res+lam[j]*(np.outer(v,v)-np.outer(V[j],V[j]))
                en=np.vdot(new,new)
                if en<e-1e-12: e=en; res=new; V[j]=v; wd[j]=row; acc+=1; break
            if time.time()-t1>float(sys.argv[1]): break
        if time.time()-t1>float(sys.argv[1]): break
    O=np.abs(V@E); qi,ii=linear_sum_assignment(-O); p2=np.empty(N,int); p2[qi]=ii
    print('sweep',sweep,'e1',np.sqrt(e),'accepted',acc,'perm same',bool((p2==perm).all()),f'{time.time()-t1:.0f}s',flush=True)
    np.save('ob_words.npy',wd)
    if acc==0 or time.time()-t1>float(sys.argv[1]): break
# verifier-style evaluation of the new table, then keep alternating with the verifier's own matching
def full(wd_):
    words_=words.copy(); words_[:N]=wd_
    return evaluate_words(inp,words_,edges,BROT)
r=full(wd); print('verifier metrics',{k:r[k] for k in ('error_1','error_2','lambda_eff','E_gap')})
for rnd in range(4):
    V=np.stack([dec(wd[j]) for j in range(N)]); O=np.abs(V@E); qi,ii=linear_sum_assignment(-O); p2=np.empty(N,int); p2[qi]=ii
    lam=ev[p2]; res=(V.T*lam)@V-h; e=np.vdot(res,res); print('round',rnd,'matched e1',np.sqrt(e),'changed rows',int((p2!=perm).sum())); 
    if (p2==perm).all(): break
    perm=p2
    for sweep in range(6):
        acc=0
        for j in np.argsort(-np.abs(lam)):
            for k in range(N-1):
                for d in (1,-1,2,-2):
                    row=wd[j].copy(); row[k]=(row[k]+d)%(1<<BROT); v=dec(row)
                    new=res+lam[j]*(np.outer(v,v)-np.outer(V[j],V[j])); en=np.vdot(new,new)
                    if en<e-1e-12: e=en; res=new; V[j]=v; wd[j]=row; acc+=1; break
        print('  sweep',sweep,np.sqrt(e),acc,flush=True)
        if acc<50: break
    np.save('ob_words.npy',wd)
r=full(wd); print('verifier metrics',{k:r[k] for k in ('error_1','error_2','lambda_eff','E_gap')})
