# GF(2): which data changes can be written without extra Toffolis?
from tr import *
cc=[i for i,l in enumerate(ops) if l.startswith('CCX')]
sim=km.Simulator(batch_size=n,debug_print=False,seed=1)
bits=(np.arange(n)[None,:]>>np.arange(11)[:,None])&1==1
sim.write_across_shots(km.array([km.q(i) for i in range(11)]),bits)
allq=km.array([km.q(i) for i in range(128)])
NA=1219; vecs=[np.ones(NA,bool)]+[bits[i,:NA] for i in range(11)]
prev=0; circs=[]
for c in cc:
    if c>prev:
        open(SEG,'w').write('\n'.join(decl+ops[prev:c])+'\n'); sim.do(km.Circuit.from_file(SEG))
    st=sim.read_across_shots(allq)
    q=[int(x[1:]) for x in ops[c].split()[1:4]]
    vecs.append((st[q[0]]&st[q[1]])[:NA]); prev=c
A=[int.from_bytes(np.packbits(v,bitorder='little').tobytes(),'little') for v in vecs]
mask_out=((1<<NA)-1) ^ ((1<<76)-1)
def rank(vs):
    piv={}; r=0
    for v in vs:
        while v:
            h=v.bit_length()-1
            if h in piv: v^=piv[h]
            else: piv[h]=v; r+=1; break
    return r
print('generators',len(A),'rank all',rank(A),'rank outside one-body',rank([a&mask_out for a in A]),'=> free one-body dims',rank(A)-rank([a&mask_out for a in A]))
# basis of the free subspace
piv={}
free=[]
for i,a in enumerate(A):
    v=a; comb=1<<i
    while v&mask_out:
        h=(v&mask_out).bit_length()-1
        if h in piv: pv,pc=piv[h]; v^=pv; comb^=pc
        else: piv[h]=(v,comb); break
    else:
        if v: free.append((v,comb))
for v,comb in free:
    idx=[a for a in range(76) if v>>a&1]; print('support',len(idx),idx[:20],'uses',bin(comb).count('1'))
import json,os
json.dump([[a for a in range(76) if v>>a&1] for v,c in free], open('free_'+os.environ.get('KMX','a0.kmx')+'.json','w'))
