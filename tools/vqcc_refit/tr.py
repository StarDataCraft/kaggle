# trace qubit values over all addresses at chosen op positions (GF(2) view of the loader)
import sys, numpy as np
sys.path.insert(0,'../run'); import kickmix as km
L=open(__import__('os').environ.get('KMX','a0.kmx')).read().splitlines()
decl=[l for l in L if l.startswith(('APPEND','REGISTER'))]; ops=[l for l in L if l and not l.startswith(('APPEND','REGISTER'))]
n=2048
SEG='seg'+__import__('os').environ.get('KMX','a0.kmx')
def run_prefix(cuts):
    sim=km.Simulator(batch_size=n,debug_print=False,seed=1); out=[]; prev=0
    sel=km.array([km.q(i) for i in range(11)])
    bits=(np.arange(n)[None,:]>>np.arange(11)[:,None])&1==1
    sim.write_across_shots(sel,bits)
    allq=km.array([km.q(i) for i in range(128)])
    for c in cuts:
        seg=ops[prev:c]; open(SEG,'w').write('\n'.join(decl+seg)+'\n')
        sim.do(km.Circuit.from_file(SEG)); prev=c
        out.append(sim.read_across_shots(allq).copy())
    return out
