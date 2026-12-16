# error(x) and rotation control bits b_k(x) for every x of the invsqrt circuit
import sys, time, numpy as np, multiprocessing as mp
sys.path.insert(0,'../run'); sys.path.insert(1,'../data/verifiers/invsqrt/verifiers/invsqrt')
import kickmix as km, verify_submission_invsqrt as V
L=open('invsqrt.kmx').read().splitlines()
out=[];k=0;angles=[];fine_lines=[]
for l in L:
    t=l.split()
    if t and t[0]=='Z_POW' and len(t[2])>10:
        assert len(t)==3
        out.append(f'CX {t[1]} q{36+k}'); angles.append(t[2]); fine_lines.append(len(out)); k+=1
    out.append(l)
open('probe.kmx','w').write('\n'.join(out)+'\n')
assert k==33
c=km.Circuit.from_file('probe.kmx')
spec_max=3*(2**10-2)**2; W=22
xreg=km.array([km.q(i) for i in range(W)]); anc=km.array([km.q(36+i) for i in range(33)])
B=int(sys.argv[2]) if len(sys.argv)>2 else 4096
def run(task):
    s,e=task
    sim=km.Simulator(batch_size=B,debug_print=False,seed=12345)
    xs_all=np.arange(s,e,dtype=np.uint64)+1
    theta=np.empty(len(xs_all),np.uint64); bits=np.empty(len(xs_all),np.uint64)
    for a in range(0,len(xs_all),B):
        xs=xs_all[a:a+B]; n=len(xs)
        full=np.concatenate([xs,np.ones(B-n,np.uint64)]) if n<B else xs
        sim.clear_for_shot(); sim.write_across_shots(xreg,V.to_bits(full,W)); sim.do(c)
        theta[a:a+n]=[V.half_turns_to_units(sim.read_shot_phase(i)) for i in range(n)]
        bits[a:a+n]=V.from_bits(sim.read_across_shots(anc))[:n]
    return s,theta,bits
if __name__=='__main__':
    N=int(sys.argv[1]) or spec_max
    t=time.time()
    tasks=[(s,min(s+B*16,N)) for s in range(0,N,B*16)]
    th=np.empty(N,np.uint64); bt=np.empty(N,np.uint64)
    with mp.get_context('fork').Pool(2) as p:
        for s,theta,bits in p.imap_unordered(run,tasks):
            th[s:s+len(theta)]=theta; bt[s:s+len(bits)]=bits
    np.savez('errs.npz',theta=th,bits=bt,angles=np.array(angles))
    print('done',N,time.time()-t)
