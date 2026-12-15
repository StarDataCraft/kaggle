# Santa 2026: replay-verify programs from several submission CSVs, keep the shortest valid per puzzle.
import csv, json, sys, glob
csv.field_size_limit(10**9)
def load_puzzles(p):
    P={}
    for r in csv.DictReader(open(p)):
        P[r['id']]=(json.loads(r['starting_values']),json.loads(r['targets']),int(r['value_limit']),int(r['registers']))
    return P
def ok(pz,code):
    start,targets,lim,size=pz
    regs=list(start)+[0]*(size-len(start)); seen=set(start)
    for ins in code:
        try: op,a,b,d=ins
        except Exception: return False
        if op not in ('+','-','*','/'): return False
        if any(type(v) is not int or not 0<=v<size for v in (a,b,d)): return False
        x,y=regs[a],regs[b]
        if op=='+': z=x+y
        elif op=='-': z=x-y
        elif op=='*': z=x*y
        else:
            if y==0 or x%y: return False
            z=x//y
        if not 0<z<=lim: return False
        regs[d]=z; seen.add(z)
    return set(targets)<=seen
if __name__=='__main__':
    P=load_puzzles(sys.argv[1]); out=sys.argv[2]; files=sys.argv[3:]
    best={}; src={}
    for f in files:
        tot=0; bad=0; n=0
        for r in csv.DictReader(open(f)):
            if r['id'] not in P: continue
            code=json.loads(r['program']); n+=1
            if not ok(P[r['id']],code): bad+=1; continue
            tot+=len(code)
            if r['id'] not in best or len(code)<len(best[r['id']]): best[r['id']]=code; src[r['id']]=f
        print(f'{f}: rows {n} invalid {bad} total(valid) {tot}')
    miss=set(P)-set(best)
    print('missing',len(miss),'merged total',sum(len(v) for v in best.values()))
    with open(out,'w',newline='') as g:
        w=csv.writer(g); w.writerow(['id','program'])
        for i in P: w.writerow([i,json.dumps(best[i],separators=(',',':'))])
    from collections import Counter; print(Counter(src.values()).most_common())
