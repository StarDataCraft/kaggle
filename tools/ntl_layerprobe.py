# NTL step 1 (own research, necogy): honest prompt-grouped CV + fixed 30-prompt holdout.
# Frozen Qwen3-4B-base early/mid-layer mean-pooled embeddings -> linear softmax probe,
# trained on real train folds (+ fidelity-weighted Open Pool v22 by crtproduction, CC BY-SA 4.0).
# Reports balanced acc, per-class recall, confusion, sibling-pair loss, per-prompt Hungarian assignment.
import os, glob, json, time, threading, math, numpy as np, pandas as pd, torch
from scipy.optimize import linear_sum_assignment
T0=time.time(); W='/kaggle/working'; os.makedirs(W,exist_ok=True)
def log(*a):
    print(f'[{time.time()-T0:7.0f}s]',*a,flush=True)
MAXLEN=384; LAYERS=[4,8,12,16,20,24,28]; PER_LABEL=1200; SEED=2026
tr_path=[p for p in glob.glob('/kaggle/input/**/train.csv',recursive=True) if 'name-that-llm' in p][0]
train=pd.read_csv(tr_path); log('train',train.shape,tr_path)
pp=glob.glob('/kaggle/input/**/ntl_open_pool.parquet',recursive=True)[0]
cols=['text','model','w']+(['flag_kb_proxy'] if True else [])
try: pool=pd.read_parquet(pp,columns=cols)
except Exception: pool=pd.read_parquet(pp,columns=['text','model','w'])
labels=sorted(train.model.unique()); L={m:i for i,m in enumerate(labels)}
pool=pool[pool.model.isin(labels)&pool.text.notna()].copy()
key=lambda s: s.str.strip().str[:200]
pool=pool[~key(pool.text).isin(set(key(train.text)))]
rng=np.random.default_rng(SEED); parts=[]
for m,g in pool.groupby('model'):
    w=g.w.fillna(0).clip(lower=0).values; w=w/w.sum() if w.sum()>0 else None
    n=min(PER_LABEL,len(g)); idx=rng.choice(len(g),n,replace=False,p=w); parts.append(g.iloc[idx])
pool=pd.concat(parts).reset_index(drop=True); log('pool sample',pool.shape)
texts=list(train.text.astype(str))+list(pool.text.astype(str)); NTR=len(train)
# ---- embeddings ----
from transformers import AutoTokenizer, AutoModelForCausalLM
cfgs=[p for p in glob.glob('/kaggle/input/**/config.json',recursive=True) if '4b' in p.lower() and 'qwen' in p.lower()]
mdir=os.path.dirname(sorted(cfgs,key=len)[0]); log('model',mdir)
tok=AutoTokenizer.from_pretrained(mdir); tok.padding_side='right'
if tok.pad_token is None: tok.pad_token=tok.eos_token
ngpu=torch.cuda.device_count(); log('gpus',ngpu)
order=np.argsort([len(t) for t in texts]); EMB=np.zeros((len(LAYERS),len(texts),0),dtype=np.float16)
res={}
MODELS={}
for g in range(max(ngpu,1)):
    dv=f'cuda:{g}'; m=AutoModelForCausalLM.from_pretrained(mdir,torch_dtype=torch.float16,device_map={'':dv}).eval()
    m.model.layers=m.model.layers[:max(LAYERS)]; m.config.num_hidden_layers=max(LAYERS); m.lm_head=None; MODELS[dv]=m; log('loaded',dv)
def worker(dev,idxs):
    m=MODELS[dev]
    out={}; bs=16
    for b in range(0,len(idxs),bs):
        ii=idxs[b:b+bs]; enc=tok([texts[i] for i in ii],truncation=True,max_length=MAXLEN,padding=True,return_tensors='pt').to(dev)
        with torch.no_grad():
            hs=m.model(**enc,output_hidden_states=True).hidden_states
        mask=enc['attention_mask'].clone().float(); mask[:,0]=0; mask=mask.unsqueeze(-1); den=mask.sum(1).clamp(min=1)
        v=torch.stack([(hs[l].float()*mask).sum(1)/den for l in LAYERS],0).cpu().numpy().astype(np.float16)
        for k,i in enumerate(ii): out[i]=v[:,k]
        if b%(bs*100)==0: log(dev,b,len(idxs))
    res[dev]=out
chunks=[order[g::max(ngpu,1)] for g in range(max(ngpu,1))]
ths=[threading.Thread(target=worker,args=(f'cuda:{g}',list(chunks[g]))) for g in range(max(ngpu,1))]
[t.start() for t in ths]; [t.join() for t in ths]
allv={}; [allv.update(r) for r in res.values()]
E=np.stack([allv[i] for i in range(len(texts))],1)  # (layers, N, H)
log('emb',E.shape); np.save(f'{W}/emb_train.npy',E[:,:NTR]); np.save(f'{W}/emb_pool.npy',E[:,NTR:])
pool[['model']].to_csv(f'{W}/pool_labels.csv',index=False)
del res,allv,MODELS; import gc; gc.collect(); torch.cuda.empty_cache()
# ---- CV ----
y_tr=train.model.map(L).values; y_po=pool.model.map(L).values
prompts=np.array(sorted(train.prompt_id.unique())); r2=np.random.default_rng(SEED); r2.shuffle(prompts)
hold=set(prompts[:30]); rest=prompts[30:]; folds=[set(rest[i::5]) for i in range(5)]
pid=train.prompt_id.values; is_hold=np.isin(pid,list(hold))
dev='cuda:0'; C=len(labels)
def fit_predict(Xa,ya,wa,Xb,wd,epochs=400):
    Xa=torch.tensor(Xa,device=dev,dtype=torch.float32); Xb=torch.tensor(Xb,device=dev,dtype=torch.float32)
    mu=Xa.mean(0); sd=Xa.std(0)+1e-5; Xa=(Xa-mu)/sd; Xb=(Xb-mu)/sd
    ya=torch.tensor(ya,device=dev); wa=torch.tensor(wa,device=dev,dtype=torch.float32); wa=wa/wa.mean()
    lin=torch.nn.Linear(Xa.shape[1],C).to(dev); opt=torch.optim.Adam(lin.parameters(),lr=3e-3,weight_decay=wd)
    for e in range(epochs):
        opt.zero_grad(); loss=(torch.nn.functional.cross_entropy(lin(Xa),ya,reduction='none')*wa).mean(); loss.backward(); opt.step()
    with torch.no_grad(): return torch.log_softmax(lin(Xb),1).cpu().numpy()
def bacc(y,p): return float(np.mean([np.mean(p[y==c]==c) for c in range(C) if (y==c).any()]))
def hung(lp,groups):
    pred=lp.argmax(1).copy()
    for g in np.unique(groups):
        ii=np.where(groups==g)[0]; r,c=linear_sum_assignment(-lp[ii]); pred[ii[r]]=c
    return pred
def make_train(idx_tr,feat,use_pool,pool_w):
    Xa=feat[0][idx_tr]; ya=y_tr[idx_tr]; wa=np.ones(len(idx_tr))
    if use_pool:
        Xa=np.concatenate([Xa,feat[1]]); ya=np.concatenate([ya,y_po]); wa=np.concatenate([wa,np.full(len(y_po),pool_w*len(idx_tr)/len(y_po))])
    return Xa,ya,wa
def feats(ls):
    ix=[LAYERS.index(l) for l in ls]
    return (np.concatenate([E[i,:NTR] for i in ix],1).astype(np.float32), np.concatenate([E[i,NTR:] for i in ix],1).astype(np.float32))
def cv(ls,use_pool,pool_w=1.0,wd=1e-3,return_oof=False):
    f=feats(ls); oof=np.zeros((NTR,C),dtype=np.float32)
    for fo in folds:
        va=np.isin(pid,list(fo)); trn=np.where(~va&~is_hold)[0]
        Xa,ya,wa=make_train(trn,f,use_pool,pool_w); oof[va]=fit_predict(Xa,ya,wa,f[0][va],wd)
    m=~is_hold; r={'layers':ls,'pool':use_pool,'pool_w':pool_w,'wd':wd,'cv_bacc':bacc(y_tr[m],oof[m].argmax(1)),'cv_bacc_hung':bacc(y_tr[m],hung(oof[m],pid[m]))}
    return (r,oof) if return_oof else r
results=[]
for l in LAYERS:
    for up in [False,True]:
        r=cv([l],up); results.append(r); log(r)
best1=sorted([r for r in results if r['pool']],key=lambda r:-r['cv_bacc'])[:3]
bestL=sorted([r['layers'][0] for r in best1])
for up in [False,True]:
    r=cv(bestL,up); results.append(r); log(r)
cand=max(results,key=lambda r:r['cv_bacc'])
for pw in [0.3,3.0]:
    if cand['pool']: r=cv(cand['layers'],True,pw,cand['wd']); results.append(r); log(r)
for wd in [1e-4,1e-2]:
    r=cv(cand['layers'],cand['pool'],cand['pool_w'],wd); results.append(r); log(r)
cand=max(results,key=lambda r:r['cv_bacc']); log('CHOSEN by CV',cand)
r,oof=cv(cand['layers'],cand['pool'],cand['pool_w'],cand['wd'],True)
np.save(f'{W}/oof_logp.npy',oof)
# holdout (never tuned): train on all 120 non-holdout prompts
f=feats(cand['layers']); trn=np.where(~is_hold)[0]; Xa,ya,wa=make_train(trn,f,cand['pool'],cand['pool_w'])
hl=fit_predict(Xa,ya,wa,f[0][is_hold],cand['wd']); np.save(f'{W}/holdout_logp.npy',hl)
yh=y_tr[is_hold]; m=~is_hold; po=oof[m].argmax(1); yo=y_tr[m]
conf=np.zeros((C,C),int); np.add.at(conf,(yo,po),1)
pairs=sorted([(int(conf[i,j]+conf[j,i]),labels[i],labels[j]) for i in range(C) for j in range(i+1,C)],reverse=True)[:15]
metrics={'labels':labels,'chosen':cand,'holdout_bacc':bacc(yh,hl.argmax(1)),'holdout_bacc_hung':bacc(yh,hung(hl,pid[is_hold])),
 'per_class_recall_cv':{labels[c]:float(np.mean(po[yo==c]==c)) for c in range(C)},'top_confused_pairs_cv':pairs,
 'confusion_cv':conf.tolist(),'all_results':results,'holdout_prompts':sorted(hold),'n_pool':int(len(pool)),'maxlen':MAXLEN,'runtime_s':time.time()-T0}
json.dump(metrics,open(f'{W}/metrics.json','w'),indent=1)
log('HOLDOUT',metrics['holdout_bacc'],metrics['holdout_bacc_hung']); log('PAIRS',pairs[:8]); log('RECALL',metrics['per_class_recall_cv'])
