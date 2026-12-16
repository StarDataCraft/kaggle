# NTL GOLD PLAN step 2 v3 (longer passages: 384/320 tokens, more pool data, warm start from the v2 adapters; phase A stops at 100 min so the job fits the quota) (own reader, necogy). LoRA sequence-classifier fine-tunes of Qwen3 base models,
# phase A trained ONLY on the fidelity-weighted Open Pool v22 (crtproduction, CC BY-SA 4.0) and evaluated on ALL
# real train passages (honest transfer measure), phase B fine-tuned on the 120 non-holdout real prompts and
# evaluated on the fixed 30-prompt holdout (same split as necogy/ntl-qwen-layerprobe). Two configs in parallel (1 per GPU).
import os, sys, json, subprocess, time, glob
W='/kaggle/working'; os.makedirs(W,exist_ok=True)
WORKER = r'''
import os, sys, json, time, math, glob, numpy as np, pandas as pd, torch
from scipy.optimize import linear_sum_assignment
tag, size, per_label, maxlen, bs, accum, lr = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), float(sys.argv[7])
W='/kaggle/working'; T0=time.time(); SEED=2026
def log(*a): print(f'[{tag} {time.time()-T0:6.0f}s]',*a,flush=True)
torch.manual_seed(SEED); dev='cuda:0'
tr=[p for p in glob.glob('/kaggle/input/**/train.csv',recursive=True) if 'name-that-llm' in p][0]
train=pd.read_csv(tr); labels=sorted(train.model.unique()); L={m:i for i,m in enumerate(labels)}; C=len(labels)
pool=pd.read_parquet(glob.glob('/kaggle/input/**/ntl_open_pool.parquet',recursive=True)[0],columns=['text','model','w'])
pool=pool[pool.model.isin(labels)&pool.text.notna()]
key=lambda s: s.str.strip().str[:200]; pool=pool[~key(pool.text).isin(set(key(train.text)))]
rng=np.random.default_rng(SEED+7); parts=[]
for m,g in pool.groupby('model'):
    w=g.w.fillna(0).clip(lower=0).values; w=w/w.sum(); n=min(per_label,len(g)); parts.append(g.iloc[rng.choice(len(g),n,replace=False,p=w)])
pool=pd.concat(parts).sample(frac=1,random_state=SEED).reset_index(drop=True); log('pool',len(pool))
prompts=np.array(sorted(train.prompt_id.unique())); r2=np.random.default_rng(SEED); r2.shuffle(prompts); hold=set(prompts[:30])
is_hold=train.prompt_id.isin(hold).values; pid=train.prompt_id.values; y=train.model.map(L).values
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_cosine_schedule_with_warmup
import peft.import_utils as _pu; _pu.is_torchao_available=lambda *a,**k: False
try:
    import peft.tuners.lora.torchao as _pt; _pt.is_torchao_available=lambda *a,**k: False
except Exception as e: print('torchao patch',e)
from peft import LoraConfig, get_peft_model
cf=[p for p in glob.glob('/kaggle/input/**/config.json',recursive=True) if 'qwen' in p.lower() and f'/{size}-base/' in p.lower()]
mdir=os.path.dirname(sorted(cf,key=len)[0]); log('model',mdir)
tok=AutoTokenizer.from_pretrained(mdir); tok.padding_side='right'
if tok.pad_token is None: tok.pad_token=tok.eos_token
model=AutoModelForSequenceClassification.from_pretrained(mdir,num_labels=C,dtype=torch.float16,device_map={'':dev})
model.config.pad_token_id=tok.pad_token_id
if size!='0.6b':
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False}); model.enable_input_require_grads()
cfg=LoraConfig(r=16,lora_alpha=32,lora_dropout=0.05,target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'],modules_to_save=['score'],task_type='SEQ_CLS')
prev=glob.glob(f'/kaggle/input/**/{tag}_A_pool/adapter_config.json',recursive=True)
assert prev,'v2 adapter missing'
from peft import PeftModel
model=PeftModel.from_pretrained(model,os.path.dirname(prev[0]),is_trainable=True); log('warm start',prev[0])
for n,p in model.named_parameters():
    if p.requires_grad: p.data=p.data.float()
log('trainable',sum(p.numel() for p in model.parameters() if p.requires_grad))
def enc(texts): return tok(list(texts),truncation=True,max_length=maxlen,padding=True,return_tensors='pt').to(dev)
@torch.no_grad()
def predict(texts):
    model.eval(); out=np.zeros((len(texts),C),np.float32); o=np.argsort([len(t) for t in texts])
    for b in range(0,len(o),32):
        ii=o[b:b+32]
        with torch.autocast('cuda',dtype=torch.float16): lo=model(**enc([texts[i] for i in ii])).logits.float()
        out[ii]=torch.log_softmax(lo,1).cpu().numpy()
    model.train(); return out
def bacc(yy,p): return float(np.mean([np.mean(p[yy==c]==c) for c in range(C) if (yy==c).any()]))
def hung(lp,groups):
    pred=lp.argmax(1).copy()
    for g in np.unique(groups):
        ii=np.where(groups==g)[0]; r,c=linear_sum_assignment(-lp[ii]); pred[ii[r]]=c
    return pred
def evals(lp,mask,name):
    r={f'{name}_bacc':bacc(y[mask],lp[mask].argmax(1)),f'{name}_bacc_hung':bacc(y[mask],hung(lp[mask],pid[mask]))}; log(r); return r
def train_on(texts,labs,epochs,lr_,save_name,deadline=1e12):
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=lr_,weight_decay=0.01)
    steps=math.ceil(len(texts)/(bs*accum))*epochs; warm=max(1,min(100,steps//10)); prog=[0.0]; t_start=time.time()
    sch=torch.optim.lr_scheduler.LambdaLR(opt,lambda k: min((k+1)/warm,0.5*(1+math.cos(math.pi*min(prog[0],1.0)))+0.02))
    scaler=torch.amp.GradScaler(); model.train(); st=0; tl=0; last=time.time()
    for ep in range(epochs):
        perm=np.random.default_rng(SEED+ep).permutation(len(texts))
        for b in range(0,len(perm),bs):
            ii=perm[b:b+bs]; e=enc([texts[i] for i in ii]); yy=torch.tensor(labs[ii],device=dev)
            with torch.autocast('cuda',dtype=torch.float16): loss=torch.nn.functional.cross_entropy(model(**e).logits.float(),yy)/accum
            scaler.scale(loss).backward(); tl+=loss.item()
            if (b//bs+1)%accum==0:
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.0)
                st+=1; prog[0]=max(st/steps,(time.time()-t_start)/max(deadline-(t_start-T0),1) if deadline<1e11 else 0.0)
                scaler.step(opt); scaler.update(); opt.zero_grad(); sch.step()
                if st%100==0: log(f'{save_name} ep{ep} step {st}/{steps} loss {tl/100:.4f}'); tl=0
                if time.time()-last>1800: model.save_pretrained(f'{W}/{tag}_{save_name}'); last=time.time()
                if time.time()-T0>deadline: log(f'{save_name} deadline at step {st}/{steps}, seen {(b+bs)}/{len(perm)}'); model.save_pretrained(f'{W}/{tag}_{save_name}'); return
    model.save_pretrained(f'{W}/{tag}_{save_name}')
M={'tag':tag,'size':size,'per_label':per_label,'maxlen':maxlen,'lr':lr,'labels':labels,'holdout_prompts':sorted(hold)}
texts_tr=list(train.text.astype(str))
train_on(list(pool.text.astype(str)),pool.model.map(L).values,1,lr,'A_pool',deadline=6000)
lpA=predict(texts_tr); np.save(f'{W}/{tag}_A_train_logp.npy',lpA)
M.update(evals(lpA,np.ones(len(y),bool),'A_alltrain')); M.update(evals(lpA,is_hold,'A_holdout')); M.update(evals(lpA,~is_hold,'A_nonhold'))
pa=lpA.argmax(1); M['A_recall']={labels[c]:float(np.mean(pa[y==c]==c)) for c in range(C)}
conf=np.zeros((C,C),int); np.add.at(conf,(y,pa),1); M['A_confusion']=conf.tolist()
M['A_time_s']=time.time()-T0; json.dump(M,open(f'{W}/metrics_{tag}.json','w'),indent=1)
idx=np.where(~is_hold)[0]; train_on([texts_tr[i] for i in idx],y[idx],2,lr/2,'B_real')
lpB=predict(texts_tr); np.save(f'{W}/{tag}_B_train_logp.npy',lpB)
M.update(evals(lpB,is_hold,'B_holdout')); pb=lpB.argmax(1)
M['B_recall_holdout']={labels[c]:float(np.mean(pb[is_hold&(y==c)]==c)) for c in range(C)}
M['time_s']=time.time()-T0; json.dump(M,open(f'{W}/metrics_{tag}.json','w'),indent=1); log('DONE')
'''
open('/kaggle/working/worker.py','w').write(WORKER)
jobs=[('q17',"1.7b",3000,384,8,2,1e-4),('q4',"4b",1800,320,8,2,7e-5)]
ps=[]
for g,(tag,size,n,ml,bs,acc,lr) in enumerate(jobs):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(g))
    ps.append(subprocess.Popen([sys.executable,'/kaggle/working/worker.py',tag,size,str(n),str(ml),str(bs),str(acc),str(lr)],env=env))
for p in ps: p.wait()
os.remove('/kaggle/working/worker.py')
for f in sorted(glob.glob(f'{W}/metrics_*.json')):
    d=json.load(open(f)); print(f,{k:v for k,v in d.items() if 'bacc' in k},flush=True)
