# NTL own pipeline (necogy, own work): two Qwen3 LoRA sequence classifiers (necogy/ntl-pool-lora-reader, phase B)
# + frozen Qwen3-4B mean-pool linear probe (necogy/ntl-qwen-layerprobe), equal-weight log-prob average,
# own prompt grouping (TF-IDF, capacity-constrained clustering) and one-to-one assignment inside each group.
# Data credit: Open Pool v22 by crtproduction (CC BY-SA 4.0). Base models: Qwen3 (Apache-2.0).
# A commit run (tiny sample test) re-scores the 30 fixed holdout prompts; the hidden rerun predicts the test set.
import os, glob, json, gc, time, numpy as np, pandas as pd, torch
from scipy.optimize import linear_sum_assignment
from sklearn.feature_extraction.text import TfidfVectorizer
T0 = time.time(); W = '/kaggle/working'; SEED = 2026
def log(*a): print(f'[{time.time()-T0:6.0f}s]', *a, flush=True)
def find(pattern, must=''):
    c = sorted([p for p in glob.glob('/kaggle/input/**/' + pattern, recursive=True) if must in p], key=len)
    assert c, f'missing input {pattern} {must}'
    return c[0]
def group_prompts(texts, size=18, iters=30, seed=0):
    """Capacity-constrained clustering of passages into groups that answer the same prompt."""
    n = len(texts)
    k = max(1, int(round(n / size)))
    if k == 1:
        return np.zeros(n, int)
    cap = int(np.ceil(n / k))
    Xw = TfidfVectorizer(sublinear_tf=True, stop_words='english', ngram_range=(1, 2), min_df=1, max_df=0.5).fit_transform(texts)
    Xc = TfidfVectorizer(sublinear_tf=True, analyzer='char_wb', ngram_range=(4, 5), min_df=2, max_df=0.5).fit_transform(texts)
    S = 0.6 * (Xw @ Xw.T).toarray() + 0.4 * (Xc @ Xc.T).toarray()
    np.fill_diagonal(S, 0)
    # greedy seeding: densest unassigned passage plus its nearest unassigned neighbours
    lab = -np.ones(n, int)
    top = np.sort(S, axis=1)[:, -(size - 1):].sum(1)
    g = 0
    for i in np.argsort(-top):
        if lab[i] >= 0 or g >= k:
            continue
        free = np.where(lab < 0)[0]
        free = free[free != i]
        nb = free[np.argsort(-S[i, free])][:size - 1]
        lab[i] = g
        lab[nb] = g
        g += 1
    # refine with a balanced assignment (each cluster has `cap` slots)
    for it in range(iters):
        M = np.zeros((n, k), np.float32)
        m = lab >= 0
        M[np.where(m)[0], lab[m]] = 1
        cnt = M.sum(0)
        A = (S @ M) / np.maximum(cnt - M, 1)
        cost = -np.repeat(A, cap, axis=1)
        r, c = linear_sum_assignment(cost)
        new = lab.copy()
        new[r] = c // cap
        if (new == lab).all():
            break
        lab = new
    return lab

train = pd.read_csv(find('train.csv', 'name-that-llm'))
test = pd.read_csv(find('test.csv', 'name-that-llm'))
sample = pd.read_parquet(find('sample_submission.parquet', 'name-that-llm'))
labels = sorted(train.model.unique()); C = len(labels); y_tr = train.model.map({m: i for i, m in enumerate(labels)}).to_numpy()
prompts = np.array(sorted(train.prompt_id.unique())); r2 = np.random.default_rng(SEED); r2.shuffle(prompts); hold = set(prompts[:30])
is_hold = train.prompt_id.isin(hold).to_numpy()
VALIDATE = len(test) < 200
if VALIDATE:
    ev = train[is_hold].reset_index(drop=True); texts = list(ev.text.astype(str)); probe_idx = np.where(~is_hold)[0]
else:
    texts = list(test.text.astype(str)); probe_idx = np.arange(len(train))
log('mode', 'validate' if VALIDATE else 'test', 'n', len(texts))
dev = 'cuda:0'
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForSequenceClassification
import peft.import_utils as _pu; _pu.is_torchao_available = lambda *a, **k: False
try:
    import peft.tuners.lora.torchao as _pt; _pt.is_torchao_available = lambda *a, **k: False
except Exception as e: print('torchao patch', e)
from peft import PeftModel
def model_dir(size):
    c = [p for p in glob.glob('/kaggle/input/**/config.json', recursive=True) if 'qwen' in p.lower() and f'/{size}-base/' in p.lower()]
    assert c, 'missing base model ' + size
    return os.path.dirname(sorted(c, key=len)[0])
def load_tok(mdir):
    tok = AutoTokenizer.from_pretrained(mdir); tok.padding_side = 'right'
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    return tok
def reader(tag, size):
    mdir = model_dir(size); tok = load_tok(mdir)
    base = AutoModelForSequenceClassification.from_pretrained(mdir, num_labels=C, dtype=torch.float16, device_map={'': dev})
    base.config.pad_token_id = tok.pad_token_id
    adir = os.path.dirname(find('adapter_config.json', f'{tag}_B_real'))
    model = PeftModel.from_pretrained(base, adir).eval()
    assert json.load(open(find(f'metrics_{tag}.json')))['labels'] == labels
    out = np.zeros((len(texts), C), np.float32); o = np.argsort([len(t) for t in texts])
    with torch.no_grad():
        for b in range(0, len(o), 32):
            ii = o[b:b+32]; e = tok([texts[i] for i in ii], truncation=True, max_length=256, padding=True, return_tensors='pt').to(dev)
            with torch.autocast('cuda', dtype=torch.float16): lo = model(**e).logits.float()
            out[ii] = torch.log_softmax(lo, 1).cpu().numpy()
    del model, base; gc.collect(); torch.cuda.empty_cache(); log('reader done', tag, adir)
    return out
def probe():
    LAYERS = [4, 8, 12, 16, 20, 24, 28]; USE = [8, 20, 24]
    mdir = model_dir('4b'); tok = load_tok(mdir)
    m = AutoModelForCausalLM.from_pretrained(mdir, torch_dtype=torch.float16, device_map={'': dev}).eval()
    m.model.layers = m.model.layers[:max(LAYERS)]; m.config.num_hidden_layers = max(LAYERS); m.lm_head = None
    feat = [None] * len(texts); o = np.argsort([len(t) for t in texts])
    with torch.no_grad():
        for b in range(0, len(o), 16):
            ii = o[b:b+16]; enc = tok([texts[i] for i in ii], truncation=True, max_length=384, padding=True, return_tensors='pt').to(dev)
            hs = m.model(**enc, output_hidden_states=True).hidden_states
            mask = enc['attention_mask'].clone().float(); mask[:, 0] = 0; mask = mask.unsqueeze(-1); den = mask.sum(1).clamp(min=1)
            v = torch.cat([(hs[l].float() * mask).sum(1) / den for l in USE], 1).cpu().numpy().astype(np.float16)
            for k, i in enumerate(ii): feat[i] = v[k]
    del m; gc.collect(); torch.cuda.empty_cache(); log('probe embeddings done')
    Xe = np.stack(feat).astype(np.float32)
    ix = [LAYERS.index(l) for l in USE]
    Et = np.load(find('emb_train.npy'), mmap_mode='r'); Ep = np.load(find('emb_pool.npy'), mmap_mode='r')
    Xt = np.concatenate([np.asarray(Et[i]) for i in ix], 1).astype(np.float32)[probe_idx]
    Xp = np.concatenate([np.asarray(Ep[i]) for i in ix], 1).astype(np.float32)
    pl = pd.read_csv(find('pool_labels.csv'))
    yp = pl.model.map({m_: i for i, m_ in enumerate(labels)}).to_numpy()
    Xa = np.concatenate([Xt, Xp]); ya = np.concatenate([y_tr[probe_idx], yp])
    wa = np.concatenate([np.ones(len(probe_idx)), np.full(len(yp), len(probe_idx) / len(yp))])
    torch.manual_seed(SEED)
    Xa = torch.tensor(Xa, device=dev); mu = Xa.mean(0); sd = Xa.std(0) + 1e-5; Xa -= mu; Xa /= sd
    Xb = (torch.tensor(Xe, device=dev) - mu) / sd
    ya = torch.tensor(ya, device=dev); wa = torch.tensor(wa, device=dev, dtype=torch.float32); wa = wa / wa.mean()
    lin = torch.nn.Linear(Xa.shape[1], C).to(dev); opt = torch.optim.Adam(lin.parameters(), lr=3e-3, weight_decay=0.01)
    for _ in range(400):
        opt.zero_grad(); loss = (torch.nn.functional.cross_entropy(lin(Xa), ya, reduction='none') * wa).mean(); loss.backward(); opt.step()
    with torch.no_grad(): out = torch.log_softmax(lin(Xb), 1).cpu().numpy()
    del Xa, Xb; gc.collect(); torch.cuda.empty_cache(); log('probe done')
    return out
def norm(a):
    a = a - a.max(1, keepdims=True); p = np.exp(a); p /= p.sum(1, keepdims=True); return np.log(p + 1e-12)
M = {'q17': reader('q17', '1.7b'), 'q4': reader('q4', '4b'), 'probe': probe()}
ens = sum(norm(v) for v in M.values()) / len(M)
groups = group_prompts(texts)
def assign(lp, g):
    pred = lp.argmax(1).copy()
    for k in np.unique(g):
        ii = np.where(g == k)[0]; r, c = linear_sum_assignment(-lp[ii]); pred[ii[r]] = c
    return pred
np.save(f'{W}/ens_logp.npy', ens); np.save(f'{W}/groups.npy', groups)
for n, v in M.items(): np.save(f'{W}/{n}_logp.npy', v)
pred = assign(ens, groups)
if VALIDATE:
    yv = y_tr[is_hold]
    bacc = lambda p: float(np.mean([np.mean(p[yv == c] == c) for c in range(C)]))
    res = {n: [bacc(v.argmax(1)), bacc(assign(norm(v), groups))] for n, v in M.items()}
    res['ensemble'] = [bacc(ens.argmax(1)), bacc(pred)]
    res['ensemble_true_groups'] = bacc(assign(ens, ev.prompt_id.to_numpy(dtype=object)))
    log('HOLDOUT', res); json.dump(res, open(f'{W}/metrics.json', 'w'), indent=1)
    sub = sample.copy(); sub['model'] = labels[0]
else:
    sizes = np.bincount(groups); log('groups', len(sizes), 'size min/max', sizes.min(), sizes.max())
    sub = test[['id']].copy(); sub['model'] = [labels[i] for i in pred]
    sub = sample[['id']].merge(sub, on='id', how='left'); assert sub.model.notna().all()
sub.to_parquet(f'{W}/submission.parquet.tmp', index=False); os.replace(f'{W}/submission.parquet.tmp', f'{W}/submission.parquet')
log('DONE', sub.shape)
