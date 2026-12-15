# VQCC private-salt audit (necogy). Candidate = goodpjw2008/qcc-past-the-one-norm-kink-lb-33-6390 output
# (credits: goodpjw2008, Aaron Flouro, maoxin123, varianceofx, Atakan Aldemir, Ertugrul Ozer, kalidenaiarys,
# Vladislav Lavrentev, Konrad). Baseline = our current 33.63890 archive (Kaliden Aiarys V4 via areebbb).
# Own idea: paired multi-salt re-verification of the salted tasks (invsqrt, dqi) + deterministic chemistry check.
import json, os, sys, subprocess, time, hashlib, zipfile, tempfile
from pathlib import Path
INPUT, WORK = Path('/kaggle/input'), Path('/kaggle/working')
T0 = time.time(); OUT = {'runs': []}
def log(*a): print(f'[{(time.time()-T0)/60:6.1f} min]', *a, flush=True)
def sha(b): return hashlib.sha256(b).hexdigest()
ROOT = next(p.parents[2] for p in INPUT.rglob('verify_submission_invsqrt.py') if p.parent.name == 'invsqrt')
log('ROOT', ROOT)
CAND_INV = 'eea0b104ab5603ca3988325b6dfdd2ef6f0b299c1f6c2c7a59cd9b9ede400147'
CAND_DQI = 'ecf0e293e94f283dc1f7e9869894576be7bde319986427e07c4e2499d4a02a87'
BASE_INV = '339c232546dc31bb70d689ee07b884105f74f724380a2f524885ec743a977678'
BASE_DQI = 'e24f98be90451fdf6f7a60732d029b47a27f02b6c07ff32382e66dc9e084a27e'
found = {}
tmp = Path(tempfile.mkdtemp())
for z in INPUT.rglob('*.zip'):
    try:
        with zipfile.ZipFile(z) as zf:
            names = zf.namelist()
            if 'invsqrt.kmb' not in names: continue
            h = sha(zf.read('invsqrt.kmb')); d = sha(zf.read('dqi.kmb'))
            tag = 'cand' if (h, d) == (CAND_INV, CAND_DQI) else 'base' if (h, d) == (BASE_INV, BASE_DQI) else None
            log('zip', z, h[:8], d[:8], tag)
            if tag and tag not in found:
                dst = tmp / tag; zf.extractall(dst); found[tag] = dst; OUT[tag + '_zip'] = str(z)
    except Exception as e: log('skip', z, e)
assert 'cand' in found, 'candidate archive not found'
env = dict(os.environ, PYTHONPATH=f"{ROOT/'kickmix'}:{ROOT/'verifiers'}")
def run(task, tag, salt):
    script = ROOT / 'verifiers' / task / f'verify_submission_{task}.py'
    cmd = [sys.executable, str(script), str(found[tag] / f'{task}.kmb')] + (['--salt', salt] if salt else [])
    t = time.time(); p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    txt = p.stdout; i = txt.find('{')
    try: r = json.loads(txt[i:])
    except Exception: r = {'status': 'PARSE_FAIL', 'stdout_tail': txt[-800:], 'stderr_tail': p.stderr[-800:]}
    keep = {k: r.get(k) for k in ('status', 'score', 'error', 'worst_error_over_tolerance', 'failed_shots', 'value_errors', 'phase_errors', 'verified_shots', 'num_qubits')}
    row = dict(task=task, tag=tag, salt=salt, minutes=round((time.time()-t)/60, 2), **keep)
    if keep['status'] != 'PASS': row['stderr_tail'] = p.stderr[-600:]; row['stdout_tail'] = txt[-300:]
    OUT['runs'].append(row); log(json.dumps(row))
    (WORK / 'audit.json').write_text(json.dumps(OUT, indent=1))
# chemistry (deterministic) for candidate
try:
    sys.path[:0] = [str(ROOT/'kickmix'), str(ROOT/'verifiers')]
    from dfthcsos.verify import verify as chem
    c = chem(str(found['cand'] / 'dfthcsos'))
    OUT['chem_cand'] = {k: c.get(k) for k in ('status', 'score')}; log('CHEM', OUT['chem_cand'])
except Exception as e:
    OUT['chem_cand'] = {'status': 'ERROR', 'error': str(e)}; log('CHEM error', e)
(WORK / 'audit.json').write_text(json.dumps(OUT, indent=1))
SALTS = ['necogy-salt-a', 'necogy-salt-b', 'necogy-salt-c']
for s in SALTS:
    run('dqi', 'cand', s)
for s in SALTS:
    for tag in ('cand', 'base'):
        if tag in found: run('invsqrt', tag, s)
OUT['done'] = True; (WORK / 'audit.json').write_text(json.dumps(OUT, indent=1)); log('DONE')
