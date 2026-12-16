
# ===================== necogy: paired coordinate-descent tuning of the public H25c constants =====================
# Hypothesis: a joint numeric refinement of the V9 (H25c) constants lowers loss on unseen public scenarios.
# Tune set drives acceptance; the holdout set is evaluated once at the end (base vs tuned) and never steers.
import os, sys, time, json, subprocess, multiprocessing as mp
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np

SMOKE = os.environ.get('SB_SMOKE') == '1'
STEPS = 96 if SMOKE else 14 * 288
BUDGET_S = 600 if SMOKE else 10.3 * 3600
OUT = Path(os.environ.get('SB_OUT', '/kaggle/working'))
T0 = time.time()
BASE_CLS = CANDIDATES['H25c_ahu_cold_lead92_h19a']

def scenarios():
    root = DATA_ROOT / 'smart_buildings' / 'training_scenarios'
    by_st = {}
    for p in sorted(root.glob('*/*/config.gin')):
        d = p.parent; by_st.setdefault(d.name.split('_')[0], []).append(d)
    tune, hold = [], []
    for st, ds in sorted(by_st.items()):
        take = 2 if st in ('fairbanks', 'denver') else 1
        tune += ds[:take]; hold += ds[take:take + 2]
    gen = OUT / 'sb_extra_scenarios'
    builds = sorted({d.parent.name for d in root.glob('*/*')})
    cold = []
    for i, b in enumerate(builds):
        w = f'minneapolis_{i+1}'; target = gen / b / w
        try:
            subprocess.run([sys.executable, '-m', 'smart_buildings.run_scenario_generator', '--buildings', b,
                            '--weathers', w, '--output-dir', str(gen)], cwd=str(DATA_ROOT), check=True,
                           capture_output=True, text=True, timeout=900)
        except Exception as exc:
            print('generator failed', b, w, str(getattr(exc, 'stderr', exc))[-300:], flush=True)
        if (target / 'config.gin').exists():
            cold.append(target)
        if SMOKE: break
    tune += cold[:4]; hold += cold[4:]
    return tune, hold

def episode(job):
    cfg_dir, over = job
    os.chdir(str(DATA_ROOT))
    from smart_buildings import evaluate as ev
    from smart_buildings.smart_control.utils.scenario_generator import SimulationTracker
    cfg_dir = Path(cfg_dir)
    env = ev.load_hybrid_environment(cfg_dir / 'config.gin')
    tr = SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
    env.metrics_path = None; env._occupancy_normalization_constant = 125.0
    cls = type('Tuned', (BASE_CLS,), dict(over))
    spec = env.action_spec()
    pol = ev.initialize_policy(cls, ev.create_building_meta_data(env, cfg_dir), spec)
    tr.reset(); obs = tr.last_obs
    for i in range(STEPS):
        obs, _, term, trunc, _ = tr.step(ev.validate_action(ev.get_policy_action(pol, obs), spec))
        if term or trunc: break
    return float(-np.mean(tr.rewards))

def name(d): return f'{Path(d).parent.name}/{Path(d).name}'

K = 273.15
SPACE = [('LEAD_DOWN', [0.85, 1.0]), ('LEAD_HOURS_PER_K', [0.11, 0.06]), ('LEAD_MAX_HOURS', [4.5, 8.0]),
         ('SETBACK_COLD', [15.0, 9.0]), ('SETBACK_WARM', [14.0, 7.0]), ('HOT_WATER_ACTIVE', [316.0, 325.0]),
         ('HOT_WATER_IDLE', [310.0, 317.0]), ('BASE_MARGIN', [0.02, 0.12]), ('ELECTRIC_WEIGHT', [1.3, 2.8]),
         ('RECIRCULATION_CAP', [0.85, 0.6]), ('DAMPER_FLOOR', [0.07, 0.14]), ('LEAD_MIN_HOURS', [0.25, 1.0]),
         ('LEAD_BASE_HOURS', [0.3]), ('COMFORT_W_PER_K', [60000.0, 15000.0]), ('PRESSURE_FLOOR', [140.0, 300.0]),
         ('OCC_RELEASE_COLD', [2.0, 5.0]), ('OCC_RELEASE_WARM', [6.0, 15.0]), ('EMPTY_CONFIRM_HOURS', [0.25, 1.0]),
         ('CENSUS_THETA', [0.95, 0.999]), ('FLUSH_DELTA', [1.0, 4.0]), ('FLUSH_WINDOW', [6.0, 14.0]),
         ('HOT_WATER_BOOST', [335.0, 360.0]), ('MARGIN_SIGMA', [0.5]), ('GATE_K', [278.15, 288.15]),
         ('LEAD_AHU_GATE_K', [278.15, 288.15]), ('COOLING_COP', [2.8, 4.5])]
if SMOKE: SPACE = SPACE[:1]

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tune, hold = scenarios()
    if SMOKE: tune, hold = tune[:1] + tune[-1:], hold[:1]
    print('tune', [name(d) for d in tune], '\nholdout', [name(d) for d in hold], flush=True)
    state = {'steps': STEPS, 'tune': [name(d) for d in tune], 'holdout': [name(d) for d in hold],
             'best': {}, 'trials': []}
    def save():
        (OUT / 'metrics.json').write_text(json.dumps(state, indent=1))
    ctx = mp.get_context('fork')
    with ProcessPoolExecutor(max_workers=os.cpu_count(), mp_context=ctx) as pool:
        def run(ds, over): return np.array(list(pool.map(episode, [(str(d), over) for d in ds])))
        base = run(tune, {}); best = base.copy(); over = {}
        state['base_tune_mean'] = float(base.mean()); save()
        print('base', base.mean(), f'{time.time()-T0:.0f}s', flush=True)
        step = 1
        while time.time() - T0 < BUDGET_S - 2400 * (not SMOKE):
            changed = False
            for key, vals in SPACE:
                for v in vals:
                    if time.time() - T0 > BUDGET_S - 2400 * (not SMOKE): break
                    cur = over.get(key, getattr(BASE_CLS, key))
                    val = v if step == 1 else (cur + (v - getattr(BASE_CLS, key)) * 0.5)
                    if val == cur: continue
                    cand = dict(over); cand[key] = val
                    t = time.time()
                    try:
                        first = run(tune[::3], cand)
                        ratio = first.sum() / best[::3].sum() - 1
                        if ratio > 0.004:
                            state['trials'].append({'key': key, 'val': val, 'rel': float(ratio), 'early': True}); save()
                            print(key, val, 'early reject', f'{ratio:+.4%}', flush=True); continue
                        loss = best.copy(); loss[::3] = first
                        rest = [i for i in range(len(tune)) if i % 3]
                        if rest: loss[rest] = run([tune[i] for i in rest], cand)
                    except Exception as exc:
                        print(key, val, 'error', repr(exc)[:200], flush=True); continue
                    rel = loss / best - 1; ratio = float(loss.sum() / best.sum() - 1)  # LB metric = mean loss
                    ok = bool(ratio < -0.0015 and (rel < 0).mean() >= 0.6)
                    state['trials'].append({'key': key, 'val': val, 'rel': ratio,
                                            'wins': int((rel < 0).sum()), 'accept': ok})
                    print(key, val, f'{ratio:+.4%} wins {(rel < 0).sum()}/{len(rel)} accept={ok} {time.time()-t:.0f}s', flush=True)
                    if ok:
                        over, best, changed = cand, loss, True
                        state['best'] = over; state['best_tune_mean'] = float(best.mean())
                        state['tune_rel_vs_base'] = float(best.sum() / base.sum() - 1)
                    save()
                    if ok: break
            step += 1
            if not changed and step > 3: break
        if over and hold:
            hb, ht = run(hold, {}), run(hold, over)
            rel = ht / hb - 1
            state['holdout_base_mean'] = float(hb.mean()); state['holdout_tuned_mean'] = float(ht.mean())
            state['holdout_rel'] = float(ht.sum() / hb.sum() - 1); state['holdout_wins'] = f'{int((rel < 0).sum())}/{len(rel)}'
            state['holdout_per_scenario'] = {name(d): float(r) for d, r in zip(hold, rel)}
            save()
            print('HOLDOUT rel', f"{state['holdout_rel']:+.4%}", state['holdout_wins'], flush=True)
    print('done', json.dumps({k: state.get(k) for k in ('best', 'tune_rel_vs_base', 'holdout_rel', 'holdout_wins')}))

main()
