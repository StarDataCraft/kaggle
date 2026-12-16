# Nightly Kaggle agent — shared state

Lock: 2026-12-17 07:46 JST done (WORK, ~20 min, ended ~08:08)

Account: necogy. This file is the memory between nightly runs. Read it all first; update it at the end of every run.
Times: Asia/Tokyo unless marked UTC. Kaggle deadlines are 23:59 UTC (= 08:59 JST next day).

## Standing rules (from the owner)
- Goal: maximise free Kaggle compute every night; improve the active projects; when one plateaus, start the next.
- Project choice: improves the Kaggle profile (medals / tiers) AND has a cash prize.
- Auto-submit is allowed when the validated score is better than our current best. Keep >=1 daily submission spare per competition. Never change the owner's final-submission selection.
- Never spend money. Never create a second account. Credit public notebooks we build on (in description + notebook text).
- Owner rule (2026-12-16 13:35, confirmed 13:40 as PERMANENT, every week): USE UP the GPU quota before each weekly reset (Sat 00:00 UTC = 09:00 JST; next 2026-12-19). Every run: if a GPU slot is free (max 2, owner kernels count), push the next job from 'GPU queue'; jobs <= 9 h; refill the queue with designed experiments so it never runs dry. Report hours left each run.
- Owner rule (2026-12-16 08:21): every competition carries status 维系 (maintained, improve until it ends and the score is out) or 已放弃 (abandoned, with reason). The 03:46 run ends with a night summary (Night summaries section, last 7).
- Owner rule (2026-12-16 08:10): method = PLAYBOOK.md v2 (= GitHub skills/kaggle-autopilot/SKILL.md): research brief per comp, entry timing, route A/B, 3-gate harvest, CV+holdout anti-overfit, final-selection gate at T-72h/T-24h. Add 'Brief: <comp>' and 'Submissions: <comp>' sections as you work.
- Owner rule (2026-12-16 13:19+): models: the owner allows ANY model change at any time. Now: WORK task and the VQCC Chase task run on claude-sonnet-5-5; DEEP stays on Opus 5.5. Record each model change + reason in the report.
- Owner rule (2026-12-16 18:40): VQCC division of labour: the separate scheduled task 'Chase the VQCC public frontier (3 long sessions/day)' (Chrome, 10:39 / 15:39 / 20:39 JST, ~60 min each, polling every 10 min) watches public VQCC notebooks and submits fast. WORK/DEEP runs do NOT browse VQCC public notebooks; they only read necogy's own submissions/leaderboard and work on own VQCC ideas. Chrome tasks need the owner's computer awake at those times (owner OK); nothing else needs the computer.
- Owner rule (2026-12-16 18:16): use the FREE Kaggle TPU quota too (20 h/week, reset Sat 09:00 JST): every run checks whether an experiment fits TPU (JAX / torch_xla) and schedules it; if none fits, record why. TPU smoke test necogy/tpu-smoketest (pushed 12-16 ~18:20 with --accelerator TpuV5E8, env check only) was still QUEUED at 19:05; read its tpu_smoketest.json when done and note which of jax/torch_xla work.
- Owner rule (2026-12-16 18:26): a daily MORNING BRIEF task (08:20 JST, read-only, Sonnet) sends the owner a Chinese overview + owner to-dos; it reads STATE.md, so keep 'Pending owner actions' accurate.
- Owner rule (2026-12-16 08:40): when a competition we submitted to ends and the final score is out, send a one-time DEBRIEF: full English version saved to repo lessons/<competition>/ (deep, long, multi-file folder hierarchy: README, problem, timeline, what-worked, what-failed, concepts/, winners, reuse), Chinese brief to the owner in chat (PLAYBOOK section 12: result, problem, what moved the score, one graduate-level concept explained, winners' ideas, profile impact). Track under 'Debriefs' below.
- Owner rule (2026-12-15 23:43): be flexible but never slack; work lost to a usage reset must be made up afterwards.
- Owner rule (2026-12-15): give each competition at most ~30 min of agent work per run; no validated improvement -> move to the next one.
- Owner rule (2026-12-15 22:51): split effort HALF/HALF. (a) Medal track: start from the best public solution, BUT every submission must also carry at least one idea of our own (a validated change: own search/tuning/robustness step, own ensemble member, etc.); a plain copy is only allowed as a short-lived baseline. Write what our own idea was in the submission message and in STATE. (b) Prize track: one competition gets original research aimed at the prize places; public code is only the starting point.
- Track assignment (agent decision 2026-12-15 22:55): PRIZE track = NTL (public 0.743 vs top 0.842: big undisclosed gap; deadline 2027-01-13; we have prompt-grouped CV infra; logs of our kernels are readable via `kaggle kernels output <ref> --file-pattern '.*\.log'`, so print metrics to stdout). GGA is the second prize-track candidate after NTL. MEDAL track = VQCC (own idea: multi-seed private-salt robustness check of inverse, then per-task micro-search), Santa (own idea: our own CPU annealing/merge on top of the public frontier), SB (prize only, no medals).
- Runs (from 2026-12-16): DEEP 12:47 + WORK every 3 h incl. nights (00:46/03:46/07:46/10:46/15:46/18:46/21:46 JST). Owner (23:40): work hard at night too, not just light checks.
- Owner rule (2026-12-15 23:00): follow PLAYBOOK (private notebook necogy/nightly-agent-playbook, also PLAYBOOK.md in GitHub): live quota pacing, public-solution harvesting with 3 gates, ROI ledger, validation-weighted ensembles.
- Also compete on Hugging Face with the same criteria (cash prize + profile).
- New competition entry needs the owner to click "accept rules" on the website: ask them, don't wait idle.

## Priority queue (update every run)
0w. [12-17 07:46 run] NEXT: 10:46 = harvest santa-longlns-s1..s4 (expect 0 like s0; if all 0, mark value-set LNS CLOSED) and refill those 4 CPU slots with NON-seed work (ideas: 2nd SB tuner shard over params not yet tried / different scenarios; NTL CPU tasks). 15:46/18:46 = harvest necogy/sb-tune-h25c (~18:30 JST; metrics.json: tune_rel_vs_base, holdout_rel, best). Accept only if holdout_rel < -0.3% and wins >= 60%: then build a submission notebook = sb-round2-v9-repro + subclass with metrics['best'] constants (CPU, internet off), submit with credit (vitorhugobarbedo, danielwuu). DEEP 12:47: GPU queue still EMPTY (reset 12-19 09:00 JST); PELE kit reading.
0x. [12-17 03:46 run] NEXT: 07:46 = harvest santa-longlns-s0 (metrics.json) + merge with newest public (ours is now 124431), submit if < 124431; refill the CPU slot (PELE or NTL CPU job, not another blind Santa seed if s0 gain = 0); check tpu-smoketest-v6. 10:46: s1..s4. DEEP 12:47: fill the GPU queue (EMPTY; reset 12-19 09:00 JST; reader v3 in the queue section is already done); PELE: brief written, next = read submission-template/kit and measure tokens on 2 dev tasks (needs Gemini domain allowed, see owner actions).
0y. [12-17 00:46 run] NEXT: 03:46 = longlns still running (s0 ends ~05:45): check Santa public frontier only, then NIGHT SUMMARY (cover 18:46/21:46/00:46/03:46 runs). 07:46 harvest santa-longlns-s0 + refill that CPU slot; 10:46 harvest s1..s4; merge (tools/santa_merge.py), submit if < 124434 (or newer best). DEEP 12:47: (a) design the GPU queue for after the 12-19 09:00 JST reset - it is EMPTY now; (b) PELE has had no work since the owner's GO (deadline 01-05): read rules + kit, write brief + writeup outline; (c) VQCC: only worth more time with a loader compiler (see Lessons 12-17).
   NOTE 12-17: the account has now JOINED generalist-gaming-agent (Research $50k, 03-01, 2844 teams) and squares-in-squares (Playground, $50k, 07-18, 3207 teams; no medals expected); notebooks gga-agent-0-429 and squares-in-squares-hopper-records-lb-22-06983 are not ours (owner's: do not touch); no submissions in either yet. DEEP 12:47: write briefs and decide priority.
0z. [23:50] NEXT: Santa: 5 longlns CPU kernels running (s0 ends ~05:45 JST 12-17; s1..s4 ~10:30 JST). 07:46 run harvests s0, 10:46 run harvests s1..s4 (kaggle kernels output, metrics.json), merge with newest public via tools/santa_merge.py, submit if < 124434 (or newer best). Check the public frontier every run (moved 124436->124434 within 1 h tonight). longanneal (triwalk) is closed: 0 gain. NTL: own pipeline NOT competitive (v3 raw holdout 0.556/0.548); hold 0.744. GPU quota exhausted until 12-19 09:00 JST. (0a/0 below are older.)
0a. [18:46 run] NEXT: (a) harvest necogy/ntl-pool-lora-reader-v3 (v2 of the job, ~21:30 JST): metrics_q17/q4.json + *_train_logp.npy; compare raw (no grouping) holdout with v2 (q17 0.531 / q4 0.517) and run tools/ntl_sim_test.py logic. Do NOT submit own NTL pipeline unless simulated-test bacc can plausibly beat 0.743 (today ~0.59 => no). (b) Santa ~23:30: harvest longanneal s0-s3, then push santa-longlns-s1..s3 (tools/queued/santa-longlns, add kernel_sources necogy/santa-longanneal-sN back, `--timeout 42000`) into the freed CPU slots; harvest santa-longlns-s0 (~05:45 JST 12-17). Merge with newest public, submit if < 124437. (c) 59947570 (NTL 0.744 repro) still pending: check.
0. (superseded by 0a)
1. NTL GOLD PLAN (owner approved 2026-12-16 12:35; execute in order, step 1 first, starting with the 12:47 DEEP run).
   Lines 12-16 12:20 (n 9799): gold = rank 29 = 0.791; prize top10 0.813; silver (5%, rank 490) = 0.743 = us (tied edge, fragile); top1% 0.752. ~350 teams sit at 0.743-0.744; 137 >= 0.745; 43 >= 0.78.
   Data: train 2699 = 150 prompts x 18 models (one passage per model per prompt); test ~4000 hidden. Errors concentrate in siblings (gemini-3.6/3.7/3.8-flash; gpt-5.6 terra/luna/sol; 5 Claude labels; glm-5.3 reads like Claude). External data allowed under rules 2.6 (public or reasonable cost). Open Pool v14 (crtproduction, 224k passages, 61 sources, gen_reasoning column, fidelity_by_source.csv; kimi-k3 real-like = gen_reasoning high). Other public sets: 24k Claude passages (kaanefekeles), 9,719 OpenAI responses (enaimaan), 18-model corpus (olegzholobov), reconstructed train prompts (pjmathematician). Thread 750462: early Qwen layers carry author signal.
   Step 1 (this week, use the GPU left before 12-19 09:00 JST): honest validation = 5-fold prompt-grouped CV on real train + fixed independent holdout of ~30 prompts (never tuned on). Cheap member: frozen Qwen early/mid-layer mean-pooled embeddings + logistic regression trained on (filtered pool + train folds), evaluated on real passages only. Output: balanced acc, per-class recall, 18x18 confusion, per-sibling-pair loss -> metrics.json. Decide where the points are.
   Step 2: own reader: LoRA fine-tune of a mid-size LLM (or DeBERTa-scale baseline first) on Open Pool filtered/weighted by fidelity + real train upweighted; hierarchical family -> sibling heads, sibling specialists for the worst pairs. Checkpoint hourly (9 h sessions).
   Step 3: test structure: per-prompt one-to-one assignment (Hungarian on log-probs; check how the public prompt_dp/paired code already does it) + one round of test pseudo-label self-training; validate by simulating on CV folds first.
   Step 4: blend own member(s) with the 0.744 pipeline only when CV + holdout show gain; every submission carries our own change (owner half/half rule); public LB = third signal only.
   Step 5: free data generation (owner WILLING to provide free-tier API keys, 12-16 12:35): see Pending owner actions; generate on reconstructed train prompts with settings matching real data (kimi reasoning on); free tiers only, never pay.
   Also: check score of 59947570 (0.744 repro).
   STEP 1 DONE 12-16 13:20 (necogy/ntl-qwen-layerprobe v2, 0.33 GPU-h): frozen Qwen3-4B-base mean-pool probe, best = layers 8+20+24 concat + pool(1200/label) + wd 1e-2: CV bacc 0.506, with per-prompt Hungarian 0.682; HOLDOUT 0.474 / 0.672 (CV honest: holdout within 0.01-0.03). Pool adds +0.09-0.11 raw bacc; multi-layer +0.03-0.05; Hungarian +0.17-0.18 (test structure is worth more than any single feature). Worst recall: glm-5.3 0.23, glm-5.3-flash 0.23, kimi-k3 0.33, fable 0.34, gemini-3.7 0.35. Top confusions: gemini-3.7/3.8-flash 90, gpt sol/terra 47, fable/glm-5.3-flash 46, gemini-3.6/3.7 41, fable/glm-5.3 41, luna/sol 34, glm/glm-flash 33. Outputs (emb_train/pool.npy, oof_logp.npy) reusable on CPU.
   STEP 2 v2 DONE 12-16 ~17:00 [gap-fill 12-16 17:40] (necogy/ntl-pool-lora-reader v2, ~3.6 GPU-h): LoRA seq-cls readers. q17 Qwen3-1.7B (pool 3000/label, maxlen 256): pool-only on ALL real train 0.534 raw / 0.692 hung (holdout 0.651 hung); +120 real prompts -> HOLDOUT 0.531 / 0.698 hung. q4 Qwen3-4B (1300/label): pool-only 0.489 / 0.643; +real -> HOLDOUT 0.517 / 0.696. => fine-tuned 1.7B beats frozen 4B probe (holdout 0.698 vs 0.672); more pool data matters more than model size. Next: v3 (queued) = 1.7B 4000/label maxlen 384 + 4B 2500/label; then ensemble probe+readers on the holdout.
   WARNING (topic 768433, HALX2158): own LoRA members that improved OOF all LOWERED the public LB on 0.683-0.730 public bases (17 subs); OOF agreed only on removals. => for step 4 do not trust OOF for ADDING members to the public pipeline; plan a small number of LB probes (1/day, keep spare) and prefer route (i) own end-to-end pipeline validated on CV+holdout.
   OPEN PROBLEM for step 4: blending an own member with the public 0.744 pipeline cannot be validated with OOF (public readers are trained on all train; its rehearsal mode on train is leaky). Options: (i) own full pipeline (readers + prompt grouping + DP) validated end-to-end on CV, (ii) override only rows where the public pipeline is unsure and our member is confident, validated on simulated test from the pool, (iii) public LB as weak signal. Decide after step 2.
2. SANTA-2026 (new, needs owner Join) — CPU-only, top-10% line 124459 = public best; plan below.
3. VQCC — 33.63890 confirmed, rank 321/4898 inside top 10%; maintenance only (no public notebook above 33.63890 on 12-15 22:10).
4. Smart Buildings — Community comp: NO medals; only prize = top 8 (<=0.00854). Low priority, CPU only.
5. GGA (generalist-gaming-agent, Research $50k, deadline 2027-03-01) — candidate; GPU-heavy; ask owner. 6. PELE — GO by owner 12-16; active (see Pending owner actions; originally: hackathon, not runnable on Kaggle (needs Docker + GitHub + LLM API). Parked; see notes.

## Status (维系/已放弃)
- [12-17 07:46] unchanged: VQCC 维系, NTL 维系, SANTA 维系, SB 维系 (first own experiment running), PELE 维系, GGA candidate, squares 已放弃.
- [12-17 03:46] VQCC 维系 (at the bronze line, tied block straddles it; Chase task owns the public frontier); NTL 维系; SANTA 维系; SB 维系 low; PELE 维系 (brief written; dev runs blocked); GGA candidate (joined, not started: no GPU); squares-in-squares 已放弃 for the agent (Playground, no medals; owner's own notebook untouched).
- VQCC 维系 (top 10%, re-track public frontier); NTL 维系 (prize track, silver zone); SANTA 维系 (top-10% line, own anneal); SB 维系 low priority (prize only, no medals); GGA candidate (not entered); PELE 维系/active (owner said GO 12-16; blockers cleared).

## Competitions

### google-verifiable-quantum-circuit-compilation (VQCC)
- Deadline: 2027-01-20 UTC. Prize: $150k (1st 50k ... 6th 5k; single-task prizes 3x$10k; longest-leader 10k).
- Type: FILE submission (zip: invsqrt.kmb/kmx, dqi.kmb/kmx, dfthcsos/angle_k_*.kmb + submission.npz). 5/day. Scoring ~45 min. Higher = better.
- Metric: geometric mean over 3 tasks of cost_ref/cost. Verifiers in competition files `verifiers/`; tests are re-seeded from submission hash + secret salt (private-salt risk: circuits that fail some shots).
- LB 2026-12-16 07:50: n 4936, top 36.40105, r10 34.776, 1% 33.890, 5% 33.63911, 10% 33.6389 (= us, edge), 20% 33.6329; we rank 358-503 (7.3%). 33.63898 would be rank ~255. goodpjw2008 33.6390 archive = chemistry refit (deterministic, error 0.01999999996) + varianceofx invsqrt eea0b104 + DQI e24f98be with CX swap (ecf0e293, same circuit, different hash-seeded draw: no private gain). Its default-salt score 33.639053, public 33.63898.
- LB 12-16 12:55: n 4949, top 36.40105, r10 34.834, 1% 33.906, 5% 33.63932, 10% 33.6389, 20% 33.633; us 33.63898 rank 267-454 (5.4%).
- 2026-12-16 12:20: owner submitted kozykappa 33.63898 repro himself (59941991, 09:34 JST) = our best 33.63898, rank ~267/4949 (5.4%). Our 3-salt audit of goodpjw2008 33.6390 archive: dqi cand PASS x3 (value_errors 0/1/2), invsqrt cand PASS x3 (scores ~= base), chemistry PASS -> robust; not submitted (public ties 33.63898, no validated gain). Keep as final-selection candidate. LB 12:20: 1% 33.90256, 5% 33.63931, 10% 33.6389.
- Our best (old): 33.63890 public (2026-12-15, submission 59916210 COMPLETE, repro of Kaliden V4 quadratic flag). Rank 321/4898 (tied block) = inside top 10% (line 33.63554). Earlier 33.63202.
- Owner 2026-12-15 22:02: if we cannot really optimise beyond the public frontier, switch to another competition. => VQCC: only re-track the public frontier cheaply (fork + verify + submit when it beats us); no original research.
- LB 2026-12-16 03:50: n 4923, top 36.40105, r10 34.763, 1% 33.867, 5% 33.639, 10% 33.63855, 20% 33.6328; we rank 427 (8.7%). New public: 33.63898 kink refine (kozykappa, mizeroluckygall), goodpjw2008 33.6390 past-the-one-norm-kink.
- LB snapshot 2026-12-15: top 36.40105; rank8 34.857; top1% 33.866; top5% 33.638; top10% 33.6355; top20% 33.632. Huge plateau at ~33.63.
- Public leads 2026-12-15 20:20: public frontier now 33.63890 (Kaliden Aiarys V4 quadratic flag; areebbb/qai-beyond-the-quantum-frontier-33-63890 attaches the exact archive). Forked as necogy/vqcc-quadratic-flag-repro.
- Older leads: ozertuu/google-quantum-ai-vqcc-33-63565-sota-apex (33.63565 > top-10% line); areebbb/qai-beyond-the-quantum-frontier-33-63554; alexchilton/33-64-lb-which-circuits-survive-private-salt; goodpjw2008/qcc-shorter-chemistry-loaders-lb-33-62285.
- Our notebooks: necogy/qcc-baseline-validation-and-w-sensitivity, necogy/vqcc-why-the-public-frontier-is-stuck, necogy/google-quantum-ai-vqcc-33-63202-sota-apex-*.
- Compute: CPU-heavy (kickmix .so, fuzz verification). GPU not needed.
- Next: (1) reproduce 33.6356x public result, verify all three tasks locally with the official verifiers, submit with credit. (2) Per-task improvement search (task with most headroom first; check top-team per-task scores in discussions). (3) Watch private-salt robustness: run verifiers with several random seeds before submitting.

### name-that-llm (NTL)
- Deadline: 2027-01-13 UTC. Prize: top 10 x $5k. Featured (medals).
- Type: CODE competition — notebook writes submission.parquet; internet OFF; <=9h CPU/GPU; ~4000 hidden test passages. 5/day. Metric: balanced accuracy, 18 classes; test prompts unseen in train (group by prompt_id for CV).
- LB 12-16 12:55: n 9802, top 0.842, r10 0.813, 1% 0.752, 5% 0.743, 10% 0.738, 20% 0.730; us 0.743 rank 228-582 (2.3%).
- Our best: 0.743 public (59916050, 0.743 fork, 2026-12-15). LB 2026-12-16 07:50: n 9772, top 0.842, r10 0.813, 1% 0.752, 5% 0.741, 10% 0.737, 20% 0.730; we rank 152-443 (1.6%, silver zone).
- 2026-12-16 12:17: submitted 59947570 = necogy/ntl-744-repro v1 (pending). LB 12:20: n 9799, 1% 0.752, 5% 0.743, 10% 0.738; us 0.743 rank ~221 (2.3%).
- Public 0.744: aikhmelnytskyy/0-744-qwen27b-kimi-paired-atlas-tiebreak-lora24-cl (= 0.743 + Llama-3.2-3B cl6 reader 5 folds + rehearsal mode). Forked as necogy/ntl-744-repro v1 (pushed 08:00, commit running).
- Public leads 2026-12-15 20:20: lightningv08/0-743-qwen3-8-27b-kimi-paired-atlas (0.743, forked as necogy/ntl-743-repro), kozykappa/ntl-lb-0-741-dual-family-prompt-matching, areebbb/0-741-every-model-leaves-a-fingerprint. Rerun-only notebooks: commit run takes ~1 min (sample rows), real inference happens in the scoring rerun.
- LB 2026-12-16 03:50: n 9732, top 0.842, r10 0.813, 1% 0.751, 5% 0.739, 10% 0.737, 20% 0.730. Public still max 0.743 (many forks; banany338 0.738 explained readers glm+kimi; semhtemiz r18x 0.737 variants).
- LB snapshot 2026-12-15 22:10: n=9672; top 0.842; rank10 0.813; top1% 0.751; top5% 0.738; top10% 0.737; top20% 0.729. Our 0.453 rank 6898.
- Public leads: areebbb/0-735-the-model-lineup (0.735); lightningv08/0-730-qwen3-8-27b-pb115-54-feature-glm-vote; ozertuu/0-730-residual-sibling-gating-pb115-hybrid; alexchilton/name-that-llm-0-702-all-public-what-failed (what failed — read it); kirilltym/lora-glm-exact-prompt-matching-in-2-18-sets.
- Our notebooks: necogy/name-that-llm-* (TF-IDF/SVM, expert ensembles, Qwen backbone transfer, grouped CV).
- Compute: GPU (LLM/LoRA features). Watch weekly GPU quota.
- Next: (1) read + reproduce the 0.735 notebook as our own version, submit with credit. (2) Study the "PB115"/public-pool data and GLM features that the 0.73 notebooks share. (3) Improve with ensembling of public approaches; validate with prompt-grouped CV.

### neurips-2026-smart-buildings (SB)
- Deadline: 2027-01-15 UTC. Prize: leaderboard top 8 ($25k total) + paper track (OpenReview, final papers due 2027-01-15). COMMUNITY competition: no medals/points.
- Type: CODE competition — notebook with a Policy class (get_action) run in the simulator on 30 hidden scenarios; internet OFF; <=9h. Lower = better. 5/day.
- LB 12-16 12:55: n 1113, top 0.00814, r8 ~0.00855, 10% 0.00898; us 0.00927 rank 243 (21.8%).
- Our best: 0.00927 public (59920204, V9 fork). LB 12-16 07:50: n 1109, top 0.00814, r8 ~0.00855, 10% 0.00898, 20% 0.00924; we rank 242 (21.8%). Prize line (top 8) 0.00855 far; no medals.
- LB snapshot 2026-12-15 22:10: n=1093; top 0.00814; rank8 0.00855; top10% 0.00900; top20% 0.00924. Our 0.01048 rank 801.
- Public leads 12-15: vitorhugobarbedo/round-2-v9 (V8 LB 0.00928; V9 = H25c policy, -0.32% local) forked as necogy/sb-round2-v9-repro v1 (CPU, COMPLETE, submitted 59920204 on 12-15 22:44); phongnguyend submit-08-full3 cites NextGen Crown v4 0.00971.
- Starter kit: github.com/smart-buildings-2026/starter-kit (simulator + 30 training scenarios + local scorer) — reachable via GitHub.
- Our notebooks: necogy/smart-buildings-cold-initial-prepared-nov15, necogy/transferpolicy-notebook*.
- Next (only if VQCC/NTL are waiting on runs): find best public controller (Penguin series ~0.009?), tune on local scorer with CPU notebooks.

### santa-2026 (JOINED; owner works it by hand too)
- URL https://www.kaggle.com/competitions/santa-2026 . Featured, $50k, deadline 2027-01-28 UTC, 6058 teams. Owner must Join (data download refused until rules accepted).
- Task: 1000 puzzles; program of instructions [op,i,j,d] on 48 registers (+ - * /, positive ints <= value_limit, exact division) must produce all targets. Score = total instructions (lower better). File submission id,program.
- LB 2026-12-15: top 119800; rank10 122577; top1% 123770; top5% 124441; top10% 124459; top20% 124465; median 125289. Huge plateau at the public frontier.
- Best public: goodpjw2008/santa-2026-deep-rebuild-annealing-lb-124-459 (124,459 = top-10% line; sources dataset goodpjw2008/santa-2026-dag-lns-programs incl. triwalk.cpp annealer + our_programs.csv, plus kernels leoprovorov cut-regrow, alexchilton register allocator, boruikang live-intel 124-459, avazaku live-range compactor, hanifnoerrofiq verified portfolio). Their log: triwalk annealing on converged frontier ~2 instructions saved per CPU-hour; deep rebuild on GPU did most gains since 12-05.
- 2026-12-16 03:55: submitted per-puzzle merge of 7 public outputs = 124456 replay-verified (all public files are the same frontier; 999/1000 programs from boruikang). LB 03:50: n 6100, top 119800, r10 122401, 1% 123803, 5% 124437, 10% 124456, 20% 124463; we were rank 682 (124457) = just outside 10%.
- 2026-12-16 07:58: public frontier moved to 124450 (boruikang live-intel, goodpjw2008, ozertuu, sefacicek46, jinusun, dennis6886, leoprovorov x2 all identical 124450). Merged + replay-verified = 124450, submitted 59938665 = 124450 COMPLETE. LB 07:50: n 6115, top 119800, r10 122401, 1% 123770, 5% 124432, 10% 124450 (tied line), 20% 124462. Need own annealing below 124450 to be safely inside 10%.
- 2026-12-16 12:18: public frontier 124446 (11 public notebooks, identical). Merged + replay-verified 124446 submitted (pending). Owner's santa-anneal-s0..s3 (60 s triwalk runs, 44 core-h) = 0 gain. Launched necogy/santa-longanneal-s0..s3 (own: 600 s whole-program anneal runs with pu0 schedules, 40% from best / 60% from alternative public lineages <= best+4; 11.1 h CPU, ends ~23:30 JST). LB 12:20: 5% 124427, 10% 124446, 20% 124461; we tie the 10% line (rank ~491, 8.0%).
- LB 12-16 12:55: n 6138, top 119800, r10 122400, 1% 123751, 5% 124426, 10% 124446, 20% 124460; us 124446 rank 502-707 (8.2%, tied block straddles the 10% line at rank 613).
- Our best: 124446 (59947610 COMPLETE) / 124450 public (59938665, 12-16). Earlier 124456, 124457 (submission 59922195, 2026-12-15 22:59 JST, made by the owner in another chat: merge of public programs, local referee replay). Top-10% line was 124459.
- Build notes (23:35 LIGHT run): source dataset goodpjw2008/santa-2026-dag-lns-programs has triwalk.cpp (CLI --time --seed --T --cap --rb --deep --cycles; stdin = encoded programs), tri_driver.py, driver.py, our_programs.csv (1000 rows, id,program JSON list), anneal_by_size.csv (17.9k triwalk runs -> only 8 shorter: low yield on converged frontier). BUT the dataset's pfmt.py is only the shard tool: load_puzzles/replay/encode/parse_results/ROOT are missing, so tri_driver.py will not run as is. Needed: write our own pfmt (puzzles.csv loader, exact referee replay, encode format read from triwalk.cpp main/input parser) then a CPU kernel (4 cores, ~11 h, writes best.csv + progress json every 30 min). Own idea for the submission: our multi-seed annealing + per-puzzle merge with the owner's 124457 file (ask owner where it is / rebuild by merging public programs).
- Plan after Join: (1) fork the 124,459 notebook privately, replay-verify, submit (= line). (2) CPU notebooks (4 cores x 12 h, several in parallel) running triwalk on all puzzles with different seeds, merge shortest valid per puzzle, submit when total < public best. (3) Consider a GPU deep-rebuild run within the budget. Credit goodpjw2008 + sources.

### generalist-gaming-agent (GGA, candidate)
- Research, $50k, deadline 2027-03-01, 2750 teams. LB 12-15: top 0.588; rank10 0.453; top1% 0.433; top5% 0.408; top10% 0.396; top20% 0.381.
- Public: ozertuu/gga-agent-0-429 (Qwen3.8-Flash-Next 125B MoE via SGLang, browser games, large score variance 0.33-0.41). GPU-heavy, every submission costs GPU quota. Second priority after Santa.

### physical-engineerings-last-exam (PELE)
- Deadline: 2027-01-05 23:59 UTC. Prize $400k (250/100/50). Hackathon; ONE submission = Kaggle Writeup (<=2000 words, 3 figures) + public GitHub repo (submission.yaml, serve.py, harness.py, LICENSE, artifacts/ from eval/run.py; must pass `kit check` + `kit artifacts`). Stage 1 = writeup rubric; top 100 -> Stage 2 hidden tasks.
- 276 teams. We have not submitted.
- Blockers (owner must act): GitHub repo + access; a free LLM for dev runs (e.g. Gemini API free tier key); Docker Hub login (anonymous pulls get 429) and domain production.cloudfront.docker.com allowed. Workspace dockerd does start (sudo ok).
- Not part of the nightly Kaggle loop until the owner unblocks it. Never submit the writeup without the owner.

## Brief: PELE (2026-12-17 03:46; full outline in repo notes/pele_brief_outline.md)
- GUIDE READ (07:35, owner present): ple-bench.com/competition/guide + /agents. submission.yaml: name, model_api, install (opt), serve, env (opt); unknown keys rejected. Dev run: `uv tool install harbor==0.20.0 --with websockets`; `uv run python eval/run.py ../my-harness [--tasks <id> | --regrade <run> | --artifacts]`; `kit check` needs a LOCAL Docker daemon. Missing task folder in artifacts/ = 0 for that task. No baseline scores/costs given. Use prompt caching.
- CONFLICT: guide says own API keys / model servers are not accepted (8 models; local test via kit/model_proxy + own Vertex AI project = costs money, never do that); the Kaggle Evaluation page (11 models) says dev artifacts MAY be generated with a personal key or self-hosted model. How the kit wires a personal key is not on either guide page: check the kit repo README before any dev run or before relying on the Gemini free key.
- Hackathon, deadline 01-05. Stage 1 writeup (<=2000 words, 3 figures: architecture, score-vs-cost, failure breakdown on 29 dev tasks) + repo passing kit check / kit artifacts; top 100 advance (276 teams). Rubric: insight 25, engineering reasoning 25, efficiency 20, cross-model (>=2 models) 15, clarity 15.
- Stage 2: 56 hidden tasks x3, sponsored google-cloud model (11 choices incl. gemini-4-carbon, claude-opus-5-5), 2 CPU/4 GB/6 h per task; prize = top 3 mean score on the score-cost Pareto front, mean >= 0.138. Prize only, no medals. Licence Apache-2.0 + CC BY 4.0.
- Route: official template + own ablatable pieces (deliverable-contract check, independent verify pass, engineering tool kit, context notes); ablate on automated-check dev tasks first (no judge cost).
- Blockers: Gemini domain refused in scheduled sessions; full dev sweeps need a longer venue than a 45/90-min run (Kaggle has no Docker).

## Brief: name-that-llm (2026-12-16)
- Task: 18-way authorship of LLM passages; metric balanced acc; code comp (internet off, <=9 h, ~4000 hidden test passages, test prompts unseen). Train 2699 = 150 prompts x 18 models (one passage per model per prompt) -> test likely ~222 prompts x 18: per-prompt one-to-one assignment is the strongest structural prior (+0.18 on our probe).
- Lines 12-16: gold 0.791 (rank ~29), prize top10 0.813, silver/5% 0.743 (us), 1% 0.752. Public ceiling 0.744 (huge pipeline: GLM-5.3 INT4 + Flash IQ3 likelihood readers, Kimi-K3 int3 probe, Qwen 27B, class-LM, ATLAS duel, LoRA24 tie-break, prompt_dp exact posterior).
- Gap to gold (0.05) is undisclosed work: top teams most likely have large matched generated data + fine-tuned readers. External data allowed (rule 2.6). Open Pool v22 (crtproduction, 478k, w weights) is the main public data.
- Route: A (public 0.744 = safety floor, already submitted) + B (own readers on pool with honest prompt-grouped CV + holdout; own grouping + DP; free-tier data generation once owner gives keys). Prize track.

- 2026-12-16 12:55 scan: no new open HF competition with a confirmed cash prize. New/active spaces: taylor-geospatial/neural-earth-fields-competition (prize unknown), FINAL-Bench open-discovery/materials/quantum challenges (benchmarks, no prize found), NDIF looped-lens-challenge, MecCog challenge, simxrtech physical-ai-competition-2026; OpenADMET challenges still open (prize unconfirmed). Kaggle candidates still rank higher.
- HF token: account schuan, READ-only (cannot submit; owner must give a write token when we enter one).
- Note: the HF competitions org mostly hosts old competitions; active ones are spaces by other orgs. Candidates (name | host | prize | deadline | fit):
- 2026-12-15 scan: White Circle HALO post-training competition ($200-400k) ENDED 12-10 (many writeup spaces). OpenADMET blind challenges (openbind-blind-challenge-1, alchemistry-2027-challenge, phare, cyp): prize unconfirmed, chemistry QSAR, profile value moderate; watch. nvidia/PhysicalAI-AV-OOD-Reasoning-Challenge-2026 and AV-Causal-Scenario-Retrieval: prize unknown, heavy compute. geniac-prize physical-AI (robotics, not feasible). No HF candidate beats Santa/GGA now.

## Pending owner actions
- (12-17 03:46) 1) Allow generativelanguage.googleapis.com for this environment (claude.ai web > Settings > Capabilities, allowed domains) so PELE (needed only after the kit's personal-key path is confirmed; see Brief: PELE) (and NTL data generation) can call Gemini from scheduled runs. 2) Keep the computer awake at 10:39 for the VQCC Chase task (we sit on the bronze line). 3) For PELE full dev sweeps: decide the venue (owner's computer with Docker, or free GitHub Actions on pele-agent with the key as a repo secret).
- (12-16 23:50) No new owner action needed tonight. The NTL free-key item below looks resolved: dataset necogy/ntl-gen-secrets exists (see PELE item); next run with NTL time verifies and starts step 5 planning.
- NTL step 5: owner agreed (12-16 12:35) to provide FREE-tier API keys for data generation (no paid usage). Waiting for the keys and where they are stored; until then do steps 1-4. Never print keys; never commit them.
- Optional: Join generalist-gaming-agent (https://www.kaggle.com/competitions/generalist-gaming-agent) if the owner wants GGA as the next project. (Santa already joined.)
- NTL keys: owner ran necogy/gemini-key-test 12-16 ~12:47 JST (owner's kernel, not touched); tell the agent where the free-tier key is stored (Kaggle secret name) to start step 5.
- PELE: owner said GO (2026-12-16 13:19). DONE by owner: private repo StarDataCraft/pele-agent (README+.gitignore pushed; push works from chat sessions), Docker Hub login (user nekokoko; token in private dataset necogy/pele-secrets docker.env; docker login verified; Docker domains reachable). Dev LLM: Gemini free key in necogy/ntl-gen-secrets (share free quota with NTL); owner confirmed NEVER use the paid OpenAI key. Default license Apache-2.0. Next (agent): read PELE rules + kit, writeup outline, repo layout, `kit check`. Writeup is never submitted without explicit owner OK; repo stays private until the owner approves going public.

## LB snapshot 2026-12-17 03:50 JST
- (07:47) SANTA n 6264: 1% 123691, 5% 124396, 10% 124431; us 124431 rank 542-832 (8.7%). NTL n 9954: 5% 0.744, 10% 0.743; us 0.744 rank 167-766 (1.7%). VQCC n 5017: 5% 33.64082, 10% 33.63898; us 33.63898 rank 456-652 (9.1%). SB n 1152: top8 ~0.00854, 10% 0.00897; us 0.00927 rank 261-293 (22.7%).
- SANTA n 6247: top 119684, 1% 123691, 5% 124401, 10% 124431, 20% 124449; us 124431 rank 508-675 (8.1%).
- NTL n 9922: top 0.842, gold (rank 29) 0.793, r10 0.816, 1% 0.753, 5% 0.744, 10% 0.742; us 0.744 rank 159-634 (1.6%; silver ends rank 496).
- VQCC n 5007: top 36.40105, 5% 33.64043, 10% 33.63898; us 33.63898 rank 431-640 (8.6%; bronze ends rank 500).
- SB n 1133: top8 ~0.00854, 10% 0.00897; us 0.00927 rank 255-288 (22.5%).

## LB snapshot 2026-12-17 00:47 JST
- SANTA n 6227: top 119700, 1% 123691, 5% 124404, 10% 124434, 20% 124450; us 124434 rank 532-770 (8.5%).
- NTL n 9898: top 0.842, r10 0.816, 1% 0.753, 5% 0.744, 10% 0.741; us 0.744 rank 155-557 (1.6%).
- VQCC n 4998: top 36.40105, 5% 33.64018, 10% 33.63898; us 33.63898 rank 395-611 (7.9%).
- SB n 1129: top8 0.00854, 10% 0.00897; us 0.00927 rank 252-283 (22.3%).

## LB snapshot 2026-12-16 19:00 JST
- NTL n 9842: 1% 0.752, 5% 0.743, 10% 0.738; us 0.743 rank 378-741 (3.8%). SANTA n 6184: 1% 123711, 5% 124415, 10% 124437 (= us, rank 509-757, 8.2%). VQCC n 4978: 10% 33.63898, 5% 33.63972; us 33.63898 rank 286-547 (5.7%). SB n 1120: us rank 247-272 (22.1%), top10 0.00854.

## LB snapshot 2026-12-16 17:45 JST
- NTL n 9831: top 0.842, r10 0.813, 1% 0.752, 5% 0.743, 10% 0.738; us 0.743 rank 333-697 (3.4%).
- SANTA n 6174: top 119800, 1% 123714, 5% 124417, 10% 124437, 20% 124457 (we submitted 124437 at 17:39).
- VQCC n 4970: top 36.40105, 1% 33.906, 5% 33.63947, 10% 33.63898; us 33.63898 rank 279-529 (5.6%) before 33.63905.
- SB n 1118: top8 ~0.00854, 10% 0.00898; us 0.00927 rank 247-272 (22.1%).

## LB snapshot 2026-12-16 22:45 JST
- NTL n 9874: top 0.842, r10 0.816, 1% 0.753, 5% 0.744, 10% 0.740; us 0.744 rank 151-498 (1.5%, silver edge).
- SANTA n 6213: top 119706, 1% 123700, 5% 124409, 10% 124436, 20% 124456; us 124436 after 59968239 (tied 10% line; was 124437 = 11.2%).
- VQCC n 4987: top 36.40105, 1% 33.913, 5% 33.64001, 10% 33.63898; us 33.63898 rank 356-589 (7.1%).
- SB n 1124: top8 0.00854, 10% 0.00898; us 0.00927 rank 249-279 (22.2%).

## Night summaries (newest first, keep 7)
- **2026-12-17 (18:46-04:00)**: Santa 维系 124431 rank 508-675/6247 (8.1%, bronze line), merges 124436->124431, longanneal closed (0), 5 longlns running -> 07:46/10:46. NTL 维系 0.744 rank 159-634/9922 (silver edge 496; gold 0.793), own pipeline 0.411 (variable group sizes), reader v3 no gain -> wait GPU reset. VQCC 维系 33.63898 rank 431-640/5007 (bronze 500, tied), nothing submittable -> Chase task 10:39. SB 维系 low 0.00927 rank 255-288/1133, no change. PELE 维系 brief+outline, dev runs blocked (Gemini domain). GGA candidate. Squares 已放弃 (no medals). GPU 30.3/30 h (~6 h tonight incl. owner), TPU 0/20 (2 smoke tests queued). Owner to-dos: allow Gemini domain; computer awake 10:39; PELE venue. Sent by message + push ~04:00.

## Usage (Claude usage guard; see USAGE GUARD in the task prompt)
- Schedule (JST): DEEP 12:47 (<=90 min); WORK every 3 h at 00:46, 03:46, 07:46, 10:46, 15:46, 18:46, 21:46 (<=45 min each, nights included: owner wants the night worked hard, with long multi-hour kernels launched 18:46-03:46). After a missed run (usage lock-out): one careful run, then full strength + catch up all missed work.
- Owner pause until: none
- Missed runs (to catch up; empty = none):
  - (none; 00:46 miss caught up by 07:46)
- Run starts (last 10, newest first):
  - 2026-12-17 07:46 WORK
  - 2026-12-17 03:46 WORK (night)
  - 2026-12-17 00:46 WORK (night)
  - 2026-12-16 22:40 WORK (night; 21:46 slot fired at 22:39)
  - 2026-12-16 18:46 WORK (night)
  - 2026-12-16 17:34 WORK (15:46 slot fired late)
  - 2026-12-16 12:48 DEEP
  - 2026-12-16 12:14 WORK (10:46 slot fired late at 12:14)
  - 2026-12-16 07:46 WORK (full strength, last before 09:00 reset)
  - 2026-12-16 03:46 WORK (careful run after missed 00:46)

## Quota (live from https://www.kaggle.com/api/v1/kernels/quota — refresh every run, see PLAYBOOK §1)
- 2026-12-17 07:47 JST: GPU 30.3/30 h (exhausted to 12-19 09:00 JST). TPU 0/20 (v5e and v6e smoke tests both still QUEUED). CPU 5/5: santa-longlns-s1..s4 + sb-tune-h25c.
- 2026-12-17 03:47 JST: GPU 30.3 of 30 h (exhausted to 12-19 09:00 JST). TPU 0/20; tpu-smoketest (V5E8) QUEUED >9 h; pushed tpu-smoketest-v6 (TpuV6E8) 03:50, QUEUED. CPU 5/5 longlns.
- 2026-12-17 00:47 JST: GPU 30.3 of 30 h (exhausted until 12-19 09:00 JST). TPU 0/20; necogy/tpu-smoketest still QUEUED after 6.5 h (TPU queue effectively unusable so far). CPU: 5/5 santa-longlns running.
- 2026-12-16 23:40 JST: GPU 30.2 of 30 h = exhausted until 12-19 09:00 JST (GPU queue paused; code-comp scoring reruns still work). CPU: our 5 santa-longlns kernels (all slots, until ~05:45 / ~10:30 JST). TPU 0/20: tpu-smoketest still QUEUED after >5 h, so no TPU experiment can be scheduled yet.
- 2026-12-16 22:42 JST: GPU used 29.25 of 30 h (0.75 left), nothing running; TPU 0/20; tpu-smoketest still QUEUED since ~18:16 (>4 h: TPU queue not usable so far; no TPU-fit experiment until jax/torch_xla is confirmed). Reset 12-19 09:00 JST.
- 2026-12-16 19:15 JST: GPU used 24.5 h of 30 (5.5 left) with TWO sessions (owner wsdm27-dev-eval + our reader v3) => may run out ~22:00; TPU 0/20. CPU 5/5 (owner wsdm27 counts on GPU side; 4 longanneal + santa-longlns-s0). Reset 12-19 09:00 JST.
- 2026-12-16 18:20 JST: GPU used 23.5 h of 30 h (6.47 left), reserved 0, no GPU session running (wsdm27-replay and own-ensemble both COMPLETE).
- 2026-12-16 18:09 JST: GPU used 23.39 h of 30 h (6.6 left), 2 sessions running (ntl-qwen8b-layerprobe + owner wsdm27-replay) = burning 2 h/h; could be empty by ~21:30 JST. TPU 0 of 20 h. CPU: 4 santa-longanneal + owner notebookda = 5/5.
- 2026-12-16 12:50 JST: GPU used 16.67 h of 30 h (13.3 left), TPU 0 of 20 h, reset 2026-12-19 00:00 UTC. CPU: 4 santa-longanneal running.
- 2026-12-16 12:15 JST: GPU used 16.09 h of 30 h (13.9 left), TPU 0 of 20 h, reset 2026-12-19 00:00 UTC. CPU: owner wsdm27-dev-eval + our 4 santa-longanneal = 5/5.
- 2026-12-16 07:50 JST: GPU used 11.09 h of 30 h (18.9 left), TPU 0 of 20 h, reset 2026-12-19 00:00 UTC. CPU: 4 owner santa-anneal running + 1 more (push refused: 5 CPU sessions) -> audit ran on a GPU machine.
- 2026-12-16 03:50 JST: GPU used 10.51 h of 30 h (NTL rerun likely), TPU 0 of 20 h, reset 2026-12-19 00:00 UTC. CPU: 5 sessions busy (owner's santa-anneal-s0..s3 + wsdm27-dev-eval, all RUNNING) -> no free CPU slot.
- 2026-12-15 23:34 JST: GPU used 6.61 h of 30 h, TPU 0 of 20 h (unchanged).
- 2026-12-15 23:35 JST: GPU used 6.61 h of 30 h, TPU 0 of 20 h, reset 2026-12-19 00:00 UTC.
- 2026-12-15 23:10 JST: GPU used 6.27 h of 30 h (reserved 0) -> 23.7 h left; TPU used 0 of 20 h; weekly reset 2026-12-19 00:00 UTC (09:00 JST Sat).

## GPU queue (push in order whenever a GPU slot is free; owner rule: spend all quota before 12-19 09:00 JST)
- 17:40 quota [gap-fill 12-16 17:40]: used 22.31 of 30 h (7.7 left), owner's notebookda5dcb1d56 holds one slot; ntl-own-ensemble (~10 min) the other from 18:12; then re-push 8B probe (~4 h) to use the rest. Next job after the 12-19 09:00 JST reset: necogy/ntl-pool-lora-reader-v3 (ready in ~/gh/kaggle/tools/queued/ntl-pool-lora-reader-v3/: 1.7B 4000/label maxlen 384 + 4B 2500/label, ~7 h).
- 13:35 quota: used 17.73 of 30 h (12.3 left). Reader v2 (~4 h) running -> ~8 h left after it.
0. [DONE 18:19: ran, HOLDOUT 0.7685 reproduced, submitted 59959790] necogy/ntl-own-ensemble.
1. [STOPPED 18:12: deleted by the gap-fill session to free the GPU slot for ntl-own-ensemble; re-push after own-ensemble finishes if quota allows; code in repo tools/queued/ntl-qwen8b-layerprobe/] necogy/ntl-qwen8b-layerprobe (ready in ~/gh/kaggle/tools/queued/ntl-qwen8b-layerprobe/, push with `kaggle kernels push -p <dir>`): Qwen3-8B-base frozen probe, device_map auto over 2xT4, layers 8-28, pool 2500/label, same CV/holdout split; ~4 h. Push refused 13:35 (2 GPU sessions: reader + owner's wsdm27-dev-eval).
2. After reader results: reader v3 = best size with maxlen 512 + 2 epochs pool (or Qwen3-8B LoRA if 4B >> 1.7B); ~6-8 h. Burns the rest.
3. Filler if nothing better is ready in the last 24 h before reset: Santa long-anneal on a GPU machine (CPU work, uses the slot) only if longanneal s0-s3 showed gain > 0.

## NTL own-ensemble result (12-16 17:40 JST, local eval on saved log-probs; holdout = 30 fixed prompts, 540 passages)
- Readers (ntl-pool-lora-reader v2 COMPLETE, hung bacc holdout): q17 A(pool only) 0.652 / B(+120 real prompts) 0.698; q4 A 0.654 / B 0.696; probe 0.672.
- Equal-weight log-prob ensembles + per-prompt Hungarian: q17_B+q4_B 0.713; q4_B+probe 0.756; **q17_B+q4_B+probe 0.7685** (public pipeline LB 0.743). Non-holdout, pool-only readers + probe (honest transfer, 2159 passages): 0.758.
- Test has NO prompt_id: own grouping (tools/ntl_grouping.py, TF-IDF + capacity-constrained clustering) = purity 0.9956 on train, 1.000 on holdout.
- Caveat to confirm by LB: Open Pool might contain generations on train-like prompts (would inflate holdout). Passages max 1900 chars; readers truncate at 256 tokens (512 worth testing). Phase A was 1 epoch = underfit (loss still falling).

## Pools (verified public/own solutions per competition; PLAYBOOK §2)
- 12-17 03:48: santa best = 124431 merge (59978820).
- 12-16 23:45: santa best = 124434 merge (59970525).
- 12-16 22:45: ntl best = ntl-744-repro v1 public 0.744 (59947570). santa best = 124436 merge (59968239).
| comp | member (kernel ref @ version) | source/credit | validated score | corr vs pool | in blend? |
|---|---|---|---|---|---|
| ntl | necogy/ntl-743-repro v1 | lightningv08 chain | public 0.743 (59916050) | - | base (submitted) |
| ntl | necogy/ntl-744-repro v1 | aikhmelnytskyy (+cl6 LoRA) | 59947570 pending | - | base candidate |
| vqcc | owner submission 59941991 (kozykappa 33.63898 repro) | kozykappa, Apache-2.0 | public 33.63898 | - | current best |
| vqcc | goodpjw2008 past-the-one-norm-kink archive | goodpjw2008 | 3-salt PASS, public 33.63898 | same circuits as best | final-selection candidate |
| santa | merged.csv 124446 (11 public notebooks + owner anneal) | boruikang, goodpjw2008, ... | replay-verified 124446 | identical frontier | current best (59947610) |
| sb | necogy/sb-round2-v9-repro v1 | vitorhugobarbedo V9 | public 0.00927 | - | current best |
| ntl | ntl-pool-lora-reader@v2 q17_B | own (Open Pool: crtproduction) | holdout 0.698 | - | yes (own ensemble) |
| ntl | ntl-pool-lora-reader@v2 q4_B | own | holdout 0.696 | - | yes |
| ntl | ntl-qwen-layerprobe@v2 probe | own | holdout 0.672 | - | yes; 3-member = 0.7685 |

## Seen notebooks (checked once; PLAYBOOK §2)
| comp | ref @ version | claimed | verdict (accepted / rejected: reason) | date |
|---|---|---|---|---|
| santa | 12-17 07:47: 18 public csvs (boruikang 124-431, alexchilton, ghazarosbarseghyan91 verified-merge, raunakdey07, leoprovorov engine-race, prvsiyan, proamari, goodpjw2008 x2, ozertuu x2, dennis6886, sefacicek46, viktorbarbarich, jinusun 124438) | 124431 | all replay-valid, merged = 124431 (= ours), no submit | 12-17 |
| ntl | davidalejandrojorge frontier-plus (0.733), zehaozhao v36-nexact18, banany338 743/744 explained, kirilltym which-vote, lbjyang verbatim | <= 0.744 | rejected: nothing above ours; public tweaks to GLM/Kimi/ATLAS weights give 0 to -0.005 | 12-17 |
| santa | 12-17 03:47 outputs: alexchilton allocator, avazaku, boruikang (124432), dennis6886, farshidamira, goodpjw2008 x2, kalidenaiarys, leoprovorov, omralinovtllama, ozertuu, sefacicek46 hyperwalk, viktorbarbarich | 124431 | all replay-valid, merged = 124431, submitted | 12-17 |
| ntl | 03:47 list, titles only (ghazarosbarseghyan91 three-readers-hard-labels, bigbag1983 fork0744 variants, ievafil v744-what-moved, jessiemccree/zangty reader14, cosmorin guides) | none above 0.744 | not rerun (no GPU; no claim above ours) | 12-17 |
| santa | 12-17 00:49 outputs: boruikang, ghazarosbarseghyan91 x2, bytetraveller, alexchilton allocator, leoprovorov cut-regrow, farshidamira, akibshaikh07, avazaku, prvsiyan, viktorbarbarich, goodpjw2008 | 124434 | all replay-valid, merged = 124434 (= ours) | 12-17 |
| ntl/sb | newest list 12-17 00:49 (cosmorin guides, banany338 explained, rizz01107 TF-IDF; zhk567 SB baselines) | <= 0.744 / none | rejected: nothing above our bests | 12-17 |
| santa | 124434 set: dennis6886, goodpjw2008 x2 files, helloromiro, kalidenaiarys register-rewrites, omralinovtllama, ozertuu, sefacicek46 hyperwalk (boruikang, leoprovorov, viktorbarbarich still 124436) | 124434 | replay-valid, merged = 124434, submitted | 12-16 23:40 |
| sb | hamzacengil zonal v16 (public 0.01031), alexchilton residual RL v11 (public 0.01128) | > 0.01 | rejected: worse than our 0.00927 | 12-16 22:55 |
| santa | 10 files @ 124436/124437 (boruikang, dennis6886, goodpjw2008 x2, omralinovtllama, ozertuu, sefacicek46 hyperwalk, viktorbarbarich, zhurunda, ghazarosbarseghyan91); leoprovorov cut-regrow + sefacicek46 beam-dict gave no csv | 124436 | replay-valid, merged = 124436, submitted | 12-16 22:42 |
| ntl | newest scan (cosmorin guides, vkmxoa 0739, compression-34-04, atlas-margin-budget, ozertuu 0-730 update) | <= 0.744 | rejected: no claim above 0.744; public grouping already uses TF-IDF + Qwen embeddings, our TF-IDF grouping adds nothing | 12-16 22:43 |
| sb | zhk567 fused/zonal (= hamzacengil zonal v16 wrapper), anhtuan299 fused V10+V9, abdallah v6 precool | no score claimed | not submitted (unvalidated; no medals; prize line far) | 12-16 22:43 |
| vqcc | varianceofx/vqcc-positive-spectrum-refit, dennis6886/qcc-verified-circuit-refit-lab, jinusun/vqcc-lb-33-63898-slack-step-kink-audit | <= 33.63898 | rejected: no claim above our 33.63898 | 12-16 17:40 |
| ntl | discussions 768433 (own LoRA members hurt LB), 766210 (CV-LB gap 0.02-0.08 typical; family grouping cause), 768555 (stylometry: claude/glm share punctuation profile; fable recall 0.09) | - | read; lessons recorded | 12-16 17:40 |
| santa | 9 notebooks @ 124437 (boruikang, goodpjw2008 x2, helloromiro, lijiancheng123, omralinovtllama, ozertuu, sefacicek46 hyperwalk, viktorbarbarich) | 124437 | replay-valid, merged = 124437, submitted | 12-16 17:39 |
| vqcc | liuzewen123/qcc-frontier-33-63905-fork-areebbb-v24 | 33.63905 | REJECTED: scored 33.54419 on submit | 12-16 18:25 |
| santa | 11 notebooks @ 124446 (boruikang, goodpjw2008 x2 files, ozertuu, sefacicek46 hyperwalk, jinusun, leoprovorov, lijiancheng123 rebuilding-0248-0413, viktorbarbarich 3b1b, farshidamira opprime, dennis6886); sefacicek46 beam-dict had no csv output | 124446 | all replay-valid, identical frontier; merged = 124446 | 12-16 12:18 |
| santa | boruikang live-intel 124-450, goodpjw2008 deep-rebuild 124-450 (2 files), ozertuu open-frontier 124-450, sefacicek46 hyperwalk 124-450, jinusun atlas 124-450, dennis6886 portfolio, leoprovorov cut-regrow + single-agent-anytime-patch | 124450 | all replay-valid, identical 124450 frontier; merged = 124450 | 12-16 07:55 |
| vqcc | goodpjw2008/qcc-past-the-one-norm-kink-lb-33-6390 | 33.6390 (public 33.63898) | gate1 log ok (default salt 33.639053); salt audit pending | 12-16 |
| ntl | aikhmelnytskyy/0-744-...-lora24-cl | 0.744 | adds cl6 member; forked, submitted 59947570 | 12-16 |
| all | 12-16 12:55 scan: newest notebooks (santa <=124446 forks; vqcc refit labs without claims; ntl 0.744 forks joey1d/bigheadjr/zhk567/bigbag1983; sb zhk567 baselines) | none beat our bests | skipped | 12-16 |
| santa | ozertuu/santa-2026-open-frontier-lb-124-456, sefacicek46 hyperwalk + beam-dict 124-456, goodpjw2008 deep-rebuild 124-456, jinusun register-wall-atlas 124-456, dennis6886 public-program-portfolio, boruikang live-intel 124-457 | 124456 | outputs replay-verified, all valid, identical frontier; merged = 124456 | 12-16 |

## ROI ledger (PLAYBOOK §1)
| date | comp | idea | agent min | GPU/TPU h | score delta (validated) | verdict |
|---|---|---|---|---|---|---|
| 12-17 | SANTA | own value-set LNS s0 (657 min CPU, 1000 puzzles) | 3 | 0 (CPU) | 0 | s1..s4 pending; likely closed |
| 12-17 | SB | paired param search on H25c constants (sb-tune-h25c) | 15 | 0 (CPU) | pending | first SB experiment |
| 12-17 | SANTA | public merge refresh 124434->124431 | 4 | 0 | -3 instr (rank stays ~8%) | baseline only |
| 12-17 | PELE | read rules/eval/data pages, brief + writeup outline | 10 | 0 | none yet | blocked on Gemini domain for dev runs |
| 12-17 | VQCC | own micro-search: invsqrt angle LP, chemistry w/W refit, one-body word descent (local 2 cores) | 28 | 0 | 0 submittable (error_1 0.0200->0.0155 verified, not loadable by current loaders) | parked: needs a loader compiler |
| 12-16 | SANTA | own long-anneal s0-s3 (triwalk, 600 s runs, alt lineages, 44 core-h CPU) | 10 | 0 (CPU) | 0 (1072 runs, 0 improved) | CLOSED: triwalk annealing gives nothing on the frontier |
| 12-16 | SANTA | public merge refresh 124436->124434 | 4 | 0 | -2 instr | baseline only |
| 12-16 | NTL | reader v3 warm start (1.7B 3000/label maxlen 384, 4B 1800/label 320) | 5 | ~2.5 | raw holdout 0.531->0.556 (q17), 0.517->0.548 (q4); grouped 0.698->0.698 | closed: own readers cannot reach 0.744 at this budget |
| 12-16 | NTL | 0.744 public repro (cl6 reader added) | 0 | ~0.2 | LB 0.743 -> 0.744 | baseline; rank now 151-498 |
| 12-16 | SANTA | public merge refresh 124437->124436 | 5 | 0 | -1 instr (rank back onto 10% line) | baseline only |
| 12-16 | NTL | diagnose 0.411 + variable-size grouping/marginals (CPU sim) | 20 | 0 | sim mix1-6: 0.486 -> 0.588; LB not tested (below 0.743) | root cause found; keep tools |
| 12-16 | NTL | step 2 LoRA readers v2 (q17 + q4, pool-trained) | 20 | ~3.6 | holdout 0.672 -> 0.698 hung (+0.026 vs probe) | open: scale data (v3) |
| 12-16 | NTL | step 2 LoRA readers q17+q4, ensembled with probe + own grouping | 15 | 3.5 | holdout 0.672 -> 0.7685 (LB pending) | big win: submit own pipeline |
| 12-16 | NTL | step 1 layer probe (Qwen3-4B frozen, pool+train, grouped CV) | 25 | 0.35 | diagnostic: CV 0.682 hung / holdout 0.672 (below public 0.743) | open: infra + error map; not a submission member yet |
| 12-16 | SANTA | public merge refresh 124456->124450 | 5 | 0 | -6 instr (LB) | baseline only |
| 12-16 | SANTA | owner santa-anneal s0-s3 (60 s triwalk, 44 core-h CPU) | 0 | 0 (CPU) | 0 | closed: short runs on converged frontier useless |
| 12-16 | VQCC | kink-salt-audit (3 salts) | 15 | ~1.2 T4 machine | 0 (robustness only) | archive robust; no submission |
| 12-16 | SANTA | public merge refresh 124450->124446 | 4 | 0 | -4 instr | baseline only |

## Lessons
- 2026-12-17 SB: the official simulator runs locally after pip install gin-config holidays pytz numba gymnasium plotly (~16 s per simulated day per core); paired same-scenario comparisons are cheap to set up (tools/sb_tune/). Smoke-test heavy kernels locally before pushing.
- 2026-12-17 Santa: targets come in near-pairs (big shared term + small offset) and top is 4.8k below the public frontier, but lns.cpp v3 already does the backward meet-in-the-middle (<=3 new values); no new engine idea yet - do not launch more blind seeds.
- 2026-12-17 VQCC invsqrt: the 33 rotation angles are already LP-optimal (34 x tie at the min margin; re-fit gain 6e-7 relative); no rotation can be dropped; one extra rotation gains <=7% margin (needs ~180%). CLOSED, do not retry.
- 2026-12-17 VQCC chemistry: w/W are converged under the verifier's matching (naive KKT residual was a matching-flip artefact). One-body angle words are NOT optimised: +-1/+-2 descent gives error_1 0.0200 -> 0.0155 in 90 s (official evaluate_words; lambda, error_2, E_gap unchanged); shadow price 1.40 => est. -0.006 lambda_eff (~+0.0015 gm; silver needs +0.0012). BLOCKED: public loaders' bit columns lie in a <=256-dim GF(2) span over 1219 addresses (0-9 free one-body dims; grouped moves gain 0) and even 1 extra forward Toffoli (+0.0017 gm) costs more than the whole gain. Unlock only with a loader compiler taking arbitrary one-body words at equal Toffolis. Tools: tools/vqcc_refit/.
- 2026-12-16 Santa (23:40): 1072 triwalk runs of 600 s from best + alternative lineages = 0 instructions; stop annealing, test value-set LNS (longlns) next; if its 5 runs also give 0, Santa is public-merge only.
- 2026-12-16 NTL (22:40): +33% more pool data and longer maxlen moved raw reader bacc by only ~+0.03 and grouped holdout by 0; the public 0.744 gap comes from likelihood readers (candidate LLMs scoring the text), not from classifier size.
- 2026-12-16 ops: submission scoring reruns do not draw down the weekly GPU quota (only commits/experiments do); a TPU push can sit QUEUED for hours.
- 2026-12-16 NTL (18:46): TEST PROMPT GROUPS ARE NOT 18 PER PROMPT (public code uses threshold-capped clustering, groups 1-18). Forced 18-capacity grouping + one-to-one gave LB 0.411 vs holdout 0.7685. Simulated variable sizes (tools/ntl_sim_test.py): forced 0.46-0.49 for groups 1-9, capped_agglo (word 1-2gram TF-IDF, thr 0.09: pair P/R >= 0.86/0.94) + exact distinct-author marginals (tools/ntl_dp.py) = 0.53-0.60, equals true groups. ALWAYS validate on variable group sizes; never assume test mirrors train's complete 18-sets. Own readers' raw bacc (~0.56) is far below the public pipeline: the reader, not the post-processing, is the gap.
- 2026-12-16 NTL code comp: never read sample_submission in the rerun path; build the submission from test.csv ids (as public notebooks do).
- 2026-12-16 VQCC: a title claim is not a score: liuzewen123 "33.63905" scored 33.54419. Verify with the official verifiers before submitting any claimed improvement (gate 1).
- 2026-12-16 ops: the owner (or owner-side chat) pushes GPU kernels too; push short high-value GPU jobs (submission notebooks) BEFORE queuing long experiments.
- (one line each: what failed / what worked and why)
- 2026-12-16 NTL [gap-fill 12-16 17:40]: LoRA fine-tune of Qwen3-1.7B on 54k pool passages (1 epoch, 3.2 h T4) + 2 epochs on real -> holdout 0.698 with Hungarian; 4B with 23k passages 0.696: data volume > model size at this budget.
- 2026-12-16 VQCC [gap-fill 12-16 17:40]: host rule (topic 768065) - public .kmx/.kmb reuse counts for medals only, not prizes.
- 2026-12-16 process [gap-fill 12-16 17:40]: the deep-run checklist missed the DISCUSSION scan, briefs for VQCC/Santa/SB, Pools and Debug log tables; the owner asked for gap-filling. Every deep run must tick: notebooks AND discussions per comp, Brief per comp, Pools, Debug log.
- 2026-12-16 NTL: diverse members beat bigger ones: LoRA reader + frozen probe (0.70 / 0.67 alone) = 0.756-0.769 together. Always save per-passage log-probs from every model kernel so ensembles can be tested on CPU.
- 2026-12-16 NTL: per-prompt one-to-one assignment (Hungarian on log-probs) adds ~+0.18 balanced acc to a weak probe (0.506 -> 0.682); pool data +0.1; holdout agrees with prompt-grouped CV within 0.03 -> our CV is trustworthy.
- 2026-12-16 Kaggle image: peft get_peft_model raises ImportError (torchao 0.10 < 0.16); patch peft.import_utils.is_torchao_available and peft.tuners.lora.torchao.is_torchao_available to return False before get_peft_model.
- 2026-12-16 Kaggle: loading two HF models in parallel threads fails (meta tensor copy error); load sequentially with device_map={'':dev}, then run inference threads. Max 2 concurrent GPU sessions per account (owner's kernels count too) -> push refused 'Maximum batch GPU session count of 2'.
- 2026-12-16 VQCC: competition verifiers live at /kaggle/input/<comp>/verifiers/<task>/verify_submission_<task>.py; ROOT = parents[2] of that file (kickmix dir next to verifiers). CLI takes --salt. A CX swap of commuting gates changes the kmb hash -> different shot draw: public-salt gains from it do not transfer to private.
- 2026-12-16 CPU sessions full (owner kernels): CPU-bound jobs can run on a GPU machine (separate session limit) when GPU quota would otherwise expire unused.
- 2026-12-16 Santa: goodpjw2008 search_stats.csv: annealing triwalk gains came from LONG runs (1464 runs in 350 h = ~14 min each, 717 saved) and alternative lineages (91 in 98 h); 60 s runs on the converged frontier gave 0 in 44 core-h. Use >=600 s runs + alt lineages.
- 2026-12-16 Santa: all public 124456 outputs are the same frontier; a public merge gives no edge, only own annealing (owner's santa-anneal kernels) can beat the line. Tool: tools/santa_merge.py (referee replay + per-puzzle min).

## Submissions (per competition; read before any retry)
- 12-17 07:46: no submission (Santa public merge = 124431 = ours; NTL public max 0.744 and GPU quota exhausted so no new commit; nothing validated elsewhere). NTL used 3 of 5 on UTC 12-16.
- 12-17 03:47: santa 59978820 merge of public 124431 COMPLETE 124431 = NEW BEST (on the 10% line, rank 508-675).
- 12-17 00:46: no submission (Santa public frontier still 124434 = ours, 14 public files replay-verified; NTL public max 0.744; SB nothing new; VQCC nothing submittable).
- 12-16 23:45: santa 59970525 merge of public 124434 COMPLETE 124434 = best (tied 10% line).
- 12-16 22:42: ntl 59947570 (0.744 repro) COMPLETE 0.744 = NEW BEST NTL. ntl 59959997 (own v2) 0.411. santa 59968239 merge of public 124436 COMPLETE 124436 = best (Santa daily limit observed: 97 remaining after 3rd submit, i.e. 100/day).
- ntl 59959997 (own pipeline v2) COMPLETE public 0.411 (holdout 0.7685 was INVALID: forced 18-per-prompt grouping). 59959790 = COMPLETE without score (error). 59947570 still PENDING 18:50. NTL UTC 12-16: 3 of 5 used; no new submission from the 18:46 run.
- santa: 59958604 (12-16 17:39) merge of 9 public 124437 = 124437 COMPLETE (tied 10% line). 59922195 (12-15, owner merge) 124457; 59932286 (12-16 03:55) 124456; 59938665 (12-16 07:58) 124450; 59947610 (12-16 12:18) merge 124446 COMPLETE.
- vqcc: 59958949 (12-16 17:52) 33.63905 public baseline (liuzewen123 CX-swap variant; no private gain expected) COMPLETE 33.54419 (claim 33.63905 NOT reproduced; best stays 33.63898). 59750075 33.63202; 59916210 33.63890; 59941991 (owner, 12-16 09:34 JST, kozykappa repro) 33.63898.
- ntl: 59959997 (12-16 18:25, own-ensemble v2) PENDING past 8 min. 59959790 (v1) FAILED on rerun. 59959790 (12-16 18:19, necogy/ntl-own-ensemble v1, holdout 0.7685) ERROR. 59724864 0.443; 59782532 0.453; 59916050 0.743; 59947570 (12-16 12:17, 0.744 repro) still pending at 18:09 (6 h). NTL today (UTC 12-16): 1 of 5 used.
- sb: 59605018 0.41066; 59645710 0.01048; 59920204 0.00927.

## Debug log
| date | comp | submission/kernel | failure class | patch | result |
|---|---|---|---|---|---|
| 2026-12-16 | NTL | 59959790 own-ensemble v1 | unhandled error on hidden rerun within ~80 s (commit fine) | hypothesis: sample_submission.parquet absent in rerun; removed dependency, ids as str, empty text -> "." | v2 59959997 still pending after 8 min (past the failure point; not proven until scored) |
| 12-16 12:50 | NTL | ntl-qwen-layerprobe v1 | notebook state: HF from_pretrained in 2 threads -> meta tensor copy error | load models sequentially with device_map={'':dev} | v2 COMPLETE |
| 12-16 13:21 | NTL | ntl-pool-lora-reader v1 | package: peft vs torchao 0.10 ImportError in get_peft_model | patch is_torchao_available -> False | v2 COMPLETE (3.5 h) |

## In flight (kernels pushed but not yet harvested)
| pushed at | comp | kernel ref | version | accel | purpose | expected outputs |
|---|---|---|---|---|---|---|
| 2026-12-17 03:50 | all | necogy/tpu-smoketest-v6 | 1 | TpuV6E8 | env check jax/torch_xla on v6e | tpu_smoketest.json |
| 2026-12-16 18:16 | all | necogy/tpu-smoketest | 1 | TpuV5E8 | same, v5e (queued >9 h) | tpu_smoketest.json |
| 2026-12-17 08:00 | SB | necogy/sb-tune-h25c | 1 | CPU, <= ~10.5 h | own paired coordinate-descent on H25c constants (11-ish tune / 12 holdout scenarios, 14-day episodes) | metrics.json |
| 2026-12-16 23:37 | SANTA | necogy/santa-longlns-s1..s4 | 1 | CPU x4, timeout 42000 s | same engine, seeds 2,3,4,5 (s4 favours lengths <40 or >260); base = own longanneal + dennis6886 portfolio | submission.csv + metrics.json |
| 2026-12-16 17:34 | (owner) | necogy/wsdm27-replay | - | GPU | owner kernel, do not touch | - |

## Infra notes
- 2026-12-17 03:50: unattended web-fetch of ple-bench.com and arxiv.org was refused (permission prompt unanswered). Gemini API still refused by the proxy; docker/uv present. VQCC titles showed up incidentally in the 03:46 listing (incl. mizeroluckygall 33.63900 one-norm-kink, run 12-16 23:12 JST): nothing opened, left to the Chase task.
- 2026-12-17: scheduled sessions: 2 cores / 8 GB; generativelanguage.googleapis.com and api.groq.com are blocked by the session network policy (proxy 403) -> Gemini-based generation / PELE dev runs must run inside Kaggle notebooks (internet on) with the private secrets dataset, or the owner allows the domain.
- 2026-12-15 23:38: www.kaggleusercontent.com is now ALLOWED: `kaggle kernels output <ref>` works (logs + output files, tested on necogy/sb-round2-v9-repro). Use kernel outputs for metrics, verification and harvest gate 1; older notes saying outputs are unreadable are obsolete.
- This state lives in the private notebook necogy/nightly-agent-state (state.py holds this markdown in a raw triple-quoted string named STATE; never put three double-quotes in this file). www.googleapis.com was allowed on 2026-12-15 (dataset uploads and VQCC zip uploads should now work); notebook push/pull/output work.
- 2026-12-15 22:30 night run: no add_repo tool; plain git clone of StarDataCraft/kaggle works (read), push refused 403 by git proxy (repo not authorized for this scheduled task). backup.sh ran fine locally.
- `kaggle competitions topics` needs subcommand (list/show); `kaggle competitions leaderboard <c> -d` works (googleapis allowed).
- GitHub backup repo: StarDataCraft/kaggle (private). Push works from the owner's chat; scheduled tasks recreated 2026-12-15 23:xx from a chat with the repo attached so their pushes should work too (2026-12-15 22:30 night run was refused). Backup = scripts/backup.sh in the repo.

## GPU / quota ledger
Kaggle free GPU ~30 h/week (resets weekly). Record each night's GPU hours here.
| date | comp | kernel | accel | hours | result |
|---|---|---|---|---|---|
| 2026-12-15 | NTL | ntl-743-repro v1 commit | T4 | ~0.05 | sample-rows path only |
| 2026-12-15 | NTL | submission 59916050 rerun | T4 | ~4.5 | 0.743 |
| 2026-12-16 | VQCC | vqcc-kink-salt-audit v1-v3 | T4 machine (CPU work) | ~1.5 est | pending |
| 2026-12-16 | NTL | ntl-744-repro v1 commit | T4 | ~0.2 | COMPLETE, submitted 59947570 |
| 2026-12-16 | NTL | 59947570 scoring rerun | T4 | ~4.5 est | pending |
| 2026-12-16 | NTL | ntl-qwen-layerprobe v1 (crash) + v2 | T4x2 | ~0.35 | CV 0.682 hung |
| 2026-12-16 | NTL | ntl-pool-lora-reader v1 | T4x2 | ~4 est | running |
| week of 12-14 | total known | | | ~0.05 + NTL rerun | |

## Run log (newest first)
| date | what ran | outcome | submitted? | public score |
|---|---|---|---|---|
| 2026-12-17 07:46 | WORK: longlns s0 = 0 gain; Santa frontier still 124431; NTL scan nothing >0.744; SB tuning kernel built, smoke-tested locally, pushed | SB experiment running | no | Santa 124431, NTL 0.744, VQCC 33.63898, SB 0.00927 |
| 2026-12-17 07:35 | LIVE owner follow-up: PLE guide + agents pages read, PELE brief updated (kit-guide block resolved) | knowledge | no | - |
| 2026-12-17 03:46 | WORK night: Santa frontier 124431 merged+submitted; PELE brief + outline (kit guide fetch blocked: permission unanswered; do not retry unattended); TPU v6 smoke test pushed; longlns still running; night summary | Santa 124431 | Santa | 124431 |
| 2026-12-17 00:46 | WORK night: longlns s0-s4 still running; Santa public frontier unchanged (124434, verified); own VQCC micro-search (invsqrt LP closed; chemistry one-body words unoptimised but not loadable); tools saved | no new best | no | Santa 124434, NTL 0.744, VQCC 33.63898, SB 0.00927 |
| 2026-12-16 23:35 | follow-up of 22:40 run: longanneal s0-s3 = 0 gain (closed); longlns s1-s4 pushed; public frontier 124434 merged+submitted; state + GitHub backup | Santa 124434 | Santa | 124434 |
| 2026-12-16 22:40 | WORK night (21:46 slot, fired late): harvested NTL 0.744 and reader v3; Santa public merge 124436 submitted; scanned santa/ntl/sb new notebooks; follow-up ~23:33 for longanneal + longlns s1-s4 | NTL best 0.744; Santa 124436 | Santa | 124436 |
| 2026-12-16 18:46 | WORK night: NTL v2 = 0.411, root cause = test group sizes (not 18); fixed grouping validated on sim; reader v3 warm-start pushed on GPU; value-set LNS long kernel pushed on CPU; no new public frontier in Santa (124437)/VQCC | diagnosis + 2 kernels | no | - |
| 2026-12-16 18:35 | LIVE owner chat: NTL v1 errored on rerun; fixed, v2 commit reproduced 0.7685, submitted (59959997). VQCC 59958949 = 33.54419. 8B probe NOT re-pushed (18:46 run: GPU ~6.4 h, slots free) | NTL v2 pending | NTL | - |
| 2026-12-16 18:21 | LIVE owner chat (17:34 session): owner said stop wsdm27-replay; it had already finished (395/395), nothing stopped. own-ensemble commit reproduced 0.7685; submitted | NTL own pipeline submitted | NTL | pending |
| 2026-12-16 17:40 | GAP-FILL (owner asked, live session): discussion scan 4 comps, VQCC prize rule, briefs VQCC/Santa/SB, Pools + Debug log filled, 8B probe pushed 17:36 then deleted 18:12 to free the slot for ntl-own-ensemble (pushed 18:12), reader v3 queued for after reset | infra + knowledge | no | - |
| 2026-12-16 17:34 | WORK: harvested NTL readers; own 3-member ensemble + own grouping = holdout 0.7685 (public pipeline 0.743); inference notebook ready, push blocked (2 GPU sessions busy, retried to 18:09); Santa 124437 merged+submitted; VQCC 33.63905 submitted | big NTL gain (LB pending) | Santa, VQCC | Santa 124437 |
| 2026-12-16 12:48 | DEEP: Santa 124446 COMPLETE (rank 502-707, 8.2%); NTL 59947570 still pending; NTL gold-plan step 1 probe done (CV 0.682 / holdout 0.672 with Hungarian; error map recorded); step 2 LoRA readers pushed (q17+q4); HF scan nothing; public scans nothing new; tools/lb_lines.py added | NTL infra + diagnostics | no | - |
| 2026-12-16 12:14 | WORK (late 10:46 slot): harvested VQCC salt audit (all PASS, no gain), NTL 744 repro COMPLETE -> submitted 59947570; owner santa-anneal = 0 gain; Santa public 124446 merged+submitted; launched 4 CPU santa-longanneal kernels (own idea) | NTL+Santa submitted | NTL, Santa | pending |
| 2026-12-16 07:46 | WORK: harvested NTL 0.743 (rank 1.6%), SB 0.00927, Santa 124456; Santa public frontier 124450 merged+verified+submitted (124450); VQCC salt-audit kernel pushed (v1/v2 path bug, v3 running on GPU machine); NTL 0.744 fork pushed | Santa 124450 | Santa | 124450 |
| 2026-12-16 03:46 | WORK (careful, after missed 00:46): NTL+SB still PENDING; LB lines refreshed; Santa public merge 124456 verified + submitted; CPU full (owner kernels); VQCC 33.6390 public found, deferred to verified run | Santa submitted | Santa | pending |
| 2026-12-15 23:33 | LIGHT (no-op): NTL 59916050 + SB 59920204 still PENDING; owner's santa-anneal-s0..s3 kernels seen (owner-run, not ours: do not touch) | nothing due | no | - |
| 2026-12-15 23:30 | LIGHT: NTL/SB still PENDING; quota GPU 6.61/30 h, TPU 0/20; Santa found joined (owner 124457); inspected triwalk dataset, launch deferred to WORK run (helper module missing) | nothing launched | no | - |
| 2026-12-15 22:03 | night: VQCC 33.63890 confirmed (rank 321, top10%); NTL 0.743 still pending; SB V9 fork pushed (CPU); next-project search -> santa-2026 (needs Join), GGA candidate; HF scan: nothing open with prize; GitHub push refused | SB V9 submitted | SB 59920204 | VQCC 33.63890 |
| 2026-12-15 20:18 | short: NTL 0.743 fork submitted (59916050); VQCC 33.63890 repro verified + submitted (59916210) | pending scores | both | - |
| 2026-12-15 | setup (interactive session) | state created; save path tested | no | - |

## Plateau counters
- [12-17 07:46] SB: 1 -> 0 (experiment pending). SANTA: 0 -> 1 (s0 = 0 gain; s1..s4 pending). VQCC 2, NTL 0 unchanged.
Increment when a night brings no validated improvement; reset on improvement. At 3 (or deadline < 48 h) -> mark plateaued and move effort to the next project.
- [12-17 03:46: no new slots spent on VQCC/NTL/SB (no compute free); counters unchanged]
- VQCC: 2 (12-17 00:46: own micro-search, nothing submittable)
- NTL: 0 (12-16 22:40: public best 0.743 -> 0.744; own track v3 gave no grouped gain)
- SB: 1 (12-16 DEEP: no slot, CPU full)
- SANTA: 0 (long-anneal pending)
- (12-16 17:34: NTL reset to 0 on holdout gain)











## Debriefs
(none yet; one entry per finished competition: name, date sent)

## Brief: google-verifiable-quantum-circuit-compilation (VQCC) [gap-fill 12-16 17:40]
- File comp, 3 tasks (invsqrt, DQI, FeMoCo chemistry), geometric mean of cost_ref/cost, verifiers re-seeded from submission hash + secret salt (private-salt risk). Deadline 2027-01-20.
- Lines 12-16: 5% 33.63932, 10% 33.6389; us 33.63898 (5.4%). Huge plateau at 33.63x; top 36.40 = undisclosed research.
- PRIZE RULE (host, topic 768065): cash prizes need an Apache-2.0 generator that programmatically emits every submitted .kmx/.kmb; reusing public pre-compiled files is allowed for leaderboard/medals but NOT for prizes. => our VQCC entries (public archives) are medal-only; VQCC stays MEDAL track, no prize claim.
- Route A only (re-track public frontier cheaply, salt-audit before submitting); owner 12-15: no original research unless a real path appears.
## Brief: santa-2026 [gap-fill 12-16 17:40]
- File comp, 1000 puzzles, program length on 48 registers (lower better); deadline 2027-01-28; Featured $50k, medals.
- Lines 12-16: 5% 124426, 10% 124446 (= us, tied block straddles the line), top 119800 (private lineages). Public frontier = one shared file (all public notebooks identical).
- Route: A (public merge, replay-verified) + own long anneal from alternative lineages (tools/santa_longanneal.py); topic 766739 'engines dry up on the polished frontier' agrees short runs are useless. Teams of top-500 recruit openly (topics 768098, 768116) - merging teams is an owner decision, never ours.
## Brief: neurips-2026-smart-buildings (SB) [gap-fill 12-16 17:40]
- Code comp, Policy.get_action in simulator, 30 hidden scenarios, lower better; deadline 2027-01-15; COMMUNITY (no medals), prize top 8 only (<=0.00854). Paper track separate.
- Us 0.00927 (21.8%); prize line far. Open questions in topics 768155 (occupancy in hidden scenarios), 767300 (ASHP billing cap 'free heat' bug: hosts may patch the simulator -> re-check our policy after any fix), 768428 (LB shows latest vs best).
- Route: A only when CPU is idle; lowest priority.


