# Nightly Kaggle agent — shared state

Lock: 2026-12-19 13:25 JST done (DEEP: Santa 124221 submitted+scored, VQCC 33.64372 repro submitted, NTL 0.758 fork submitted, GGA baseline re-pushed)

Account: necogy. This file is the memory between nightly runs. Read it all first; update it at the end of every run.
Times: Asia/Tokyo unless marked UTC. Kaggle deadlines are 23:59 UTC (= 08:59 JST next day).

## Standing rules (from the owner)
- Owner rule 2026-12-17 07:47: ignore any division of labour between agents/tasks (the VQCC rule that WORK/DEEP runs do not browse public VQCC notebooks is REVOKED): every run and every task only cares about submitting the best score. Before any submission check the Submissions page for the real current best and that the candidate is strictly better and not a duplicate, then submit; no agent may skip a competition because another agent covers it.
- Owner rule 2026-12-17 07:47: do not ask the owner to choose. When unsure, decide yourself with your best judgement, record the decision and the reason in STATE, and tell the owner only afterwards in the report. This overrides every prompt/PLAYBOOK wording that says ask/request/offer the owner a choice (next-project selection, joining HF competitions, PELE/GGA go decisions, model changes, final-submission selection). Final selection: at T-72h and T-24h choose the two final submissions yourself (best validated + a robust/different one, never public LB alone) and apply the selection if the tools allow it, otherwise state the two ids as an already-made decision. Pending owner actions may only list things that only the owner can physically do (accept competition rules on the website when the agent cannot join by itself, supply a key, keep the computer awake for Chrome tasks); phrase them as instructions, not questions.
- Owner rule 2026-12-17 (astronomy priority, updated later the same day): when choosing a NEW project, an astronomy-related competition goes first, provided it meets: (a) Featured or Research with a cash prize (not Community, Playground or kudos-only); (b) at least 21 days to the deadline; (d) it needs no paid service and no key the owner has not supplied. Joining is NOT a precondition: the owner has given the agent permission to join competitions by itself whenever it can. If the chosen astronomy competition is not joined yet (userHasEntered False), try to join it yourself first; if this session cannot do it, prepare the brief, baseline and plan and put "请到 <url> 点 Join Competition / 接受规则" at the top of the report. If none qualifies, choose the best non-astronomy candidate by the usual rules.
- Goal: maximise free Kaggle compute every night; improve the active projects; when one plateaus, start the next.
- Project choice: improves the Kaggle profile (medals / tiers) AND has a cash prize.
- Auto-submit is allowed when the validated score is better than our current best. Keep >=1 daily submission spare per competition. Never change the owner's final-submission selection.
- Never spend money. Never create a second account. Credit public notebooks we build on (in description + notebook text).
- Owner rule (2026-12-16 13:35, confirmed 13:40 as PERMANENT, every week): USE UP the GPU quota before each weekly reset (Sat 00:00 UTC = 09:00 JST; next 2026-12-19). Every run: if a GPU slot is free (max 2, owner kernels count), push the next job from 'GPU queue'; jobs <= 9 h; refill the queue with designed experiments so it never runs dry. Report hours left each run.
- Owner rule (2026-12-16 08:21): every competition carries status 维系 (maintained, improve until it ends and the score is out) or 已放弃 (abandoned, with reason). The 03:46 run ends with a night summary (Night summaries section, last 7).
- Owner rule (2026-12-16 08:10): method = PLAYBOOK.md v2 (= GitHub skills/kaggle-autopilot/SKILL.md): research brief per comp, entry timing, route A/B, 3-gate harvest, CV+holdout anti-overfit, final-selection gate at T-72h/T-24h. Add 'Brief: <comp>' and 'Submissions: <comp>' sections as you work.
- Owner rule (2026-12-16 13:19+): models: the owner allows ANY model change at any time. Now: WORK task and the VQCC Chase task run on claude-sonnet-5-5; DEEP stays on Opus 5.5. Record each model change + reason in the report.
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
[12-19 DEEP 12:47] NEXT (WORK 17:33): (1) harvest ntl 60092384 (fork of vkmxoa 0758, scoring rerun ~4.5 h, free of weekly quota); if scored > 0.744 keep; if 0.752+ NTL silver. If it fails, try necogy/ntl-0757-deb5 (pulled in ~/work/ntl in the DEEP run; regenerate with prepare like 0758: pull, add credit cell, id necogy/ntl-0757-deb5, push when a GPU slot is free). (2) vqcc 60092078 (kozykappa 33.64372) pending: if < 33.64318 fall back to goodpjw2008 qcc-past-the-one-norm-kink-lb-33-6437 (gm 33.643514, official verifiers). (3) gga-base-0429 v1 pushed 13:2x (RTX Pro 6000; QUEUED); when COMPLETE submit it (-k necogy/gga-base-0429 -v 1, credit ozertuu). (4) Santa: re-merge public at every run; frontier 124221 (we submitted, COMPLETE).
[12-19 02:21 NIGHT] PROJECT CHOICE = SANTA (public merge refresh, CPU only). Reason: the only project where tonight has a verified, cheap gain. Our 124322 (60042061) fell to rank 1167/6537 (17.9%), below the 10% bronze line 124314 (rank 654). Newest public outputs (sefacicek46 hyperwalk 124314, goodpjw2008 deep-rebuild 124314, dennis6886 124314, farshidamira 124314, boruikang 124315) replay-verified: merge = 124314, submitted 60072340 (COMPLETE 124314, new best). Santa 维系 -> 进攻 (medal lost + concrete cheap path; recorded). Checked and NOT chosen: VQCC (33.64372 claims fail their own logs: GM 33.592; no verified path), NTL (public claims 0.752-0.754 are GPU-only, GPU exhausted to 09:00 JST), GGA (GPU-only, baseline stays queued for DEEP 12:47), SB (no medal, no path).
NEXT (DEEP 12:47 after reset): (a) Santa: when 60072340 is scored, re-merge newest public outputs at every DEEP run and at T-24h; (b) NTL: reproduce the best 0.752-0.754 claim (csvyyds ntl-754-kozy-27b-w220-fork or vkmxoa ntl-0754-kozykappa-repro) only if its logs show a holdout; (c) GGA baseline gga-base-0429 (unchanged).
[12-17 17:33 run] Only 进攻 project = GGA. Older queue items (0v..6) are obsolete and removed.
1. SAT 12-19 DEEP 12:47 (after the 09:00 JST GPU reset): GGA baseline. `bash ~/gh/kaggle/tools/queued/gga-base/prepare.sh <dir>` then `kaggle kernels push -p <dir>` (necogy/gga-base-0429, private, RTX Pro 6000, commit run skips the model so it is short); when COMPLETE submit it (kaggle competitions submit generalist-gaming-agent -k necogy/gga-base-0429 -v 1, find the output file name; credit ozertuu). Then write 'Brief: GGA' (discussions, variance, GPU cost of one local eval) and design the first own change (scripted-solver / start-step / timing idea) with a way to validate it. Do not touch the owner's gga-agent-0-429.
2. [DONE 12-18 08:33: no trial accepted, SB closed] harvest sb-tune-h25c (done ~18:30 JST 12-17): accept only if holdout_rel < -0.3% and wins >= 60% -> submission notebook = sb-round2-v9-repro + metrics['best'] constants, submit with credit (vitorhugobarbedo, danielwuu). Then SB stays 维系, no further experiments.
3. Sat 12-19 08:33: nothing to launch (before reset); submissions only if something validated.
4. NEW-PROJECT scan (DEEP): only GGA qualified on 12-17 (no astronomy with cash; petfinder-ai-fur-good = hackathon needing a public notebook + live website, no medals; nfl-big-data-bowl-2027 = analytics, no medals).

## Project modes (进攻 / 维系 / 已放弃; owner PLATEAU rule of 12-17)
- [12-19 12:47 DEEP review] Modes now: GGA 进攻, SANTA 进攻 (public merge only), NTL 维系 -> 进攻 (bronze lost: 0.744 rank 1126/10316 vs 10% line 1031; concrete cheap path = fork of public vkmxoa 0.757/0.758 pipeline, scoring reruns do not use weekly quota), VQCC 维系 (bronze lost: 33.64318 rank 738 vs 10% line 33.64372; hold task = public repro submitted: kozykappa 33.64372), SB 维系, PELE/squares 已放弃. 3 进攻 projects = limit; no new project taken (Novartis breast cancer Featured $50k, deadline 2027-03-18, 1445 teams, not entered = candidate for the next free slot; no astronomy candidate with cash on Kaggle or HF).
- [12-17 17:33] GGA = 进攻 (NEW project; it was only a "candidate", never worked). Research $50k, deadline 03-01, 2921 teams. Reason: a reproducible public agent claims 0.429 vs 5% 0.409 / 1% 0.434 / 10% 0.397 = silver zone; code-comp reruns are free of weekly quota; only open cash+medal candidate.
- [12-17 17:33] NTL = 维系. Reason: no validated public gain from own work (reader v3 grouped gain 0; own pipeline LB 0.411; blending own members into the public pipeline cannot be validated offline); gold gap 0.05 not closable with free quota; silver held at the tie (0.744 = 5% line). Hold: reproduce any strictly better public notebook; final selection at T-72h/T-24h (deadline 01-14).
- [12-19 02:21] SANTA = 进攻 (returned from 维系). Reason: bronze lost (124322 rank 1167/6537 vs 10% line 124314); public merge at 124314 replay-verified = cheap CPU path. Own annealing / value-set LNS stay CLOSED (Lessons).
- [12-19 02:21] NTL = 维系 (unchanged). Silver (5% line 0.747) lost; bronze tie 0.744 holds (rank 891/10252). Public claims 0.752-0.754 unverified: GPU reproduction after reset only.
- [12-19 02:21] VQCC = 维系 (unchanged). Bronze lost by 0.00028 (33.64318 rank 635/5168 vs 10% line 33.64346). Claimed 33.64372 NOT validated (own logs GM 33.592). No cheap verified path yet.
- [12-17 17:33] SANTA = 维系. Reason: own search gives 0 (triwalk anneal 1072 runs + value-set LNS 5 x 11 h); gains only from public merges. Hold: public merge at DEEP runs.
- [12-17 17:33] VQCC = 维系. Reason: own micro-search not loadable (needs a loader compiler); huge tied plateau; the VQCC hold task covers the public frontier.
- [12-17 17:33] SB = 维系. Reason: Community (no medals), top-8 prize needs about -8% vs our 0.00927. Only harvest the running sb-tune-h25c.
- [12-17 17:33] PELE = 已放弃 (agent decision). Reason: no medals; dev sweeps need a local Docker daemon + long model-API runs, which 25/60-min runs cannot provide and Kaggle has no Docker; guide conflicts on personal keys; prize needs top 3 on hidden tasks. Repo StarDataCraft/pele-agent untouched.
- squares-in-squares = 已放弃 (Playground, no medals; owner's notebook untouched).

## Competitions

### google-verifiable-quantum-circuit-compilation (VQCC)
- Deadline: 2027-01-20 UTC. Prize: $150k (1st 50k ... 6th 5k; single-task prizes 3x$10k; longest-leader 10k).
- Type: FILE submission (zip: invsqrt.kmb/kmx, dqi.kmb/kmx, dfthcsos/angle_k_*.kmb + submission.npz). 5/day. Scoring ~45 min. Higher = better.
- Metric: geometric mean over 3 tasks of cost_ref/cost. Verifiers in competition files `verifiers/`; tests are re-seeded from submission hash + secret salt (private-salt risk: circuits that fail some shots).
- LB 2026-12-16 07:50: n 4936, top 36.40105, r10 34.776, 1% 33.890, 5% 33.63911, 10% 33.6389 (= us, edge), 20% 33.6329; we rank 358-503 (7.3%). 33.63898 would be rank ~255. goodpjw2008 33.6390 archive = chemistry refit (deterministic, error 0.01999999996) + varianceofx invsqrt eea0b104 + DQI e24f98be with CX swap (ecf0e293, same circuit, different hash-seeded draw: no private gain). Its default-salt score 33.639053, public 33.63898.
- LB 12-16 12:55: n 4949, top 36.40105, r10 34.834, 1% 33.906, 5% 33.63932, 10% 33.6389, 20% 33.633; us 33.63898 rank 267-454 (5.4%).
- 2026-12-16 12:20: owner submitted kozykappa 33.63898 repro himself (59941991, 09:34 JST) = our best 33.63898, rank ~267/4949 (5.4%). Our 3-salt audit of goodpjw2008 33.6390 archive: dqi cand PASS x3 (value_errors 0/1/2), invsqrt cand PASS x3 (scores ~= base), chemistry PASS -> robust; not submitted (public ties 33.63898, no validated gain). Keep as final-selection candidate. LB 12:20: 1% 33.90256, 5% 33.63931, 10% 33.6389.
- 2026-12-19 02:21 NIGHT: LB n 5168: 5% 33.64913, 10% 33.64346, 20% 33.63898; us 33.64318 rank 635 (12.3%, bronze lost by 0.00028). Claims 33.64372 (mizeroluckygall, areebbb, youichwada; 184 MB zips) rejected: their own verification logs give local portfolio GM 33.592; chemistry gain vs ours ~1e-6 relative only. Not submitted.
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
- 2026-12-19 02:21 NIGHT: LB n 10252: 1% 0.756, 5% 0.747 (silver line), 10% 0.744 (bronze line); us 0.744 rank 891 (tie, bronze holds, silver lost). New public claims 12-18: csvyyds ntl-754-kozy-27b-w220-fork (0.754), vkmxoa ntl-0754-kozykappa-repro, sosyuki 0754 NF4, zehaozhao v49 clmfast752 (0.752), mizeroluckygall louder-27b 0.752 stack. Unverified; GPU only.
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
- [12-17 17:33 mode 维系]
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
- 2026-12-19 02:21 NIGHT: public frontier 124314 (sefacicek46 hyperwalk, goodpjw2008 deep-rebuild, dennis6886, farshidamira; boruikang 124315). Merged + replay-verified = 124314, submitted 60072340 (COMPLETE 124314, scored 02:27 JST). LB before: top 119490, 5% 124273, 10% 124314, 20% 124327; we were 124322 rank 1167/6537. cosmorin 124,272 family: logs only, no csv -> not usable.
- Our best: 124446 (59947610 COMPLETE) / 124450 public (59938665, 12-16). Earlier 124456, 124457 (submission 59922195, 2026-12-15 22:59 JST, made by the owner in another chat: merge of public programs, local referee replay). Top-10% line was 124459.
- Build notes (23:35 LIGHT run): source dataset goodpjw2008/santa-2026-dag-lns-programs has triwalk.cpp (CLI --time --seed --T --cap --rb --deep --cycles; stdin = encoded programs), tri_driver.py, driver.py, our_programs.csv (1000 rows, id,program JSON list), anneal_by_size.csv (17.9k triwalk runs -> only 8 shorter: low yield on converged frontier). BUT the dataset's pfmt.py is only the shard tool: load_puzzles/replay/encode/parse_results/ROOT are missing, so tri_driver.py will not run as is. Needed: write our own pfmt (puzzles.csv loader, exact referee replay, encode format read from triwalk.cpp main/input parser) then a CPU kernel (4 cores, ~11 h, writes best.csv + progress json every 30 min). Own idea for the submission: our multi-seed annealing + per-puzzle merge with the owner's 124457 file (ask owner where it is / rebuild by merging public programs).
- Plan after Join: (1) fork the 124,459 notebook privately, replay-verify, submit (= line). (2) CPU notebooks (4 cores x 12 h, several in parallel) running triwalk on all puzzles with different seeds, merge shortest valid per puzzle, submit when total < public best. (3) Consider a GPU deep-rebuild run within the budget. Credit goodpjw2008 + sources.

### generalist-gaming-agent (GGA, candidate)
- 2026-12-19 02:21: LB n 3048: top 0.588, 1% 0.436, 5% 0.410, 10% 0.398. No own submission. Public claims 0.429 (ozertuu, yummyummy repro 12-18). GPU-only; waits for reset and DEEP 12:47.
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
- (none new 12-19 DEEP)
- (12-17 17:33) GGA is already joined; nothing to accept. PELE dropped by the agent (see Project modes).
- (12-17 03:46, updated 12-17) Keep the computer awake at 17:45 JST on odd days for the VQCC Chase (Chrome) task: we sit on the bronze line and that task owns the public frontier.

## LB snapshot 2026-12-17 17:40 JST
- GGA n 2921: top 0.588, r10 0.465, 1% 0.434, 5% 0.409, 10% 0.397, 20% 0.382; no submission yet.
- (12-18 13:15) SANTA n 6430: top 119533, 1% 123573, 5% 124294, 10% 124323; us 124322 rank ~487 (7.6%). VQCC best 33.64318.
- SANTA n 6324: top 119639, 1% 123691, 5% 124388, 10% 124427 (= us after 60002411, rank 562-731, line 632); was 15.7% before the merge.
- NTL n 10024: top 0.842, r10 0.816, 1% 0.754, 5% 0.744, 10% 0.743; us 0.744 rank 185-930 (1.8%).
- VQCC n 5049: top 36.41418, 5% 33.64147, 10% 33.639; us 33.639 rank 323-555 (6.4%).
- SB n 1184: top 0.00814, top8 ~0.00852, 10% 0.00897; us 0.00927 rank 269-304 (22.7%).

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

## Night summaries (newest first, keep 7)
- 2026-12-19 08:33 WORK: SANTA 进攻 124314 (60072340 COMPLETE, 10% line tie; re-merge at DEEP 12:47). GGA 进攻: no submission, baseline launches at DEEP 12:47 after the 09:00 GPU reset. NTL 维系 0.744 (bronze tie holds; silver lost). VQCC 维系 33.64318 (bronze lost by 0.00028). SB 维系 0.00927. PELE/squares 已放弃. GPU 30.28/30 h (reset 09:00 JST), TPU 0.02/20 h (v5e smoke test OK: jax+torch_xla work; no TPU-ready job). Owner to-dos: none.
- 2026-12-19 02:21 NIGHT: SANTA 维系 -> 进攻 (bronze lost at 124322, rank 1167/6537; newest public merge 124314 replay-verified, submitted 60072340, COMPLETE 124314 = new best). NTL 维系: silver (0.747) lost, bronze tie at 0.744 holds; public claims 0.752-0.754 unverified (GPU after reset). VQCC 维系: bronze lost by 0.00028 (33.64318 rank 635/5168); claimed 33.64372 rejected (own logs GM 33.592). SB 维系 0.00927 rank 308/1220 (no medal). GGA 进攻: no submission, GPU only, baseline still in DEEP 12:47. GPU 30.28/30 h (exhausted to 09:00 JST), TPU smoke tests still QUEUED. Owner to-dos: none new.
- 2026-12-18 08:33: GGA 进攻 (baseline queued for Sat 12-19 12:47 after GPU reset; no submission yet; 5% line 0.409). NTL 维系 0.744 (silver edge). Santa 维系 124427 (refreshed later to 124322 at 13:13 catch-up). VQCC 维系 33.63900 (now 33.64318 via 60034412). SB 维系 0.00927, sb-tune-h25c finished with 0 accepted change. PELE/squares 已放弃. GPU 30.28/30 h (exhausted), TPU 0/20 (smoke tests QUEUED >28 h, no job launched). Owner to-dos: none new (VQCC Chase computer-awake note still stands on odd days).
- 2026-12-17 ~08:50 JST: schedule moved to 08:33/17:33; 3-hourly sprint and nightly deep tasks deleted; owner rules of 12-17 (incl. astronomy priority and join permission) written to Standing rules.
- **2026-12-17 (18:46-04:00)**: Santa 维系 124431 rank 508-675/6247 (8.1%, bronze line), merges 124436->124431, longanneal closed (0), 5 longlns running -> 07:46/10:46. NTL 维系 0.744 rank 159-634/9922 (silver edge 496; gold 0.793), own pipeline 0.411 (variable group sizes), reader v3 no gain -> wait GPU reset. VQCC 维系 33.63898 rank 431-640/5007 (bronze 500, tied), nothing submittable -> Chase task 10:39. SB 维系 low 0.00927 rank 255-288/1133, no change. PELE 维系 brief+outline, dev runs blocked (Gemini domain). GGA candidate. Squares 已放弃 (no medals). GPU 30.3/30 h (~6 h tonight incl. owner), TPU 0/20 (2 smoke tests queued). Owner to-dos: allow Gemini domain; computer awake 10:39; PELE venue. Sent by message + push ~04:00.

## Usage (Claude usage guard; see USAGE GUARD in the task prompt)
- Schedule (JST): WORK runs 08:33 and 17:33 JST daily; DEEP 12:47 every 3rd day-of-month; VQCC hold 17:45 on odd days; morning brief 08:20. After a missed run (usage lock-out): one careful run, then full strength + catch up all missed work.
- Owner pause until: none
- Missed runs (to catch up; empty = none):
  - (none; 00:46 miss caught up by 07:46)
- Run starts (last 10, newest first):
  - 2026-12-19 12:47 DEEP
  - 2026-12-19 08:33 WORK
  - 2026-12-19 02:21 NIGHT (extra)
  - 2026-12-18 17:34 WORK
  - 2026-12-18 13:20 WORK catch-up (owner-requested Santa refresh + VQCC record)
  - 2026-12-18 13:12 WORK (off-slot firing; 17:33 slot still expected)
  - 2026-12-18 08:33 WORK
  - 2026-12-17 17:33 WORK
  - 2026-12-17 07:46 WORK
  - 2026-12-17 03:46 WORK (night)
  - 2026-12-17 00:46 WORK (night)
  - 2026-12-16 22:40 WORK (night; 21:46 slot fired at 22:39)
  - 2026-12-16 18:46 WORK (night)
  - 2026-12-16 17:34 WORK (15:46 slot fired late)
  - 2026-12-16 12:48 DEEP
  - 2026-12-16 12:14 WORK (10:46 slot fired late at 12:14)
  - 2026-12-16 07:46 WORK (full strength, last before 09:00 reset)

## Quota (live from https://www.kaggle.com/api/v1/kernels/quota — refresh every run, see PLAYBOOK §1)
- 2026-12-19 12:50 JST: GPU_left 26.4 h (used 3.62/30), TPU_left 20 h, hours_to_reset 164 (Sat 12-26 09:00 JST). Committed: gga-base commit (short) + NTL reruns (free). Uncommitted ~26 h GPU / 20 h TPU NOT launched: both GPU slots busy (owner wsdm27-dev-eval + our GGA/NTL), and no ROI-positive long job exists (own NTL readers closed, GGA own change not designed, Santa own search closed, TPU queue never starts). Design a GGA own change / NTL variant next WORK run and launch when slots free.
- 2026-12-19 08:35 JST: GPU_left 0 h (used 30.28/30; resets in 0.4 h at 09:00 JST), TPU_left ~20 h (used 65 s), hours_to_reset 0.4; committed: GPU 0, TPU 0 (tpu-smoketest-v6 still QUEUED); uncommitted: GPU 30 h after 09:00 (DEEP 12:47 launches GGA baseline + fills), TPU 20 h NOT launched (no TPU-ready job; see Infra notes). Next week reset Sat 12-26 09:00 JST.
- 2026-12-19 02:21 JST: GPU used 109022 s = 30.28 of 30 h (exhausted; reset 2026-12-19 00:00 UTC = 09:00 JST), reserved 0. TPU 0 of 20 h used, smoke tests (v5e, v6e) still QUEUED. CPU: nothing running from this run. No GPU push tonight.
- 2026-12-18 17:36 JST: GPU_left 0 h (used 30.28/30), TPU_left 20 h, hours_to_reset 15.4, committed: GPU 0, TPU 0 (both smoke tests still QUEUED >46 h/>38 h), uncommitted TPU 20 h not launched (TPU queue has never started a job; no TPU-ready job). Nothing finished, no submission waiting (santa 60042061 / vqcc 60034412 scored). COST exit.
- 2026-12-18 13:14 JST: GPU_left 0 h (used 30.28/30), TPU_left 20 h, hours_to_reset 19.8, committed: GPU 0, TPU 0 (both smoke tests still QUEUED); uncommitted TPU 20 h not launched (no TPU-ready job). CPU 5 free. Nothing in flight finished.
- 2026-12-18 08:35 JST: GPU_left 0 h (used 30.28/30, exhausted to 12-19 09:00 JST), TPU_left 20 h, hours_to_reset 24.4, committed: GPU 0, TPU ~0.1 h (smoke tests v5e/v6e still QUEUED >38 h/>28 h); uncommitted TPU 20 h NOT launched (no TPU-ready job; TPU queue has never started a job). CPU: nothing running (5 free).
- 2026-12-17 17:35 JST: GPU_left 0 h (used 30.28/30), TPU_left 20 h, hours_to_reset 39.5, committed: GPU 0, TPU ~0.1 h (two env smoke tests, v5e QUEUED >23 h, v6e >13 h); uncommitted TPU 20 h NOT launched: no TPU-ready job (env never confirmed, TPU queue has not started a single job). CPU: sb-tune-h25c only. No CPU refill (no 进攻 CPU work).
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
- 12-19 02:21: santa best = 124314 merge (60072340, COMPLETE 124314; from public hyperwalk 124314, cross-checked dennis6886/goodpjw2008/farshidamira).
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
| santa | 12-19 DEEP: ozertuu open-frontier, sefacicek46 hyperwalk + beam-dict (no csv), boruikang, goodpjw2008 gap-guided, dennis6886, jinusun, prvsiyan, katsudonchan, viktorbarbarich, hazard1919 (cosmorin 124,221 spam = no csv) | 124221 | replay-valid, identical frontier, merged = 124221, submitted 60092057 | 12-19 |
| vqcc | 12-19 DEEP: kozykappa vqcc-33-64372-lb-deep-chemistry-refit (official dfthcsos verify PASS, projection 33.64372), goodpjw2008 one-norm-kink 33.6437 (receipt gm 33.643514, official verifiers default salt, 0 failed shots) | 33.64372 | ACCEPTED (reverses 12-19 02:21 rejection: LB 10% line itself = 33.64372, many teams there); submitted kozykappa 60092078, goodpjw2008 kept as fallback | 12-19 |
| ntl | 12-19 DEEP: vkmxoa ntl-0758-bias-only (0.758), ntl-0757-deb5 (0.757), bigbag1983 ntl-0754-divfix/sink15, kagglebbgg clm50 (0.754); all forks of paysis 27B NF4 + lightningv08 pipeline with small coefficient tweaks | 0.754-0.758 | 0758 forked (60092384); 0757 pulled, not pushed (no slot; near-duplicate); tweaks are public-LB tuned, so private risk | 12-19 |
| santa | 12-19 02:21: sefacicek46 hyperwalk-pollard-rho 124,314 (csv), goodpjw2008 deep-rebuild 124,314 (2 csv), dennis6886 portfolio 124,314, farshidamira opprime 124,314, boruikang live-intel 124,315, sefacicek46 beam-dict (log only; own assert says expected 124,481) | 124314 | replay-valid; merged = 124314 (all 1000 from hyperwalk); submitted 60072340 | 12-19 02:21 |
| santa | 12-19 02:21: cosmorin 124-272 family (~20 notebooks, 12-18 13:3x), yummyummy 124295 repro, ghazarosbarseghyan91 verified-merge (no output), jakiduy 124,795 | 124272 | rejected: cosmorin = logs only, no csv (unverifiable); jakiduy worse | 12-19 02:21 |
| vqcc | 12-19 02:21: mizeroluckygall two-window-dqi-fast, areebbb hidden-costs, youichwada two-window-dqi-coset (all 33.64372) | 33.64372 | REJECTED: own verification logs give local GM 33.592 (youichwada 33.592177, areebbb 33.592184); chemistry gain ~1e-6 relative, far below the +0.00054 needed | 12-19 02:21 |
| ntl | 12-19 02:21 scan: csvyyds ntl-754-kozy-27b-w220-fork, vkmxoa ntl-0754-kozykappa-repro, sosyuki 0754 NF4, zehaozhao v49 clmfast752, huanansu zh752 x9, mizeroluckygall louder-27b, paysis 0.743 | 0.752-0.754 | UNVERIFIED (titles only; GPU reproduction needed; not fetched tonight) | 12-19 02:21 |
| gga | 12-19 02:21 scan: yummyummy 0.429 repro, piloli flexv34 forks, goodpjw2008 0.414, orel1986 0.401 | 0.429 | not run (GPU only); DEEP queue | 12-19 02:21 |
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
| 12-19 | SANTA | public merge refresh 124322->124314 (6 newest public outputs, replay-verified) | 25 | 0 | -8 instr (bronze line regained at tie, pending LB) | baseline; medal track |
| 12-19 | VQCC | verify 33.64372 claims from their own logs | 10 | 0 | 0 (claim fails own GM 33.592) | rejected, no submission |
| 12-18 | SB | paired param search on H25c constants (sb-tune-h25c, harvested) | 4 | 0 (CPU ~10 h) | 0: no trial accepted (best={}; best trials rel +0.1..+0.9% on tune set, wins<=3/11, none with holdout gain) | CLOSED: SB stays 维系, no submission |
| 12-17 | SANTA | value-set LNS s1-s4 (4 x 11 h CPU) | 3 | 0 (CPU) | 0 | CLOSED: LNS gives 0; Santa = public merge only |
| 12-17 | SANTA | public merge refresh 124431->124427 | 5 | 0 | -4 instr (rank 15.7% -> ~9-12%) | hold |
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
- 2026-12-19 VQCC: my 02:21 rejection of the 33.64372 claims was WRONG: logs showing a local GM of 33.592 are another metric/setup, not the LB. Cross-check a claim with the LB lines first (10% line was exactly 33.64372 = many real teams) and with the author's official-verifier PASS lines; submit (5/day, cheap) rather than reject on a log number.
- 2026-12-19 ops: GPU session limit 2 includes QUEUED kernels and the owner's; a long-queued RTX Pro 6000 job (GGA) blocked a T4 NTL push; delete the queued one (kaggle kernels delete -y <own ref>), push the quick one, re-push after.
- 2026-12-19 VQCC: a title claim whose author's own verification log gives a lower gm (33.592 vs 33.644) is not a frontier. Read the author's local GM first (cheap gate before any salt test).
- 2026-12-19 Santa: the public frontier moved 124322 -> 124314 in about 13 h (6 new outputs, 12-18 13:15 -> 12-19 02:21). A merge check at every run keeps us near the 10% line. Notebook titles with a 124,xxx claim but no csv output are unusable (cosmorin 124,272).
- 2026-12-19 NTL: public claims of 0.752-0.754 appeared 12-18 (csvyyds, vkmxoa, sosyuki, zehaozhao, mizeroluckygall). Verify before any fork.- 2026-12-18 SB: H25c constants are already at a local optimum on paired tune scenarios (all single-constant moves worse or tie); policy-level change (not constants) would be needed; SB = 维系, no more experiments.
- 2026-12-17 17:33: value-set LNS s0..s4 = 0 gain (closed). The public Santa frontier moves a few instructions every half day, so a held score drops below the 10% line quickly: merge at each DEEP run and at T-24h.
- 2026-12-17: kaggle CLI 2.2.5 `competitions pages <c> list` fails; use ApiListCompetitionPagesRequest via KaggleApi.build_kaggle_client().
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
- 12-19 DEEP: santa 60092057 merge of 10 public 124221 outputs, replay-verified, COMPLETE 124221 (10% line 124263 -> inside). vqcc 60092078 kozykappa 33.64372 zip (PENDING; 1 of 5 used UTC 12-19). ntl 60092384 = necogy/ntl-0758-bias-only v1 (PENDING; 1 used of 5).
- santa: 60072340 (12-19 02:23 JST, NIGHT) merge of public 124314 outputs, replay-verified 1000/1000, COMPLETE 124314 = NEW BEST (supersedes 60042061 at 124322; 10% line tie). Credits: sefacicek46 (hyperwalk source of all 1000), goodpjw2008, dennis6886, farshidamira, boruikang (checked, not better).
- santa: 60042061 (12-18 13:13 JST, catch-up) merge of 15 public outputs, replay-verified, COMPLETE 124322 = NEW BEST (rank ~487/6430 = 7.6%; LB: top 119533, 1% 123573, 5% 124294, 10% 124323). Credits akibshaikh07 (999 puzzles), goodpjw2008, boruikang etc. cosmorin 124295 notebooks have no csv output (log only). Used 1 of 100 daily.
- vqcc: 60033263 and 60034412 (12-18 09:06 / 09:27 JST, made by a session/owner outside this run: avazaku repro of Syed Asad Ali / Atakan Aldemir V27 + kozykappa refit chemistry) both COMPLETE 33.64318 = NEW BEST vqcc (recorded 12-18 13:15; no VQCC submission from this run).
- santa: 60002411 (12-17 17:38 JST) merge of public 124427, replay-verified, COMPLETE 124427 = best.
- vqcc: 59984660 (12-17 08:36 JST, other session: goodpjw2008 one-norm-kink V25) COMPLETE 33.63900 = best.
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
| 2026-12-19 13:2x | GGA | necogy/gga-base-0429 | 1 | RTX Pro 6000 | baseline fork of ozertuu 0.429 (first push 12:5x deleted at 13:0x to free a slot for NTL, re-pushed) | commit then submit -k |
| 2026-12-19 13:1x | NTL | necogy/ntl-0758-bias-only | 1 | T4x2 | fork of vkmxoa 0.758; COMPLETE commit, submission 60092384 PENDING (scoring rerun) | score |
| 2026-12-17 03:50 | all | necogy/tpu-smoketest-v6 | 1 | TpuV6E8 | env check jax/torch_xla on v6e | tpu_smoketest.json |

## Infra notes
- 2026-12-19 08:35 TPU v5e-8 smoke test (necogy/tpu-smoketest) COMPLETED after ~2.3 days in queue (ran ~65 s): jax 0.11.0 sees 8 TPU devices (v5litepod-8), 175.6 TFLOPS matmul per device; torch_xla 2.8.0 gives xla:0; flax 0.12.8, optax 0.2.9, transformers 5.12.1, torch 2.8.0+cpu (CPU torch, TPU only via torch_xla). Queue wait is days, so any TPU job must be a self-contained jax/torch_xla kernel pushed with --accelerator TpuV5E8 and a 6-9 h checkpointed design; launch only if a TPU-fit job exists (candidate: NTL reader LoRA in jax/flax if NTL goes back to 进攻; GGA needs GPU SGLang, Santa is CPU).
- 2026-12-19: `gh repo clone StarDataCraft/kaggle` fails (GraphQL 403). Use plain `git clone --depth 1 https://github.com/StarDataCraft/kaggle.git ~/gh/kaggle` (works).- 12-17 11:40: Gemini API reachable from sessions (supersedes the older 'blocked by proxy' notes). Kaggle API returned 429 for 25+ min around 10:07-10:30 JST; space out calls.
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
| 2026-12-19 12:47 | DEEP (~35 min): Santa merge 124221 submitted (COMPLETE); VQCC kozykappa 33.64372 submitted; NTL vkmxoa 0758 forked + submitted; GGA baseline pushed (re-pushed after slot clash); HF/Kaggle scan: no astronomy cash comp, Novartis breast cancer ($50k, 03-18) logged as next candidate | submissions pending | Santa, VQCC, NTL | Santa 124221, NTL 0.744 (0758 pending), VQCC 33.64318 (33.64372 pending), SB 0.00927 |
| 2026-12-19 08:33 | WORK (~5 min): TPU v5e smoke test harvested (jax+torch_xla OK); Santa 60072340 scored 124314; GPU exhausted until 09:00 JST; nothing launched/submitted | infra | no | Santa 124314, NTL 0.744, VQCC 33.64318, SB 0.00927 |
| 2026-12-19 02:21 | NIGHT (lock 02:21): project choice SANTA; 6 public outputs merged = 124314 (replay-verified), submitted 60072340 (COMPLETE 124314); VQCC 33.64372 claims checked and rejected; NTL/GGA claim scan (no GPU; quota exhausted until 09:00 JST) | Santa 124314 | Santa | Santa 124314, NTL 0.744, VQCC 33.64318, SB 0.00927 |
| 2026-12-18 13:25 | CATCH-UP WORK (owner request): Santa merge of 15 public outputs = 124322 (was 124427), submitted 60042061 COMPLETE 124322, rank ~487/6430 (7.6%, inside 10% line 124323); VQCC new best 33.64318 recorded (60033263, 60034412) | Santa -105 | Santa | Santa 124322, NTL 0.744, VQCC 33.64318, SB 0.00927 |
| 2026-12-18 13:12 | WORK (~3 min, off-slot): only TPU smoke tests in flight (still QUEUED), GPU exhausted to 12-19 09:00, no submission waiting; nothing to harvest/submit/launch | no change | no | Santa 124427, NTL 0.744, VQCC 33.63900, SB 0.00927 |
| 2026-12-18 08:33 | WORK (~5 min): sb-tune-h25c harvested = no accepted trial (closed); GPU exhausted to 12-19 09:00 JST, TPU queue still dead; nothing launched or submitted; GGA baseline stays queued for Sat DEEP 12:47 | no change | no | Santa 124427, NTL 0.744, VQCC 33.63900, SB 0.00927 |
| 2026-12-17 17:33 | WORK (~9 min): longlns s1-s4 = 0 gain; Santa merge 124427 submitted; modes set (GGA 进攻; NTL/Santa/VQCC/SB 维系; PELE 已放弃); GGA baseline script queued for Sat DEEP; sb-tune still running | Santa 124427 | Santa | Santa 124427, NTL 0.744, VQCC 33.63900, SB 0.00927 |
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
(obsolete since 12-17: replaced by the PLATEAU -> HOLD rule, see Project modes.)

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


