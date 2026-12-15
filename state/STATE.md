







# Nightly Kaggle agent — shared state

Lock: 2026-12-16 03:46 JST done (WORK, ended 04:05)

Account: necogy. This file is the memory between nightly runs. Read it all first; update it at the end of every run.
Times: Asia/Tokyo unless marked UTC. Kaggle deadlines are 23:59 UTC (= 08:59 JST next day).

## Standing rules (from the owner)
- Goal: maximise free Kaggle compute every night; improve the active projects; when one plateaus, start the next.
- Project choice: improves the Kaggle profile (medals / tiers) AND has a cash prize.
- Auto-submit is allowed when the validated score is better than our current best. Keep >=1 daily submission spare per competition. Never change the owner's final-submission selection.
- Never spend money. Never create a second account. Credit public notebooks we build on (in description + notebook text).
- Owner rule (2026-12-15 23:43): be flexible but never slack; work lost to a usage reset must be made up afterwards.
- Owner rule (2026-12-15): give each competition at most ~30 min of agent work per run; no validated improvement -> move to the next one.
- Owner rule (2026-12-15 22:51): split effort HALF/HALF. (a) Medal track: start from the best public solution, BUT every submission must also carry at least one idea of our own (a validated change: own search/tuning/robustness step, own ensemble member, etc.); a plain copy is only allowed as a short-lived baseline. Write what our own idea was in the submission message and in STATE. (b) Prize track: one competition gets original research aimed at the prize places; public code is only the starting point.
- Track assignment (agent decision 2026-12-15 22:55): PRIZE track = NTL (public 0.743 vs top 0.842: big undisclosed gap; deadline 2027-01-13; we have prompt-grouped CV infra; logs of our kernels are readable via `kaggle kernels output <ref> --file-pattern '.*\.log'`, so print metrics to stdout). GGA is the second prize-track candidate after NTL. MEDAL track = VQCC (own idea: multi-seed private-salt robustness check of inverse, then per-task micro-search), Santa (own idea: our own CPU annealing/merge on top of the public frontier), SB (prize only, no medals).
- Runs (from 2026-12-16): DEEP 12:47 + WORK every 3 h incl. nights (00:46/03:46/07:46/10:46/15:46/18:46/21:46 JST). Owner (23:40): work hard at night too, not just light checks.
- Owner rule (2026-12-15 23:00): follow PLAYBOOK (private notebook necogy/nightly-agent-playbook, also PLAYBOOK.md in GitHub): live quota pacing, public-solution harvesting with 3 gates, ROI ledger, validation-weighted ensembles.
- Also compete on Hugging Face with the same criteria (cash prize + profile).
- New competition entry needs the owner to click "accept rules" on the website: ask them, don't wait idle.

## Priority queue (update every run)
0. Next run (07:46, last before 09:00 reset; full strength + catch-up of missed 00:46): harvest NTL 59916050 (PENDING since 12-15 11:21 UTC, rerun burning GPU), SB 59920204, Santa 59xxxx merge (124456 expected). Then: (a) VQCC: fork goodpjw2008/qcc-past-the-one-norm-kink-lb-33-6390 (and kozykappa 33.63898 kink refine), verify with official verifiers on several seeds (kink = edge-of-tolerance, private-salt risk), submit only if robust (5% line 33.639). (b) NTL: build grouped-CV OOF of the 0.743 pipeline on GPU (19.5 GPU h left, reset 12-19 09:00 JST, use it). (c) Santa: when owner's santa-anneal-s0..s3 finish, merge their outputs with ~/tools santa_merge.py (in GitHub tools/) + public frontier.
1. NTL — wait for 0.743 score (59916050), then improve (public max still 0.743 on 12-15 22:10).
2. SANTA-2026 (new, needs owner Join) — CPU-only, top-10% line 124459 = public best; plan below.
3. VQCC — 33.63890 confirmed, rank 321/4898 inside top 10%; maintenance only (no public notebook above 33.63890 on 12-15 22:10).
4. Smart Buildings — Community comp: NO medals; only prize = top 8 (<=0.00854). Low priority, CPU only.
5. GGA (generalist-gaming-agent, Research $50k, deadline 2027-03-01) — candidate; GPU-heavy; ask owner. 6. PELE — hackathon, not runnable on Kaggle (needs Docker + GitHub + LLM API). Parked; see notes.

## Competitions

### google-verifiable-quantum-circuit-compilation (VQCC)
- Deadline: 2027-01-20 UTC. Prize: $150k (1st 50k ... 6th 5k; single-task prizes 3x$10k; longest-leader 10k).
- Type: FILE submission (zip: invsqrt.kmb/kmx, dqi.kmb/kmx, dfthcsos/angle_k_*.kmb + submission.npz). 5/day. Scoring ~45 min. Higher = better.
- Metric: geometric mean over 3 tasks of cost_ref/cost. Verifiers in competition files `verifiers/`; tests are re-seeded from submission hash + secret salt (private-salt risk: circuits that fail some shots).
- Our best: 33.63890 public (2026-12-15, submission 59916210 COMPLETE, repro of Kaliden V4 quadratic flag). Rank 321/4898 (tied block) = inside top 10% (line 33.63554). Earlier 33.63202.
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
- Our best: 0.453 public (2026-12-13). Rank ~6854/9619.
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
- Our best: 0.01048 public (Penguin Apache-2.0 controller). Earlier 0.41066.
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
- Our best: 124457 public (submission 59922195, 2026-12-15 22:59 JST, made by the owner in another chat: merge of public programs, local referee replay). Top-10% line was 124459.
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

## Hugging Face
- HF token: account schuan, READ-only (cannot submit; owner must give a write token when we enter one).
- Note: the HF competitions org mostly hosts old competitions; active ones are spaces by other orgs. Candidates (name | host | prize | deadline | fit):
- 2026-12-15 scan: White Circle HALO post-training competition ($200-400k) ENDED 12-10 (many writeup spaces). OpenADMET blind challenges (openbind-blind-challenge-1, alchemistry-2027-challenge, phare, cyp): prize unconfirmed, chemistry QSAR, profile value moderate; watch. nvidia/PhysicalAI-AV-OOD-Reasoning-Challenge-2026 and AV-Causal-Scenario-Retrieval: prize unknown, heavy compute. geniac-prize physical-AI (robotics, not feasible). No HF candidate beats Santa/GGA now.

## Pending owner actions
- SANTA: Join https://www.kaggle.com/competitions/santa-2026 (accept rules). Optional: also generalist-gaming-agent.
- PELE: decide whether to pursue (needs GitHub repo, free LLM key, Docker Hub login + production.cloudfront.docker.com).

## Usage (Claude usage guard; see USAGE GUARD in the task prompt)
- Schedule (JST): DEEP 12:47 (<=90 min); WORK every 3 h at 00:46, 03:46, 07:46, 10:46, 15:46, 18:46, 21:46 (<=45 min each, nights included: owner wants the night worked hard, with long multi-hour kernels launched 18:46-03:46). After a missed run (usage lock-out): one careful run, then full strength + catch up all missed work.
- Owner pause until: none
- Missed runs (to catch up; empty = none):
  - 2026-12-16 00:46 WORK (no entry; should have: harvest NTL/SB, quota, Santa CPU kernel build, launch night kernels) -- 03:46 caught up harvest + Santa submit; launches still owed (CPU was full)
- Run starts (last 10, newest first):
  - 2026-12-16 03:46 WORK (careful run after missed 00:46)
  - 2026-12-15 23:33 LIGHT (duplicate firing of 21:46 slot)
  - 2026-12-15 23:30 LIGHT (late 21:46 slot)
  - 2026-12-15 22:03 night deep

## Quota (live from https://www.kaggle.com/api/v1/kernels/quota — refresh every run, see PLAYBOOK §1)
- 2026-12-16 03:50 JST: GPU used 10.51 h of 30 h (NTL rerun likely), TPU 0 of 20 h, reset 2026-12-19 00:00 UTC. CPU: 5 sessions busy (owner's santa-anneal-s0..s3 + wsdm27-dev-eval, all RUNNING) -> no free CPU slot.
- 2026-12-15 23:34 JST: GPU used 6.61 h of 30 h, TPU 0 of 20 h (unchanged).
- 2026-12-15 23:35 JST: GPU used 6.61 h of 30 h, TPU 0 of 20 h, reset 2026-12-19 00:00 UTC.
- 2026-12-15 23:10 JST: GPU used 6.27 h of 30 h (reserved 0) -> 23.7 h left; TPU used 0 of 20 h; weekly reset 2026-12-19 00:00 UTC (09:00 JST Sat).

## Pools (verified public/own solutions per competition; PLAYBOOK §2)
| comp | member (kernel ref @ version) | source/credit | validated score | corr vs pool | in blend? |
|---|---|---|---|---|---|

## Seen notebooks (checked once; PLAYBOOK §2)
| comp | ref @ version | claimed | verdict (accepted / rejected: reason) | date |
|---|---|---|---|---|
| santa | ozertuu/santa-2026-open-frontier-lb-124-456, sefacicek46 hyperwalk + beam-dict 124-456, goodpjw2008 deep-rebuild 124-456, jinusun register-wall-atlas 124-456, dennis6886 public-program-portfolio, boruikang live-intel 124-457 | 124456 | outputs replay-verified, all valid, identical frontier; merged = 124456 | 12-16 |

## ROI ledger (PLAYBOOK §1)
| date | comp | idea | agent min | GPU/TPU h | score delta (validated) | verdict |
|---|---|---|---|---|---|---|

## Lessons
- (one line each: what failed / what worked and why)
- 2026-12-16 Santa: all public 124456 outputs are the same frontier; a public merge gives no edge, only own annealing (owner's santa-anneal kernels) can beat the line. Tool: tools/santa_merge.py (referee replay + per-puzzle min).

## Debug log
| date | comp | submission/kernel | failure class | patch | result |
|---|---|---|---|---|---|

## In flight (kernels pushed but not yet harvested)
| pushed at | comp | kernel ref | version | accel | purpose | expected outputs |
|---|---|---|---|---|---|---|
| 2026-12-16 03:55 | SANTA | submission (file merged.csv) | - | public 7-source merge, replay-verified | 124456 |
| 2026-12-15 22:44 | SB | submission 59920204 (from necogy/sb-round2-v9-repro v1, COMPLETE) | v1 | CPU rerun | V9 H25c policy | public score; expect ~0.0092 |
| 2026-12-15 20:21 | NTL | submission 59916050 (from necogy/ntl-743-repro v1) | v1 | GPU T4 rerun | scoring rerun of 0.743 fork on hidden test (commit v1 COMPLETE) | public score; check `competitions submissions name-that-llm` |

## Infra notes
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
| 2026-12-15 | NTL | submission 59916050 rerun | T4 | ? (up to 9; may count to quota) | pending |
| week of 12-14 | total known | | | ~0.05 + NTL rerun | |

## Run log (newest first)
| date | what ran | outcome | submitted? | public score |
|---|---|---|---|---|
| 2026-12-16 03:46 | WORK (careful, after missed 00:46): NTL+SB still PENDING; LB lines refreshed; Santa public merge 124456 verified + submitted; CPU full (owner kernels); VQCC 33.6390 public found, deferred to verified run | Santa submitted | Santa | pending |
| 2026-12-15 23:33 | LIGHT (no-op): NTL 59916050 + SB 59920204 still PENDING; owner's santa-anneal-s0..s3 kernels seen (owner-run, not ours: do not touch) | nothing due | no | - |
| 2026-12-15 23:30 | LIGHT: NTL/SB still PENDING; quota GPU 6.61/30 h, TPU 0/20; Santa found joined (owner 124457); inspected triwalk dataset, launch deferred to WORK run (helper module missing) | nothing launched | no | - |
| 2026-12-15 22:03 | night: VQCC 33.63890 confirmed (rank 321, top10%); NTL 0.743 still pending; SB V9 fork pushed (CPU); next-project search -> santa-2026 (needs Join), GGA candidate; HF scan: nothing open with prize; GitHub push refused | SB V9 submitted | SB 59920204 | VQCC 33.63890 |
| 2026-12-15 20:18 | short: NTL 0.743 fork submitted (59916050); VQCC 33.63890 repro verified + submitted (59916210) | pending scores | both | - |
| 2026-12-15 | setup (interactive session) | state created; save path tested | no | - |

## Plateau counters
Increment when a night brings no validated improvement; reset on improvement. At 3 (or deadline < 48 h) -> mark plateaued and move effort to the next project.
- VQCC: 0
- NTL: 0
- SB: 0









