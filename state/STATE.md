







# Nightly Kaggle agent — shared state

Lock: 2026-12-15 23:30 JST done (LIGHT, ended 23:40)

Account: necogy. This file is the memory between nightly runs. Read it all first; update it at the end of every run.
Times: Asia/Tokyo unless marked UTC. Kaggle deadlines are 23:59 UTC (= 08:59 JST next day).

## Standing rules (from the owner)
- Goal: maximise free Kaggle compute every night; improve the active projects; when one plateaus, start the next.
- Project choice: improves the Kaggle profile (medals / tiers) AND has a cash prize.
- Auto-submit is allowed when the validated score is better than our current best. Keep >=1 daily submission spare per competition. Never change the owner's final-submission selection.
- Never spend money. Never create a second account. Credit public notebooks we build on (in description + notebook text).
- Owner rule (2026-12-15): give each competition at most ~30 min of agent work per run; no validated improvement -> move to the next one.
- Owner rule (2026-12-15 22:51): split effort HALF/HALF. (a) Medal track: start from the best public solution, BUT every submission must also carry at least one idea of our own (a validated change: own search/tuning/robustness step, own ensemble member, etc.); a plain copy is only allowed as a short-lived baseline. Write what our own idea was in the submission message and in STATE. (b) Prize track: one competition gets original research aimed at the prize places; public code is only the starting point.
- Track assignment (agent decision 2026-12-15 22:55): PRIZE track = NTL (public 0.743 vs top 0.842: big undisclosed gap; deadline 2027-01-13; we have prompt-grouped CV infra; logs of our kernels are readable via `kaggle kernels output <ref> --file-pattern '.*\.log'`, so print metrics to stdout). GGA is the second prize-track candidate after NTL. MEDAL track = VQCC (own idea: multi-seed private-salt robustness check of inverse, then per-task micro-search), Santa (own idea: our own CPU annealing/merge on top of the public frontier), SB (prize only, no medals).
- Runs (from 2026-12-16): DEEP 12:47, WORK 07:46/10:46/15:46/18:46, LIGHT 21:46/00:46/03:46 JST (see Usage). Owner wants daytime work without hitting Claude usage limits.
- Owner rule (2026-12-15 23:00): follow PLAYBOOK (private notebook necogy/nightly-agent-playbook, also PLAYBOOK.md in GitHub): live quota pacing, public-solution harvesting with 3 gates, ROI ledger, validation-weighted ensembles.
- Also compete on Hugging Face with the same criteria (cash prize + profile).
- New competition entry needs the owner to click "accept rules" on the website: ask them, don't wait idle.

## Priority queue (update every run)
0. Next run: harvest NTL 59916050 + SB 59920204 (both still PENDING at 23:35). SANTA is JOINED (owner submitted 124457 by hand 12-15 22:59 JST): at the 07:46 WORK run build the CPU triwalk kernels (see Santa 'Build notes').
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
- Schedule (JST): DEEP 12:47 (<=90 min); WORK 07:46, 10:46, 15:46, 18:46 (<=45 min); LIGHT 21:46, 00:46, 03:46 Mon night-Sat morning (<=15 min; WORK on weekend nights).
- Owner pause until: none
- Backoff until: none
- Run starts (last 10, newest first):
  - 2026-12-15 23:33 verification (manual, not a slot)
  - 2026-12-15 23:30 LIGHT (late 21:46 slot)
  - 2026-12-15 22:03 night deep

## Quota (live from https://www.kaggle.com/api/v1/kernels/quota — refresh every run, see PLAYBOOK §1)
- 2026-12-15 23:35 JST: GPU used 6.61 h of 30 h, TPU 0 of 20 h, reset 2026-12-19 00:00 UTC.
- 2026-12-15 23:10 JST: GPU used 6.27 h of 30 h (reserved 0) -> 23.7 h left; TPU used 0 of 20 h; weekly reset 2026-12-19 00:00 UTC (09:00 JST Sat).

## Pools (verified public/own solutions per competition; PLAYBOOK §2)
| comp | member (kernel ref @ version) | source/credit | validated score | corr vs pool | in blend? |
|---|---|---|---|---|---|

## Seen notebooks (checked once; PLAYBOOK §2)
| comp | ref @ version | claimed | verdict (accepted / rejected: reason) | date |
|---|---|---|---|---|

## ROI ledger (PLAYBOOK §1)
| date | comp | idea | agent min | GPU/TPU h | score delta (validated) | verdict |
|---|---|---|---|---|---|---|

## Lessons
- (one line each: what failed / what worked and why)

## Debug log
| date | comp | submission/kernel | failure class | patch | result |
|---|---|---|---|---|---|

## In flight (kernels pushed but not yet harvested)
| pushed at | comp | kernel ref | version | accel | purpose | expected outputs |
|---|---|---|---|---|---|---|
| 2026-12-15 22:44 | SB | submission 59920204 (from necogy/sb-round2-v9-repro v1, COMPLETE) | v1 | CPU rerun | V9 H25c policy | public score; expect ~0.0092 |
| 2026-12-15 20:21 | NTL | submission 59916050 (from necogy/ntl-743-repro v1) | v1 | GPU T4 rerun | scoring rerun of 0.743 fork on hidden test (commit v1 COMPLETE) | public score; check `competitions submissions name-that-llm` |

## Infra notes
- 2026-12-15 23:33 verification run (owner, manual fire): (1) memory dataset download OK and save OK (re-downloaded copy identical to the saved STATE); (2) quota endpoint OK (GPU 6.61/30 h, TPU 0/20 h); (3) GitHub: no add_repo tool in this session; the working directory /home/claude/kaggle is already a clone of StarDataCraft/kaggle (main). Push OK (a35a561..60759e3 main), so scheduled-task pushes now work from this clone; earlier 'push refused 403' note is obsolete.
- This state lives in the private notebook necogy/nightly-agent-state (state.py holds this markdown in a raw triple-quoted string named STATE; never put three double-quotes in this file). www.googleapis.com was allowed on 2026-12-15 (dataset uploads and VQCC zip uploads should now work); notebook push/pull/output work.
- 2026-12-15: `kaggle kernels output` for OTHER users' kernels fails: www.kaggleusercontent.com blocked by the agent proxy (403). Reproduce public results by forking into our own private notebook instead.
- 2026-12-15 22:30 night run: no add_repo tool; plain git clone of StarDataCraft/kaggle works (read), push refused 403 by git proxy (repo not authorized for this scheduled task). backup.sh ran fine locally.
- 2026-12-15: `kaggle kernels output` fails for OUR OWN kernels too (kaggleusercontent.com 403). Submit code comps by -k/-v/-f without downloading; for metrics, print them to the log is also not readable -> rely on submissions/LB, or put metrics in the kernel title/version note is not possible: consider pushing results as a private dataset from inside the kernel (needs internet ON, not allowed for submission kernels).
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
| 2026-12-15 23:33 | VERIFICATION (owner manual fire, not a schedule slot): memory save/download OK, quota OK, GitHub push OK; NTL/SB still PENDING | nothing launched | no | - |
| 2026-12-15 23:30 | LIGHT: NTL/SB still PENDING; quota GPU 6.61/30 h, TPU 0/20; Santa found joined (owner 124457); inspected triwalk dataset, launch deferred to WORK run (helper module missing) | nothing launched | no | - |
| 2026-12-15 22:03 | night: VQCC 33.63890 confirmed (rank 321, top10%); NTL 0.743 still pending; SB V9 fork pushed (CPU); next-project search -> santa-2026 (needs Join), GGA candidate; HF scan: nothing open with prize; GitHub push refused | SB V9 submitted | SB 59920204 | VQCC 33.63890 |
| 2026-12-15 20:18 | short: NTL 0.743 fork submitted (59916050); VQCC 33.63890 repro verified + submitted (59916210) | pending scores | both | - |
| 2026-12-15 | setup (interactive session) | state created; save path tested | no | - |

## Plateau counters
Increment when a night brings no validated improvement; reset on improvement. At 3 (or deadline < 48 h) -> mark plateaued and move effort to the next project.
- VQCC: 0
- NTL: 0
- SB: 0









