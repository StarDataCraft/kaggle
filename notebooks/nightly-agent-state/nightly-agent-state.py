STATE = r"""


# Nightly Kaggle agent — shared state

Lock: none (setup session, 2026-12-15 16:5x JST, done)

Account: necogy. This file is the memory between nightly runs. Read it all first; update it at the end of every run.
Times: Asia/Tokyo unless marked UTC. Kaggle deadlines are 23:59 UTC (= 08:59 JST next day).

## Standing rules (from the owner)
- Goal: maximise free Kaggle compute every night; improve the active projects; when one plateaus, start the next.
- Project choice: improves the Kaggle profile (medals / tiers) AND has a cash prize.
- Auto-submit is allowed when the validated score is better than our current best. Keep >=1 daily submission spare per competition. Never change the owner's final-submission selection.
- Never spend money. Never create a second account. Credit public notebooks we build on (in description + notebook text).
- Owner rule (2026-12-15): give each competition at most ~30 min of agent work per run; no validated improvement -> move to the next one.
- Runs every 3 h (22:47 deep run + 01/04/07/10/13/16/19:46 short runs). Be economical; idle runs end quietly.
- Also compete on Hugging Face with the same criteria (cash prize + profile).
- New competition entry needs the owner to click "accept rules" on the website: ask them, don't wait idle.

## Priority queue (update every run)
1. VQCC — cheapest medal: we sit just under the top-10% line.
2. Name That LLM — reproduce public ~0.735 to reach the top-10% line, then improve.
3. Smart Buildings — Community comp: NO medals; only prize = top 8 (<=0.00854). Low priority, CPU only.
4. PELE — hackathon, not runnable on Kaggle (needs Docker + GitHub + LLM API). Parked; see notes.

## Competitions

### google-verifiable-quantum-circuit-compilation (VQCC)
- Deadline: 2027-01-20 UTC. Prize: $150k (1st 50k ... 6th 5k; single-task prizes 3x$10k; longest-leader 10k).
- Type: FILE submission (zip: invsqrt.kmb/kmx, dqi.kmb/kmx, dfthcsos/angle_k_*.kmb + submission.npz). 5/day. Scoring ~45 min. Higher = better.
- Metric: geometric mean over 3 tasks of cost_ref/cost. Verifiers in competition files `verifiers/`; tests are re-seeded from submission hash + secret salt (private-salt risk: circuits that fail some shots).
- Our best: 33.63202 public (2026-12-12, reproduction of public baseline crediting ozertuu cache). Rank ~1030/4875.
- LB snapshot 2026-12-15: top 36.40105; rank8 34.857; top1% 33.866; top5% 33.638; top10% 33.6355; top20% 33.632. Huge plateau at ~33.63.
- Public leads: ozertuu/google-quantum-ai-vqcc-33-63565-sota-apex (33.63565 > top-10% line); areebbb/qai-beyond-the-quantum-frontier-33-63554; alexchilton/33-64-lb-which-circuits-survive-private-salt; goodpjw2008/qcc-shorter-chemistry-loaders-lb-33-62285.
- Our notebooks: necogy/qcc-baseline-validation-and-w-sensitivity, necogy/vqcc-why-the-public-frontier-is-stuck, necogy/google-quantum-ai-vqcc-33-63202-sota-apex-*.
- Compute: CPU-heavy (kickmix .so, fuzz verification). GPU not needed.
- Next: (1) reproduce 33.6356x public result, verify all three tasks locally with the official verifiers, submit with credit. (2) Per-task improvement search (task with most headroom first; check top-team per-task scores in discussions). (3) Watch private-salt robustness: run verifiers with several random seeds before submitting.

### name-that-llm (NTL)
- Deadline: 2027-01-13 UTC. Prize: top 10 x $5k. Featured (medals).
- Type: CODE competition — notebook writes submission.parquet; internet OFF; <=9h CPU/GPU; ~4000 hidden test passages. 5/day. Metric: balanced accuracy, 18 classes; test prompts unseen in train (group by prompt_id for CV).
- Our best: 0.453 public (2026-12-13). Rank ~6854/9619.
- LB snapshot 2026-12-15: top 0.842; rank10 0.813; top1% 0.750; top5% 0.737; top10% 0.735; top20% 0.729.
- Public leads: areebbb/0-735-the-model-lineup (0.735); lightningv08/0-730-qwen3-8-27b-pb115-54-feature-glm-vote; ozertuu/0-730-residual-sibling-gating-pb115-hybrid; alexchilton/name-that-llm-0-702-all-public-what-failed (what failed — read it); kirilltym/lora-glm-exact-prompt-matching-in-2-18-sets.
- Our notebooks: necogy/name-that-llm-* (TF-IDF/SVM, expert ensembles, Qwen backbone transfer, grouped CV).
- Compute: GPU (LLM/LoRA features). Watch weekly GPU quota.
- Next: (1) read + reproduce the 0.735 notebook as our own version, submit with credit. (2) Study the "PB115"/public-pool data and GLM features that the 0.73 notebooks share. (3) Improve with ensembling of public approaches; validate with prompt-grouped CV.

### neurips-2026-smart-buildings (SB)
- Deadline: 2027-01-15 UTC. Prize: leaderboard top 8 ($25k total) + paper track (OpenReview, final papers due 2027-01-15). COMMUNITY competition: no medals/points.
- Type: CODE competition — notebook with a Policy class (get_action) run in the simulator on 30 hidden scenarios; internet OFF; <=9h. Lower = better. 5/day.
- Our best: 0.01048 public (Penguin Apache-2.0 controller). Earlier 0.41066.
- LB snapshot 2026-12-15: top 0.00814; rank8 0.00854; top10% 0.00901; top40% 0.00953.
- Starter kit: github.com/smart-buildings-2026/starter-kit (simulator + 30 training scenarios + local scorer) — reachable via GitHub.
- Our notebooks: necogy/smart-buildings-cold-initial-prepared-nov15, necogy/transferpolicy-notebook*.
- Next (only if VQCC/NTL are waiting on runs): find best public controller (Penguin series ~0.009?), tune on local scorer with CPU notebooks.

### physical-engineerings-last-exam (PELE)
- Deadline: 2027-01-05 23:59 UTC. Prize $400k (250/100/50). Hackathon; ONE submission = Kaggle Writeup (<=2000 words, 3 figures) + public GitHub repo (submission.yaml, serve.py, harness.py, LICENSE, artifacts/ from eval/run.py; must pass `kit check` + `kit artifacts`). Stage 1 = writeup rubric; top 100 -> Stage 2 hidden tasks.
- 276 teams. We have not submitted.
- Blockers (owner must act): GitHub repo + access; a free LLM for dev runs (e.g. Gemini API free tier key); Docker Hub login (anonymous pulls get 429) and domain production.cloudfront.docker.com allowed. Workspace dockerd does start (sudo ok).
- Not part of the nightly Kaggle loop until the owner unblocks it. Never submit the writeup without the owner.

## Hugging Face
- HF token: account schuan, READ-only (cannot submit; owner must give a write token when we enter one).
- Note: the HF competitions org mostly hosts old competitions; active ones are spaces by other orgs. Candidates (name | host | prize | deadline | fit):

## Pending owner actions
- Allow www.googleapis.com (file uploads: VQCC zip, dataset create).
- Connect GitHub to Claude + create a private backup repo (then back up notebooks + this state each night).
- PELE: decide whether to pursue (needs GitHub repo, free LLM key, Docker Hub login + production.cloudfront.docker.com).

## In flight (kernels pushed but not yet harvested)
| pushed at | comp | kernel ref | version | accel | purpose | expected outputs |
|---|---|---|---|---|---|---|

## Infra notes
- This state lives in the private notebook necogy/nightly-agent-state (state.py holds this markdown in a raw triple-quoted string named STATE; never put three double-quotes in this file). Dataset uploads fail: www.googleapis.com is not allowed in the agent network; notebook push/pull/output work.
- If www.googleapis.com is later allowed, file submissions (VQCC zip) can go straight from the workspace; otherwise submit from a notebook's output file with `kaggle competitions submit <comp> -k necogy/<kernel> -v <N> -f <file> -m ...` and record whether that works.

## GPU / quota ledger
Kaggle free GPU ~30 h/week (resets weekly). Record each night's GPU hours here.
| date | comp | kernel | accel | hours | result |
|---|---|---|---|---|---|

## Run log (newest first)
| date | what ran | outcome | submitted? | public score |
|---|---|---|---|---|
| 2026-12-15 | setup (interactive session) | state created; save path tested | no | - |

## Plateau counters
Increment when a night brings no validated improvement; reset on improvement. At 3 (or deadline < 48 h) -> mark plateaued and move effort to the next project.
- VQCC: 0
- NTL: 0
- SB: 0



"""
print(STATE)
