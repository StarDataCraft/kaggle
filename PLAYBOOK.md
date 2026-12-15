# Agent playbook (read every run, after STATE.md)

How we turn free compute into rank. Sources: the owner's notes (2026-12-15), the MIT-licensed
FrankS-IntelLab/agentic-kaggle-skill, and public write-ups on agent-run Kaggle (public-solution
harvesting, ensemble diversity, treating tokens/GPU as an investment portfolio).

## 1. Resources are a portfolio
- Live quota, every run (never guess, never hard-code):
  `curl -s -H "Authorization: Bearer $KAGGLE_API_TOKEN" https://www.kaggle.com/api/v1/kernels/quota`
  For gpuQuota and tpuQuota: hours = (seconds + nanos/1e9)/3600 for timeUsed, timeReserved, totalTimeAllowed;
  remaining = allowed - used - reserved. quotaRefreshTime is the weekly reset (UTC).
  A failed request means "unknown", never "exhausted".
- Pace: GPU budget for this run = remaining_gpu_h / max(1, runs left before reset) x 1.5 (front-load a little;
  quota does not roll over). Unused quota at reset is wasted: in the last 24 h before reset, spend it on the
  highest-ROI queued idea.
- TPU (20 h/week, unused so far) is free too: use it for jobs that run on TPU (JAX/PyTorch-XLA, LLM inference
  with TPU-ready code). Do not port code to TPU if that costs more than ~30 min of agent time.
- CPU notebooks are free and parallel: keep searches/tuning there.
- Keep compute running continuously (owner, 2026-12-15): the Claude runs are short check-ins; the real work is Kaggle
  kernels that run for hours on Kaggle's servers. Design experiments as long, checkpointed jobs (several hours,
  up to ~9-11 h, writing partial metrics/results every ~30 min so a killed run still yields data) rather than many
  short ones. Before the night (18:46 WORK run and the 21:46 run), every idle slot must get a multi-hour job, so
  CPU/GPU/TPU work straight through until the 07:46 run. Night LIGHT runs only harvest, submit and relaunch.
- ROI ledger: for every experiment record agent minutes + GPU/TPU hours in, validated score delta out.
  Next compute goes to the competition/idea with the best (expected rank gain) / (cost). An idea that spent
  resources with no gain is a closed position: write the lesson, do not retry it unchanged.

## 2. Harvest public solutions (cheapest gains; it is how most top-10% agent runs got there)
Every NIGHT run, and in SHORT runs when a competition is idle:
1. Scan: `kaggle kernels list --competition <c> --sort-by scoreDescending --page-size 30` and
   `--sort-by dateRun`; plus `kaggle competitions topics <c>` (new tricks, leaks, bugs, rule clarifications).
   Keep a "Seen notebooks" list in STATE.md (ref + version + claimed score) so each one is checked once.
2. Verify the claim (gate 1): rerun it unchanged as our private fork; its score (local scorer / CV / its own
   log, or its public LB after one submission if cheap) must match the claim. Mismatch or failure -> reject.
3. Measure novelty (gate 2): compare its predictions with every member of our pool (Pearson/Spearman for
   scores, agreement rate for labels, on validation or on the test predictions). Correlation > 0.98 /
   agreement > 98% with an existing member and not better -> reject as duplicate.
4. Marginal gain (gate 3): adding it to the best current blend must improve validation (CV/OOF/local
   scorer), not just public LB. No gain -> keep in the pool list but out of the blend.
5. Passed all three -> add to the model pool (STATE.md "Pool: <comp>"), credit the author in the notebook and
   the submission message.
Rules: only use public notebooks/data the competition rules allow; never private sharing between teams.

## 3. Ensembles
- Diversity beats count: different model families/features/seeds. Check pairwise correlation first.
- Weights from validation (OOF / grouped CV / local scorer), never tuned on the public LB.
- Code competitions: the final consumer notebook loads the pool members' artifacts (private datasets or
  kernel outputs) and blends inside the 9 h limit; save each member's test predictions to reuse.
- VQCC-type (construct a best artifact per task): "ensemble" = take the best verified piece per task/sub-task
  from all sources, re-verify the combined zip with the official verifiers across several seeds.

## 4. Trust scores carefully
- Wait for the score to be final (status COMPLETE) before acting; a PENDING code-competition score can take hours.
- A public-LB jump that CV does not support is a validation question, not a win. Do not burn submissions
  probing the LB.
- Private LB risk: prefer robust gains (multi-seed, multi-fold, verifier with several seeds).

## 5. Before spending a submission (each one is scarce)
- Classic file: row count and IDs match the sample, columns/dtypes right, no NaN/inf, value ranges valid.
- Code competition: notebook COMPLETE on Kaggle with internet OFF, all inputs attached as datasets or kernel
  outputs, writes the submission file atomically to /kaggle/working, handles hidden-test shapes
  (empty/odd inputs), fits time/memory.
- Failure taxonomy if scoring errors: missing output, schema mismatch, hidden-data shape, path/input mismatch,
  internet/package, resource (OOM/timeout), notebook state, competition-API misuse, rules. One hypothesis per
  retry; log it under "Debug log" in STATE.md.

## 6. Make every run reusable
- Code that worked (submission validators, blenders, verifier wrappers, harvest/compare scripts) goes into the
  GitHub repo under tools/ and is referenced from STATE.md, so the next run starts from it.
- Lessons (what failed and why) go into STATE.md "Lessons", one line each.
