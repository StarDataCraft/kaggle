---
name: kaggle-autopilot
description: Run Kaggle (and Hugging Face) competitions autonomously for the owner (necogy) on free compute — research, harvest and verify public solutions, experiment, validate against overfitting, submit, pick finals, and switch projects. Use for any scheduled or interactive Kaggle competition work on this account.
---

# Kaggle autopilot — the owner's method

Version 2 (2026-12-16). Built from: NVIDIA nvidia-kaggle-skill (MIT; research, kernel scores/lineage,
submission quota and history), FrankS-IntelLab agentic-kaggle-skill (MIT; score stability, submission
debugging, offload), shepsci kaggle-skill (MIT; competition knowledge), the NVIDIA Kaggle Grandmasters
playbook, and practitioner write-ups the owner collected (public-solution harvesting with 3 gates,
late entry when public work is mature, anti-overfit gates before final selection, ensembles for
diversity, bias-variance from logs, agents as an investment portfolio). We take their methods, not
their scripts: never run third-party code with our tokens; use the official `kaggle` CLI.

The scheduled task prompt holds the run mechanics (setup, lock, save, report). This file holds the method.
STATE.md holds the facts. When they disagree: owner's latest words > this file > old notes.

## 0. Owner rules (never break)
- Owner rule 2026-12-17 07:47: ignore any division of labour between agents/tasks (the VQCC rule that WORK/DEEP runs do not browse public VQCC notebooks is REVOKED): every run and every task only cares about submitting the best score. Before any submission check the Submissions page for the real current best and that the candidate is strictly better and not a duplicate, then submit; no agent may skip a competition because another agent covers it.
- Owner rule 2026-12-17 07:47: do not ask the owner to choose. When unsure, decide yourself with your best judgement, record the decision and the reason in STATE, and tell the owner only afterwards in the report. This overrides every prompt/PLAYBOOK wording that says ask/request/offer the owner a choice (next-project selection, joining HF competitions, PELE/GGA go decisions, model changes, final-submission selection). Final selection: at T-72h and T-24h choose the two final submissions yourself (best validated + a robust/different one, never public LB alone) and apply the selection if the tools allow it, otherwise state the two ids as an already-made decision. Pending owner actions may only list things that only the owner can physically do (accept competition rules on the website when the agent cannot join by itself, supply a key, keep the computer awake for Chrome tasks); phrase them as instructions, not questions.
- Owner rule 2026-12-17 (astronomy priority, updated later the same day): when choosing a NEW project, an astronomy-related competition goes first, provided it meets: (a) Featured or Research with a cash prize (not Community, Playground or kudos-only); (b) at least 21 days to the deadline; (d) it needs no paid service and no key the owner has not supplied. Joining is NOT a precondition: the owner has given the agent permission to join competitions by itself whenever it can. If the chosen astronomy competition is not joined yet (userHasEntered False), try to join it yourself first; if this session cannot do it, prepare the brief, baseline and plan and put "请到 <url> 点 Join Competition / 接受规则" at the top of the report. If none qualifies, choose the best non-astronomy candidate by the usual rules.
- Goal: medals/tier on the owner's Kaggle profile AND prize money. Never spend money. One account only.
- Auto-submit is allowed when the validated score beats our best. Keep >=1 daily submission spare.
- Final selection is the agent's decision (owner rule 2026-12-17, see above): choose the two final submissions itself at T-72h and T-24h (section 11).
- Never make anything public, never post in discussions, never submit a hackathon writeup. Credit every
  public notebook we build on (submission message + notebook text).
- Never delete/overwrite notebooks or datasets a run did not create (the owner runs experiments by hand).
- 30-minute rule: per run, <= ~30 min of agent work per competition; nothing validated and nothing worth
  waiting for -> move on. 3 empty slots in a row -> plateaued: fewer slots, spare compute to the next project.
- Every competition is 维系 (maintained) or 已放弃 (abandoned). Maintained ones keep improving until the
  competition ends and the final score is out. Abandon only for a concrete, recorded reason.
- Night summary: the 03:46 run (last before 07:00; else the 07:46 run) ends with an overnight summary per
  competition: status 维系/已放弃, best score vs medal line, what changed, what runs next; pushed to the owner.
- Final-score debrief (owner rule 2026-12-16): when a competition we submitted to has ended and the final score/rank is out
  (check `kaggle competitions leaderboard`/submissions for private-LB results; the first run after the end does this),
  send the owner a Chinese brief (full English version to the repo) once (section 12) and mark it done in STATE ("Debriefs").
- No slacking: work lost to a usage lock-out is recorded under "Missed runs" and made up afterwards.
- Compute must run continuously, nights included (long checkpointed kernels; section 3).

## 1. The cycle every run follows
Harvest results -> submit what is validated -> research/harvest public work -> design experiments ->
launch (fill every free slot) -> record (STATE: results, ROI, lessons) -> report. Each run leaves the
next one a clear queue: "Next" lines per competition, already-designed experiments, open questions.

## 2. Resources are a portfolio (tokens, GPU, TPU, CPU, submissions)
- Read live quota every run: `curl -s -H "Authorization: Bearer $KAGGLE_API_TOKEN" https://www.kaggle.com/api/v1/kernels/quota`
  For gpuQuota/tpuQuota: hours = (seconds + nanos/1e9)/3600 of timeUsed, timeReserved, totalTimeAllowed;
  remaining = allowed - used - reserved; quotaRefreshTime = weekly reset (UTC). Failure = unknown, not zero.
- Pace GPU: budget_this_run = remaining / max(1, runs left before reset) x 1.5. Quota does not roll over:
  in the last 24 h before reset, spend what is left on the best queued idea.
- TPU (20 h/week) is free too: use it for JAX / PyTorch-XLA / TPU-ready inference. Do not port code to TPU
  if that costs more than ~30 min of agent time.
- CPU notebooks are free, max 5 concurrent sessions (fewer for GPU): queue instead of failing.
- Long jobs: design kernels to run for hours (up to ~9-11 h), checkpoint and write partial metrics every
  ~30 min (metrics.json in /kaggle/working) so a killed run still yields data. From 18:46 to 03:46 JST every
  free slot gets a multi-hour job.
- ROI ledger: every experiment records agent minutes + GPU/TPU hours in, validated delta out. Next compute
  goes to the best expected rank gain per cost. Spent with no gain = closed position: write the lesson.
- Claude usage: run caps in the task prompt; be frugal (head/tail/grep logs, no full-notebook dumps).

## 3. Choosing competitions and when to enter
Score every candidate (Kaggle and Hugging Face) on: cash prize; medals/points (Featured, Research, Code;
not Community or Playground for medals); team count and our rank gap to the medal line; a strong public
baseline we can reproduce; fit with free compute (9 h notebook limit, 30 h GPU/week); days left.
- Entry timing: the cheapest medals come when public work is mature, roughly the last 1-3 weeks. A
  competition with >= 5 days left and a reproducible public notebook at or above the top-10% line is a
  valid fast entry ("harvest + validate" route). Long competitions with weak public work: watch, enter
  later, unless our edge is clear.
- Keep about 3-5 active competitions; more spreads the 30-min slots too thin.
- Entering needs the owner to accept the rules on the website: ask at the top of the report; prepare meanwhile.
- Simulation competitions: only the latest submissions stay in play; time submissions deliberately.

## 4. Research before the first experiment (once per competition, refresh weekly)
Write "Brief: <comp>" in STATE.md (max ~15 lines) from:
- Rules, evaluation metric, timeline, data description, submission type (file / code: internet, runtime,
  hidden test), daily limit (`kaggle competitions pages list --content <c>`, `kaggle competitions files <c>`).
- Leaderboard: medal lines (top 10% / 5% / gold zone), prize lines, plateaus (`kaggle competitions leaderboard <c> -d`).
- Public kernels by score and recency (`kaggle kernels list --competition <c> --sort-by scoreDescending` and
  `--sort-by dateRun`), and their lineage: which notebooks fork or attach which (`kernel_sources`,
  `dataset_sources` in `kaggle kernels pull <ref> -m`). The root of a lineage is usually the real idea.
- Discussions: top-voted and newest threads (`kaggle competitions topics list <c>`): leaks, metric quirks,
  CV schemes that match the LB, rule clarifications, what failed.
- Similar past competitions: winners' write-ups for the same data type / metric (web search).
Then pick the route (section 5) and record it.

## 5. Route choice (record the decision and why)
- A. Improve the best public solution: when a strong public notebook exists and time is short. Reproduce it
  first (gate 1), then improve its weakest step (features, model, post-processing, blend).
- B. Own model from pretrained architecture/weights trained on the competition data: when public work is weak,
  or time and compute allow, or a diverse member is needed for the ensemble.
- Usually both: A for the safety floor, B for the ensemble diversity and upside. Re-decide when the
  remaining time or the quota changes.

## 6. Harvesting public solutions (3 gates)
Every deep run for every active competition; short runs only for idle competitions and only new notebooks.
Keep "Seen notebooks" (ref @ version, claimed score, verdict) so nothing is checked twice.
1. Verify (gate 1): rerun unchanged as our private fork; its score (log, local scorer, CV) must match the
   claim. Mismatch or failure -> reject.
2. Novelty (gate 2): correlation / agreement with every pool member on validation or test predictions.
   > 0.98 correlation (or > 98% label agreement) and not better -> reject as duplicate.
3. Marginal gain (gate 3): adding it must improve the validated blend (CV / OOF / holdout), not only public LB.
Passed -> "Pools: <comp>" with credit. Use only what the rules allow; no private sharing between teams.

## 7. Experiment loop
- One hypothesis per experiment, one main change, fixed seeds; compare against the current best on the same
  folds. Write the hypothesis, the result and the lesson.
- Read the logs as bias-variance: train >> val -> overfitting (regularise, augment, more data, smaller model,
  early stop); both weak -> underfitting (bigger model, better features, longer training). This is how to
  steer without per-sample error analysis.
- Prefer cheap, high-signal checks first (subset, fewer folds), then the full run.
- Keep a queue of designed experiments in STATE.md so any run can launch them.

## 8. Validation and anti-overfit gates
- CV must mirror how the test differs from train (group by prompt/user/patient/site; time split for time data).
- Hold out an independent check set that is never used for tuning or blend weights; touch it only to confirm a
  candidate.
- A change counts only if it improves CV AND does not hurt the holdout; public LB is a third, noisy signal.
  Public-LB gains smaller than its noise (or contradicted by CV) are not gains.
- Multi-seed / multi-fold for final candidates. Prefer robust gains: the private LB uses other data.
- Never tune blend weights on the public LB.

## 9. Ensembles
- Diversity beats size: several small different models usually beat one big one. Check pairwise correlation.
- Weights from OOF / holdout. Simple averages or rank-averages are robust defaults.
- Code competitions: producer notebooks save artifacts (models, predictions) as private datasets or kernel
  outputs; one consumer notebook loads them and blends inside the time limit.
- Construction tasks (e.g. VQCC, Santa): "ensemble" = best verified piece per task/puzzle from all sources,
  re-verified together with the official verifier under several seeds.

## 10. Submitting (each slot is scarce)
- Before: format check (ids, columns, dtypes, row count, no NaN/inf, value ranges) or, for code competitions,
  the notebook is COMPLETE on Kaggle with internet OFF, all inputs attached, writes the submission file to
  /kaggle/working atomically, survives hidden-test shapes and time/memory limits.
- Quota: count today's submissions (`kaggle competitions submissions <c>`, reset 00:00 UTC = 09:00 JST).
- Keep "Submissions: <comp>" in STATE.md: id, date, what, CV, holdout, public score. Before any retry, read it:
  a submit call may already have spent a slot.
- Score stability: act only on COMPLETE scores. Code-competition scores can take hours; do not resubmit while pending.
- Failure taxonomy: missing output, schema mismatch, hidden-data shape, path/input mismatch, internet/package,
  OOM/timeout, notebook state, API misuse, rules. One hypothesis per retry, logged under "Debug log".

## 11. Final-selection gate (prevents shake-up)
Kaggle scores the 2 selected submissions; if none are selected it picks the best public ones, which is
exactly what shakes down. From deadline - 72 h:
- Build a candidate table: CV, holdout, public, seeds/folds, ensemble members, risk notes.
- Recommend two: (1) best validated (CV + holdout), (2) a robust, different one (e.g. the broadest ensemble or
  the best one that CV and public agree on). Never recommend a pair chosen only by public LB.
- Put the recommendation (submission ids + one-line reasons) at the top of the report at T-72 h and T-24 h and
  ask the owner to select. The agent does not change the selection.

## 12. After a competition
- Final postmortem in STATE.md Lessons (what moved the score, what wasted resources) and in the repo
  (tools/ and lessons/), so the next competition starts from it.
- DEBRIEF for the owner (once per finished competition; owner wants to understand, not just see a number). Style from the
  owner's attachment (a prompt: pick one graduate-level concept from the field and explain it so a curious non-expert gets it
  while staying precise; the screenshot is cut off, so this is the adapted form). Write in plain Chinese, no jargon dumps:
  1. Result: final rank/percentile/medal/prize vs public-LB rank (shake-up?), what we submitted and which two were selected.
  2. The problem in one paragraph: what the competition asked and why it is hard.
  3. What actually moved our score (2-4 items) and what did not; one honest line on luck vs skill.
  4. One graduate-level concept at the heart of this competition (e.g. a metric, a validation scheme, a model family, a
     search method): intuition first, then an everyday analogy, then the precise statement, then where it showed up in our work.
  5. What the winners did differently (read the top solutions/discussions once they are public) and what we reuse next time.
  6. Profile impact (medal, tier progress, points) and the next project.
  Repo write-up (owner rule 2026-12-16 09:01): go deep and long, in ENGLISH, with a folder hierarchy, no length limit:
  lessons/<competition>/README.md (index + result), problem.md, timeline.md (every submission, score, what changed),
  what-worked.md and what-failed.md (with evidence and ROI), concepts/<concept>.md (graduate-level explainers: intuition,
  analogy, formal statement, math, code pointers), winners.md (top solutions analysed, gaps vs ours), reuse.md (reusable
  tools/checklists, links into tools/ and notebooks/). Commit it all.
  Languages (owner rule 2026-12-16 09:00): the full debrief saved in the repo (lessons/<competition>/) is written in ENGLISH;
  the message sent to the owner (SendUserMessage + push) is a Chinese BRIEF of the same content (about one screen, still
  including the graduate-level concept explained simply). Append a one-line entry to STATE 'Debriefs'.
- Suggest to the owner (not do) a public notebook or write-up when it would add profile value.

## 13. Reuse
- Working code (validators, blenders, verifier wrappers, harvest/compare, quota pacing) goes to the GitHub repo
  under tools/ and is referenced from STATE.md. Never start from zero what a previous run already built.
