# PELE: brief and writeup outline (2026-12-17, from the competition pages and ple-bench.com guide + agents pages)

Deadline 2027-01-05 23:59 UTC. Stage 1: writeup (<=2000 words, 3 figures) + repo; top 100 advance.
Stage 2: 56 hidden tasks x 3 runs, organiser-paid sponsored model; prizes = top 3 mean score among
systems on the score/cost Pareto frontier, mean >= 0.138. Prize only, no medals.

Repo root: submission.yaml (one of 11 google-cloud/* models), serve.py, harness.py, LICENSE (Apache-2.0),
artifacts/ (from `uv run python eval/run.py`), passes `kit check` and `kit artifacts`.
Stage 2 limits per task: 2 CPU, 4 GB, 6 h, no web search; open deliverables judged by an LLM.

## Route
Start from the official submission template; add our own, ablatable pieces:
- A0 template unchanged (baseline score + cost).
- A1 deliverable contract: parse required output paths/formats from the instruction, check before `done`.
- A2 independent verification pass (recompute numbers, units, code-table clauses) in a fresh context.
- A3 engineering tool kit preinstalled (PDF, DXF, IFC, xlsx readers) with short how-to notes.
- A4 context control: file inventory + notes file, so long tasks do not lose earlier findings.
Run ablations first on the automated-check dev tasks (no judge cost).

## Writeup outline (rubric points)
0. Headline finding + cover image.
1. Insight and failure analysis (25): failure taxonomy over 29 dev tasks (figure 3), ablations A0-A4, dead ends.
2. Engineering reasoning (25): one task, agent trajectory against an engineer's workflow.
3. Cross-model (15): table, at least two models.
4. Efficiency (20): score against tokens/runtime (figure 2), plateau.
5. Clarity (15): architecture diagram (figure 1), plain language.

## Blockers
- generativelanguage.googleapis.com is refused by the scheduled session's network settings (checked 12-17 03:55),
  so Gemini dev runs cannot start here. Docker and uv exist here (2 cores, 8 GB); Kaggle notebooks have no Docker.
- A scheduled run is <= 45/90 min, so full dev sweeps need a longer venue (owner's computer or CI) or small batches.
- Free-tier quota may not cover 29 long tasks x 2 models x ablations: measure tokens on 2 tasks first.

## Kit guide notes (ple-bench.com/competition/guide and /agents, read 2026-12-17 07:35)
- submission.yaml: name, model_api, install (optional), serve, env (optional); unknown keys rejected.
- `uv tool install harbor==0.20.0 --with websockets`; `uv run python eval/run.py ../my-harness` (`--tasks <id>`, `--regrade`, `--artifacts`).
- `kit check` needs a local Docker daemon. A missing task folder in artifacts/ scores 0 for that task.
- The guide does not allow own API keys (local test goes through kit/model_proxy with your own Vertex AI project);
  the Kaggle Evaluation page allows a personal key or self-hosted model for dev artifacts. Unresolved: check the kit repo.
