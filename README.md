# Kaggle workbench (necogy)

Private backup of the Kaggle work run by Claude's scheduled tasks.

- `notebooks/` — source + `kernel-metadata.json` of every notebook on the Kaggle account `necogy`, mirrored by `scripts/backup.sh` (restore one with `kaggle kernels push -p notebooks/<slug>`).
- `state/STATE.md` — the agent's memory: priorities, best scores, experiments in flight, GPU ledger, run log. The live copy is the private notebook `necogy/nightly-agent-state`; this is a mirror.
- No competition data, outputs or credentials are committed.
