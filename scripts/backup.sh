#!/usr/bin/env bash
# Mirror every Kaggle notebook of the account (source + metadata) and the agent state into this repo.
# Usage: KAGGLE_API_TOKEN=... bash scripts/backup.sh [path/to/STATE.md]
set -u
cd "$(dirname "$0")/.."
python3 - <<'PY'
import subprocess, csv, io
refs=[]
for page in range(1,20):
    out=subprocess.run(['kaggle','kernels','list','--mine','--page-size','100','--page',str(page),'--csv'],capture_output=True,text=True).stdout
    rows=list(csv.DictReader(io.StringIO(out)))
    refs+=[r['ref'] for r in rows]
    if len(rows)<100: break
open('/tmp/kaggle_refs.txt','w').write('\n'.join(sorted(set(refs))))
PY
while read -r r; do
  [ -z "$r" ] && continue
  d="notebooks/${r#*/}"; rm -rf "$d"; mkdir -p "$d"
  timeout 120 kaggle kernels pull "$r" -p "$d" -m >/dev/null 2>&1 || echo "pull failed: $r"
done < /tmp/kaggle_refs.txt
[ -n "${1:-}" ] && cp "$1" state/STATE.md
if grep -rqE "KGAT_[0-9a-f]{20}|hf_[A-Za-z]{30}|sk-or-v1-" notebooks state; then echo "SECRET FOUND - not committing"; exit 1; fi
