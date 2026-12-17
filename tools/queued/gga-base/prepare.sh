#!/bin/bash
# Build our private baseline fork of the public GGA agent (credit: ozertuu/gga-agent-0-429 and the authors it cites).
# Usage: KAGGLE_API_TOKEN=... bash prepare.sh <outdir>; then: kaggle kernels push -p <outdir>
set -e
OUT=${1:?outdir}; mkdir -p "$OUT"
kaggle kernels pull ozertuu/gga-agent-0-429 -p "$OUT" -m
python3 -I - "$OUT" <<'PY'
import json, sys, os
out = sys.argv[1]
mp = os.path.join(out, 'kernel-metadata.json'); m = json.load(open(mp))
nbp = os.path.join(out, m['code_file']); nb = json.load(open(nbp))
credit = 'Private baseline fork (necogy) of ozertuu/gga-agent-0-429, unchanged code. All credit to Ertugrul Ozer and the authors credited below.'
nb['cells'].insert(0, {'cell_type': 'markdown', 'metadata': {}, 'source': [credit]})
json.dump(nb, open(nbp, 'w'))
m.pop('id_no', None)
m.update({'id': 'necogy/gga-base-0429', 'title': 'gga-base-0429', 'is_private': True, 'enable_internet': False})
json.dump(m, open(mp, 'w'), indent=1)
PY
cat "$OUT/kernel-metadata.json"
