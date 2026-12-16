import sys
p=sys.argv[1]; s=open(p).read()
def ins_before(marker, text):
    global s
    if marker in s: s=s.replace(marker, text+marker, 1)
    else: s+= "\n"+text
def ins_after(marker, text):
    global s
    if marker in s: s=s.replace(marker, marker+text, 1)
    else: s+= "\n"+text
TAG="[gap-fill 12-16 17:40]"
if TAG in s: print('already merged'); sys.exit()
# 1. Briefs
ins_before("## Hugging Face\n", f"""## Brief: google-verifiable-quantum-circuit-compilation (VQCC) {TAG}
- File comp, 3 tasks (invsqrt, DQI, FeMoCo chemistry), geometric mean of cost_ref/cost, verifiers re-seeded from submission hash + secret salt (private-salt risk). Deadline 2027-01-20.
- Lines 12-16: 5% 33.63932, 10% 33.6389; us 33.63898 (5.4%). Huge plateau at 33.63x; top 36.40 = undisclosed research.
- PRIZE RULE (host, topic 768065): cash prizes need an Apache-2.0 generator that programmatically emits every submitted .kmx/.kmb; reusing public pre-compiled files is allowed for leaderboard/medals but NOT for prizes. => our VQCC entries (public archives) are medal-only; VQCC stays MEDAL track, no prize claim.
- Route A only (re-track public frontier cheaply, salt-audit before submitting); owner 12-15: no original research unless a real path appears.
## Brief: santa-2026 {TAG}
- File comp, 1000 puzzles, program length on 48 registers (lower better); deadline 2027-01-28; Featured $50k, medals.
- Lines 12-16: 5% 124426, 10% 124446 (= us, tied block straddles the line), top 119800 (private lineages). Public frontier = one shared file (all public notebooks identical).
- Route: A (public merge, replay-verified) + own long anneal from alternative lineages (tools/santa_longanneal.py); topic 766739 'engines dry up on the polished frontier' agrees short runs are useless. Teams of top-500 recruit openly (topics 768098, 768116) - merging teams is an owner decision, never ours.
## Brief: neurips-2026-smart-buildings (SB) {TAG}
- Code comp, Policy.get_action in simulator, 30 hidden scenarios, lower better; deadline 2027-01-15; COMMUNITY (no medals), prize top 8 only (<=0.00854). Paper track separate.
- Us 0.00927 (21.8%); prize line far. Open questions in topics 768155 (occupancy in hidden scenarios), 767300 (ASHP billing cap 'free heat' bug: hosts may patch the simulator -> re-check our policy after any fix), 768428 (LB shows latest vs best).
- Route: A only when CPU is idle; lowest priority.

""")
# 2. Pools rows
ins_after("| comp | member (kernel ref @ version) | source/credit | validated score | corr vs pool | in blend? |\n|---|---|---|---|---|---|\n",
"""| ntl | necogy/ntl-743-repro v1 | lightningv08 chain | public 0.743 (59916050) | - | base (submitted) |
| ntl | necogy/ntl-744-repro v1 | aikhmelnytskyy (+cl6 LoRA) | 59947570 pending | - | base candidate |
| vqcc | owner submission 59941991 (kozykappa 33.63898 repro) | kozykappa, Apache-2.0 | public 33.63898 | - | current best |
| vqcc | goodpjw2008 past-the-one-norm-kink archive | goodpjw2008 | 3-salt PASS, public 33.63898 | same circuits as best | final-selection candidate |
| santa | merged.csv 124446 (11 public notebooks + owner anneal) | boruikang, goodpjw2008, ... | replay-verified 124446 | identical frontier | current best (59947610) |
| sb | necogy/sb-round2-v9-repro v1 | vitorhugobarbedo V9 | public 0.00927 | - | current best |
""")
# 3. Debug log rows
ins_after("| date | comp | submission/kernel | failure class | patch | result |\n|---|---|---|---|---|---|\n",
"""| 12-16 12:50 | NTL | ntl-qwen-layerprobe v1 | notebook state: HF from_pretrained in 2 threads -> meta tensor copy error | load models sequentially with device_map={'':dev} | v2 COMPLETE |
| 12-16 13:21 | NTL | ntl-pool-lora-reader v1 | package: peft vs torchao 0.10 ImportError in get_peft_model | patch is_torchao_available -> False | v2 COMPLETE (3.5 h) |
""")
# 4. NTL results + lessons
ins_after("   OPEN PROBLEM for step 4:", "")
s=s.replace("   OPEN PROBLEM for step 4:", f"""   STEP 2 v2 DONE 12-16 ~17:00 {TAG} (necogy/ntl-pool-lora-reader v2, ~3.6 GPU-h): LoRA seq-cls readers. q17 Qwen3-1.7B (pool 3000/label, maxlen 256): pool-only on ALL real train 0.534 raw / 0.692 hung (holdout 0.651 hung); +120 real prompts -> HOLDOUT 0.531 / 0.698 hung. q4 Qwen3-4B (1300/label): pool-only 0.489 / 0.643; +real -> HOLDOUT 0.517 / 0.696. => fine-tuned 1.7B beats frozen 4B probe (holdout 0.698 vs 0.672); more pool data matters more than model size. Next: v3 (queued) = 1.7B 4000/label maxlen 384 + 4B 2500/label; then ensemble probe+readers on the holdout.
   WARNING (topic 768433, HALX2158): own LoRA members that improved OOF all LOWERED the public LB on 0.683-0.730 public bases (17 subs); OOF agreed only on removals. => for step 4 do not trust OOF for ADDING members to the public pipeline; plan a small number of LB probes (1/day, keep spare) and prefer route (i) own end-to-end pipeline validated on CV+holdout.
   OPEN PROBLEM for step 4:""",1)
ins_after("- (one line each: what failed / what worked and why)\n", f"""- 2026-12-16 NTL {TAG}: LoRA fine-tune of Qwen3-1.7B on 54k pool passages (1 epoch, 3.2 h T4) + 2 epochs on real -> holdout 0.698 with Hungarian; 4B with 23k passages 0.696: data volume > model size at this budget.
- 2026-12-16 VQCC {TAG}: host rule (topic 768065) - public .kmx/.kmb reuse counts for medals only, not prizes.
- 2026-12-16 process {TAG}: the deep-run checklist missed the DISCUSSION scan, briefs for VQCC/Santa/SB, Pools and Debug log tables; the owner asked for gap-filling. Every deep run must tick: notebooks AND discussions per comp, Brief per comp, Pools, Debug log.
""")
# 5. Seen notebooks
ins_after("| comp | ref @ version | claimed | verdict (accepted / rejected: reason) | date |\n|---|---|---|---|---|\n",
"""| vqcc | varianceofx/vqcc-positive-spectrum-refit, dennis6886/qcc-verified-circuit-refit-lab, jinusun/vqcc-lb-33-63898-slack-step-kink-audit | <= 33.63898 | rejected: no claim above our 33.63898 | 12-16 17:40 |
| ntl | discussions 768433 (own LoRA members hurt LB), 766210 (CV-LB gap 0.02-0.08 typical; family grouping cause), 768555 (stylometry: claude/glm share punctuation profile; fable recall 0.09) | - | read; lessons recorded | 12-16 17:40 |
""")
# 6. GPU queue + in flight
s=s.replace("1. [RUNNING since 17:35] necogy/ntl-qwen8b-layerprobe", "1. [STOPPED 18:12: deleted by the gap-fill session to free the GPU slot for ntl-own-ensemble; re-push after own-ensemble finishes if quota allows; code in repo tools/queued/ntl-qwen8b-layerprobe/] necogy/ntl-qwen8b-layerprobe",1)
s=s.replace("0. (first) necogy/ntl-own-ensemble (see priority 0a).","0. [PUSHED 12-16 18:12 by the gap-fill session, v1 running; harvest it, do NOT push again] necogy/ntl-own-ensemble (see priority 0a).",1)
ins_after("## GPU queue (push in order whenever a GPU slot is free; owner rule: spend all quota before 12-19 09:00 JST)\n",
f"""- 17:40 quota {TAG}: used 22.31 of 30 h (7.7 left), owner's notebookda5dcb1d56 holds one slot; ntl-own-ensemble (~10 min) the other from 18:12; then re-push 8B probe (~4 h) to use the rest. Next job after the 12-19 09:00 JST reset: necogy/ntl-pool-lora-reader-v3 (ready in ~/gh/kaggle/tools/queued/ntl-pool-lora-reader-v3/: 1.7B 4000/label maxlen 384 + 4B 2500/label, ~7 h).
""")
ins_after("|---|---|---|---|---|---|---|\n| 2026-12-16 13:", "")
s=s.replace("## In flight (kernels pushed but not yet harvested)\n| pushed at | comp | kernel ref | version | accel | purpose | expected outputs |\n|---|---|---|---|---|---|---|\n",
f"""## In flight (kernels pushed but not yet harvested)
| pushed at | comp | kernel ref | version | accel | purpose | expected outputs |
|---|---|---|---|---|---|---|
| 2026-12-16 18:12 | NTL | necogy/ntl-own-ensemble {TAG} | v1 | T4 (~10 min) | own 3-member ensemble + own grouping inference (built by the 17:34 run) | submission.parquet + log HOLDOUT ~0.7685 -> then submit |
""",1)
# remove reader row from in flight if still there (harvested)
import re
s=re.sub(r"\| 2026-12-16 17:35 \| NTL \| necogy/ntl-qwen8b-layerprobe[^\n]*\n","",s)
s=re.sub(r"\| 2026-12-16 13:(21|33) \| NTL \| necogy/ntl-pool-lora-reader \|[^\n]*\n","",s)
ins_after("| date | comp | idea | agent min | GPU/TPU h | score delta (validated) | verdict |\n|---|---|---|---|---|---|---|\n",
"| 12-16 | NTL | step 2 LoRA readers v2 (q17 + q4, pool-trained) | 20 | ~3.6 | holdout 0.672 -> 0.698 hung (+0.026 vs probe) | open: scale data (v3) |\n")
ins_after("## Run log (newest first)\n| date | what ran | outcome | submitted? | public score |\n|---|---|---|---|---|\n",
"| 2026-12-16 17:40 | GAP-FILL (owner asked, live session): discussion scan 4 comps, VQCC prize rule, briefs VQCC/Santa/SB, Pools + Debug log filled, 8B probe pushed 17:36 then deleted 18:12 to free the slot for ntl-own-ensemble (pushed 18:12), reader v3 queued for after reset | infra + knowledge | no | - |\n")
open(p,'w').write(s); print('merged')
