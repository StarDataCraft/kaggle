# Santa 2026 - sharded triwalk annealing on the merged public frontier (necogy, private)
# Our own part: per-puzzle merge of every attached public source with an exact referee, then
# multi-seed triwalk annealing on one shard of the puzzles with a time budget weighted by program
# length, keeping only referee-verified shorter programs.
# Credits: triwalk.cpp and the program bank by goodpjw2008 (dataset santa-2026-dag-lns-programs,
# Apache-2.0) and every author credited there (Atakan Aldemir, Wang Jakie, leoprovorov, alexchilton,
# boruikang, avazaku, hanifnoerrofiq, jindata, ozertuu, dennis6886, omralinovtllama, eldlabl0).
import csv, json, os, re, sys, time, random, subprocess, hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

T0 = time.time()
SHARD = int(os.environ.get("SHARD", "0"))
NSHARD = int(os.environ.get("NSHARD", "40"))
BUDGET = float(os.environ.get("BUDGET_H", "0.05")) * 3600  # total wall seconds for annealing
csv.field_size_limit(10**9)
INPUT = Path("/kaggle/input"); WORK = Path("/kaggle/working")

def find(name):
    hits = sorted(INPUT.rglob(name)); assert hits, name; return hits[0]

def load_puzzles(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return {r["id"]: (json.loads(r["starting_values"]), json.loads(r["targets"]), int(r["value_limit"]), int(r["registers"]))
                for r in csv.DictReader(f)}

def read_sub(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        rd = csv.reader(f); h = next(rd)
        if h != ["id", "program"]: raise ValueError("header")
        return {pid: json.loads(prog) for pid, prog in rd}

def replay(p, prog):
    starts, targets, L, R = p
    if len(prog) > 4096: raise ValueError("long")
    regs = list(starts) + [None] * (R - len(starts)); need = set(targets) - set(starts)
    for ins in prog:
        if not (isinstance(ins, list) and len(ins) == 4): raise ValueError("malformed")
        op, i, j, d = ins
        for r in (i, j, d):
            if type(r) is not int or not 0 <= r < R: raise ValueError("reg")
        a, b = regs[i], regs[j]
        if a is None or b is None: raise ValueError("empty")
        if op == "+": v = a + b
        elif op == "-": v = a - b
        elif op == "*": v = a * b
        elif op == "/":
            if a % b: raise ValueError("inexact")
            v = a // b
        else: raise ValueError("op")
        if not 1 <= v <= L: raise ValueError("range")
        regs[d] = v; need.discard(v)
    if need: raise ValueError("targets")
    return len(prog)

PUZ = load_puzzles(find("puzzles.csv"))
DS = find("triwalk.cpp").parent

# 1. merge every attached id,program csv
BEST, WHO = {}, {}
for path in sorted(INPUT.rglob("*.csv")):
    if path.name in ("puzzles.csv", "practice_puzzles.csv", "sample_submission.csv", "families.csv"): continue
    try: S = read_sub(path)
    except Exception: continue
    for pid, p in PUZ.items():
        if pid not in S: continue
        try: n = replay(p, S[pid])
        except Exception: continue
        if pid not in BEST or n < len(BEST[pid]): BEST[pid], WHO[pid] = S[pid], str(path.relative_to(INPUT))
assert len(BEST) == len(PUZ), len(BEST)
MERGED = sum(len(v) for v in BEST.values())
print(f"MERGED_TOTAL {MERGED}", flush=True)

# 2. compile triwalk
EXE = "/tmp/triwalk"
r = subprocess.run(["g++", "-O3", "-march=native", "-std=c++20", "-o", EXE, str(DS / "triwalk.cpp")], capture_output=True, text=True)
assert r.returncode == 0, r.stderr[-2000:]

def anneal(pid, prog, secs, seed, opts):
    starts, targets, L, R = PUZ[pid]
    text = " ".join(map(str, ["P", pid, len(starts), *starts, len(targets), *targets, L, R, len(prog)])) + "\n"
    text += "".join("%s %d %d %d\n" % tuple(x) for x in prog)
    try:
        out = subprocess.run([EXE, "--time", str(int(secs)), "--seed", str(seed), *opts.split()], input=text,
                             capture_output=True, text=True, timeout=secs * 3 + 120).stdout
    except subprocess.TimeoutExpired:
        return prog
    lines, best = out.split("\n"), prog
    for i, ln in enumerate(lines):
        if ln.startswith("R "):
            n = int(ln.split()[3])
            try:
                cand = [[o, int(x), int(y), int(d)] for o, x, y, d in (l.split() for l in lines[i + 1:i + 1 + n])]
                if replay(PUZ[pid], cand) < len(best): best = cand
            except Exception:
                pass
    return best

# 3. shard: stable hash of pid; time weighted by program length (longer programs have more room)
def h(pid): return int(hashlib.md5(pid.encode()).hexdigest(), 16)
mine = [pid for pid in PUZ if h(pid) % NSHARD == SHARD]
rng = random.Random(1000 + SHARD)
ncpu = os.cpu_count() or 4
wsum = sum(len(BEST[p]) ** 0.5 for p in mine)
alloc = {p: max(30.0, BUDGET * ncpu * (len(BEST[p]) ** 0.5) / wsum) for p in mine}
# split each puzzle's time into rounds of <= 600 s with fresh seeds and alternating settings
OPTS = ["--rb 0.85 --deep 0.4 --pu0 0.02 --pu1 0.0005", "--rb 0.7 --deep 0.6 --pu0 0.03 --pu1 0.001"]
jobs = []
for p in mine:
    left, k = alloc[p], 0
    while left > 1:
        s = min(600.0, left); jobs.append((p, s, rng.randrange(1, 2**31), OPTS[k % 2])); left -= s; k += 1
# interleave rounds so improvements found early are re-annealed later
jobs.sort(key=lambda j: rng.random())
print(f"SHARD {SHARD}/{NSHARD} puzzles {len(mine)} jobs {len(jobs)} cpus {ncpu} budget_h {BUDGET/3600:.2f}", flush=True)

CUR = dict(BEST); saved_log = []
def save():
    with open(WORK / "submission.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "program"])
        for pid in PUZ: w.writerow([pid, json.dumps(CUR[pid], separators=(",", ":"))])
    with open(WORK / "improved.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "program"])
        for pid in mine:
            if len(CUR[pid]) < len(BEST[pid]): w.writerow([pid, json.dumps(CUR[pid], separators=(",", ":"))])
    json.dump(dict(shard=SHARD, nshard=NSHARD, merged=MERGED, total=sum(len(v) for v in CUR.values()),
                   saved=MERGED - sum(len(v) for v in CUR.values()), elapsed_h=(time.time() - T0) / 3600, log=saved_log),
              open(WORK / "metrics.json", "w"))

def run(job):
    p, s, seed, opts = job
    if time.time() - T0 > BUDGET + 600: return
    s = min(s, max(5.0, BUDGET + 600 - (time.time() - T0)))
    start = CUR[p]
    res = anneal(p, start, s, seed, opts)
    if len(res) < len(CUR[p]):
        replay(PUZ[p], res); CUR[p] = res
        saved_log.append([p, len(BEST[p]), len(res), round((time.time() - T0) / 3600, 2)])
        print(f"IMPROVED {p} {len(BEST[p])} -> {len(res)} total_saved {MERGED - sum(len(v) for v in CUR.values())}", flush=True)

last = time.time()
with ThreadPoolExecutor(ncpu) as ex:
    for _ in ex.map(run, jobs):
        if time.time() - last > 900: save(); last = time.time()
save()
total = sum(replay(PUZ[p], read_sub(WORK / "submission.csv")[p]) for p in PUZ)
print(f"FINAL_TOTAL {total} MERGED {MERGED} SAVED {MERGED - total} hours {(time.time()-T0)/3600:.2f}", flush=True)
