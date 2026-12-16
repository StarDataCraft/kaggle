# Santa 2026 | necogy long-anneal + lineage-diversity shard (own idea: long whole-program annealing runs started from
# alternative public lineages within +4 of the best, not only from the best program)
# Engine and starting programs: goodpjw2008 "Santa 2026 DAG-LNS programs" dataset (Apache-2.0; triwalk.cpp,
# our_programs.csv, public_frontier.csv) and the public authors credited there (Atakan Aldemir, Wang Jakie,
# leoprovorov, alexchilton, boruikang, avazaku, hanifnoerrofiq). This notebook only re-runs triwalk with new seeds on
# one shard of puzzles and keeps strictly shorter programs that pass the referee below.
import os, sys, csv, json, time, random, subprocess, glob, threading
from concurrent.futures import ThreadPoolExecutor
csv.field_size_limit(10**9)
T0 = time.time()
SHARD = int(os.environ.get("SHARD", "0")); NSHARD = int(os.environ.get("NSHARD", "4"))
BUDGET = float(os.environ.get("BUDGET", "40000"))      # seconds of annealing
SECS = float(os.environ.get("SECS", "600"))            # seconds per triwalk run
JOBS = int(os.environ.get("JOBS", str(os.cpu_count() or 4)))
SEED = int(os.environ.get("SEED", "20261216")); random.seed(SEED * 1000 + SHARD)
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.environ.get("OUT", ".")
INP = os.environ.get("INP", "/kaggle/input")

def find(name):
    hits = sorted(glob.glob(f"{INP}/**/{name}", recursive=True))
    return hits
def load_puzzles(path):
    P = {}
    for r in csv.DictReader(open(path)):
        P[r["id"]] = (json.loads(r["starting_values"]), json.loads(r["targets"]), int(r["value_limit"]), int(r["registers"]))
    return P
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
def read_sub(path):
    return {r["id"]: json.loads(r["program"]) for r in csv.DictReader(open(path))}
def encode(pid, p, prog):
    s, t, L, R = p
    head = ["P", pid, str(len(s))] + [str(x) for x in s] + [str(len(t))] + [str(x) for x in t] + [str(L), str(R), str(len(prog))]
    return "\n".join([" ".join(head)] + ["%s %d %d %d" % tuple(x) for x in prog]) + "\n"
def parse(text):
    res = {}; lines = text.split("\n"); k = 0
    while k < len(lines):
        ln = lines[k].split()
        if ln and ln[0] in ("R", "V"):
            pid, n = ln[1], int(ln[3]); prog = []
            for t in range(n):
                op, i, j, d = lines[k + 1 + t].split(); prog.append([op, int(i), int(j), int(d)])
            res.setdefault(pid, []).append(prog); k += n + 1
        else: k += 1
    return res

P = load_puzzles(find("puzzles.csv")[0])
BEST = {}; ALLP = {}
for path in find("*.csv"):
    if os.path.basename(path) in ("puzzles.csv", "practice_puzzles.csv", "families.csv"): continue
    try:
        S = read_sub(path)
    except Exception:
        continue
    for pid, p in P.items():
        if pid in S:
            try: n = replay(p, S[pid])
            except Exception: continue
            ALLP.setdefault(pid, {})[json.dumps(S[pid])] = S[pid]
            if pid not in BEST or n < len(BEST[pid]): BEST[pid] = S[pid]
assert len(BEST) == len(P), len(BEST)
START = sum(map(len, BEST.values())); print("start total", START, flush=True)

src = find("triwalk.cpp")[0]; EXE = "/tmp/triwalk"
subprocess.run(["g++", "-O3", "-march=native", "-std=c++20", "-o", EXE, src], check=True)
ALT = {k: [v for v in ALLP[k].values() if len(v) <= len(BEST[k]) + 4] for k in BEST}
print("lineages: puzzles with >1 alt", sum(len(v) > 1 for v in ALT.values()), "alts", sum(map(len, ALT.values())), flush=True)
CFG = ["--rb 0.85 --deep 0.4 --pu0 0.02 --pu1 0.0005", "--rb 0.6 --deep 0.2 --pu0 0.01 --pu1 0.0002 --cycles 2",
       "--cap 2 --T 0.2 --rb 0.85 --deep 0.4 --pu0 0.02 --pu1 0.0005", "--cap 3 --T 0.25 --rb 0.85 --deep 0.4 --pu0 0.03 --pu1 0.001 --cycles 3"]
_OLD = ["--cap 1 --T 0.2 --rb 0.6 --deep 0.1", "--cap 1 --T 0.2 --rb 0.85 --deep 0.4", "--cap 2 --T 0.2 --rb 0.6 --deep 0.1",
       "--cap 2 --T 0.2 --rb 0.85 --deep 0.4", "--cap 3 --T 0.2 --rb 0.85 --deep 0.2", "--rb 0.85 --deep 0.4 --pu0 0.02 --pu1 0.0005"]
ids = sorted(P)
mine = [k for i, k in enumerate(ids) if i % NSHARD == SHARD and 60 <= len(BEST[k])]
# the dataset's log: almost all annealing gains came from programs of 100-199 instructions
w = {k: (3.0 if 100 <= len(BEST[k]) < 200 else 1.0) for k in mine}
lock = threading.Lock(); stat = {"runs": 0, "gain": 0, "improved": 0, "invalid": 0, "errors": 0}
CUR = {k: BEST[k] for k in mine}   # walking state (equal-length variants keep the walk moving)

def save():
    with lock:
        tmp = f"{OUT}/submission.csv.tmp"
        with open(tmp, "w", newline="") as f:
            wr = csv.writer(f); wr.writerow(["id", "program"])
            for pid in ids: wr.writerow([pid, json.dumps(BEST[pid], separators=(",", ":"))])
        os.replace(tmp, f"{OUT}/submission.csv")
        json.dump(dict(stat, shard=SHARD, nshard=NSHARD, start=START, total=sum(map(len, BEST.values())),
                       elapsed=round(time.time() - T0)), open(f"{OUT}/metrics.json", "w"))

def run(_):
    while time.time() - T0 < BUDGET:
        k = random.choices(mine, weights=[w[x] for x in mine])[0]
        prog = CUR[k] if (len(ALT[k]) < 2 or random.random() < 0.4) else random.choice(ALT[k]); cfg = random.choice(CFG)
        try:
            r = subprocess.run([EXE, "--time", str(SECS), "--seed", str(random.randrange(1, 10**9))] + cfg.split(),
                               input=encode(k, P[k], prog), capture_output=True, text=True, timeout=SECS * 4 + 60)
        except subprocess.TimeoutExpired:
            continue
        with lock: stat["runs"] += 1
        if r.returncode:
            with lock: stat["errors"] += 1
            continue
        for got in parse(r.stdout).get(k, []):
            try: n = replay(P[k], got)
            except Exception:
                with lock: stat["invalid"] += 1
                continue
            with lock:
                if n < len(BEST[k]):
                    stat["gain"] += len(BEST[k]) - n; stat["improved"] += 1; BEST[k] = got; CUR[k] = got
                    print(f"[{time.time()-T0:7.0f}s] {k}: -> {n}  gain total {stat['gain']}", flush=True)
                elif n == len(BEST[k]) and random.random() < 0.5:
                    CUR[k] = got

def saver():
    while time.time() - T0 < BUDGET + 30:
        time.sleep(300); save(); print(f"[{time.time()-T0:7.0f}s] runs {stat['runs']} gain {stat['gain']}", flush=True)
threading.Thread(target=saver, daemon=True).start()
with ThreadPoolExecutor(JOBS) as ex: list(ex.map(run, range(JOBS)))
save(); print("FINAL", json.load(open(f"{OUT}/metrics.json")), flush=True)
