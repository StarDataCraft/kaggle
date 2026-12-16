# Usage: python3 lb_lines.py <comp> <higher|lower> [our_team_substring]
# Downloads the public leaderboard and prints medal/percentile lines and our rank.
import sys, os, subprocess, zipfile, glob, pandas as pd
comp, direction = sys.argv[1], sys.argv[2]; me = sys.argv[3] if len(sys.argv) > 3 else 'necogy'
d = os.path.expanduser(f'~/work/lb/{comp}'); os.makedirs(d, exist_ok=True)
subprocess.run(['kaggle','competitions','leaderboard',comp,'-d','-p',d],capture_output=True)
for z in glob.glob(f'{d}/*.zip'): zipfile.ZipFile(z).extractall(d)
f = sorted(glob.glob(f'{d}/*.csv'), key=os.path.getmtime)[-1]; lb = pd.read_csv(f)
sc = [c for c in lb.columns if 'core' in c][0]; asc = direction == 'lower'
lb = lb.sort_values(sc, ascending=asc).reset_index(drop=True); n = len(lb)
line = lambda q: lb[sc].iloc[max(0, int(n*q)-1)]
out = f'{comp}: n {n}, top {lb[sc].iloc[0]}, r10 {lb[sc].iloc[min(9,n-1)]}, 1% {line(.01)}, 5% {line(.05)}, 10% {line(.10)}, 20% {line(.20)}'
tn = [c for c in lb.columns if 'eam' in c and 'ame' in c]
mine = lb[lb[tn[0]].astype(str).str.contains(me, case=False)] if tn else lb.iloc[0:0]
if len(mine):
    s = mine[sc].iloc[0]; better = (lb[sc] > s).sum() if not asc else (lb[sc] < s).sum(); ties = (lb[sc] == s).sum()
    out += f'; us {s} rank {better+1}-{better+ties} ({(better+1)/n*100:.1f}%)'
print(out)
