"""Print a short progress summary of the full training run (reads the logs only)."""
import json
import re
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
STAGES = [("recognizer", 50), ("gnn_lstm", 126), ("signllm", 126), ("gcdm", 126), ("gcdm_minilm", 126),
          ("gcdm_clip", 126)]
# rough seconds per epoch measured on this laptop, used until a stage has its own timings
DEFAULT_SEC = {"recognizer": 38, "gcdm": 53, "gcdm_minilm": 55, "gcdm_clip": 55, "gnn_lstm": 72, "signllm": 72}

log_path = OUT / "logs" / "run_all.log"
lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines() if log_path.exists() else []
pat = re.compile(r"^(\S+ \S+) +\[(\w+)\] epoch (\d+)/(\d+).*? (\d+)s")
epoch, secs, last_time = {}, {}, {}
for ln in lines:
    m = pat.match(ln)
    if m:
        ts, name, e, _, s = m.groups()
        epoch[name] = max(epoch.get(name, 0), int(e))
        secs.setdefault(name, []).append(int(s))
        last_time[name] = ts

done_epochs = total_epochs = 0
remaining_s = 0.0
rows = []
for name, n in STAGES:
    finished = (OUT / "checkpoints" / name / "final.pt").exists()
    e = n if finished else epoch.get(name, 0)
    recent = secs.get(name, [])[-10:]
    per = sum(recent) / len(recent) if recent else DEFAULT_SEC[name]
    remaining_s += (n - e) * per
    done_epochs += e
    total_epochs += n
    evaluated = (OUT / "results" / f"{name}.json").exists() or (name == "recognizer" and finished)
    state = "done" if finished and evaluated else ("training" if 0 < e < n else ("evaluating" if finished else "waiting"))
    rows.append((name, e, n, state, per))

# weight progress by expected time, not by epoch count
w_total = sum(n * (sum(secs.get(nm, [])[-10:]) / len(secs.get(nm, [])[-10:]) if secs.get(nm) else DEFAULT_SEC[nm])
              for nm, n in STAGES)
w_done = sum(e * per for _, e, _, _, per in rows)
pct = 100 * w_done / w_total if w_total else 0.0

mem = [ln for ln in lines if "[memory]" in ln]
sup = (OUT / "logs" / "supervisor.log")
sup_lines = sup.read_text(encoding="utf-8", errors="replace").splitlines() if sup.exists() else []
crashes = [ln for ln in sup_lines if "exit code" in ln]

print(f"Progress at {datetime.now():%Y-%m-%d %H:%M}: {pct:.0f}% overall, about {remaining_s / 3600:.1f} h left")
for name, e, n, state, per in rows:
    print(f"  {name:12s} {e:3d}/{n} epochs  {state:10s} ({per:.0f} s/epoch)")
for p in sorted((OUT / "results").glob("*.json")):
    if p.stem in dict(STAGES):
        try:
            m = json.loads(p.read_text(encoding="utf-8"))["metrics"]
            extra = (f", final-recognizer BT top-1 {100 * m['bt2_top1']:.1f}% top-5 {100 * m['bt2_top5']:.1f}%"
                     if "bt2_top1" in m else "")
            print(f"  result {p.stem}: back-translation top-1 {100 * m['bt_top1']:.1f}%, top-5 {100 * m['bt_top5']:.1f}%, "
                  f"DTW-MJE {m['dtw_mje_all']:.3f}{extra}")
        except Exception:
            pass
val = [ln for ln in lines if "[recognizer]" in ln and "val top-1" in ln]
if val:
    print("  recognizer: " + val[-1].split("] ", 1)[1])
fr_log = OUT / "logs" / "final_recognizer.log"
if fr_log.exists():
    fr = {}
    for ln in fr_log.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.search(r"\[(\w+)\] epoch (\d+)/(\d+)", ln)
        if m:
            fr[m.group(1)] = f"{m.group(2)}/{m.group(3)}"
        m = re.search(r"\[(\w+)\] (done|already trained)", ln)
        if m:
            fr[m.group(1)] = "done"
    if fr:
        print("  final recognizer (train+validation signers): " + ", ".join(f"{k} {v}" for k, v in fr.items()))
print(f"  last log line: {lines[-1] if lines else '(none)'}")
print(f"  memory pauses: {sum('LOW' in ln for ln in mem)}, crashes/restarts: {len(crashes)}")
if (OUT / "run_complete.json").exists():
    print("  RUN COMPLETE: " + (OUT / "run_complete.json").read_text(encoding="utf-8"))
sys.exit(0)
