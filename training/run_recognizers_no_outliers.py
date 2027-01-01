"""BT-B and BT-C retrained without the 19 validation clips of signer U18 whose normalized coordinates leave the training range
(added 2026-12-29).

PROTOCOL, fixed before any score was seen:
  * Members, features, epochs, seeds and hyperparameters are those of BT-B and BT-C; nothing is selected.
  * Only change: clips with a mean square above the largest value of any training clip (rule and limit of run_review_checks.py)
    are removed from the training data of the recognizer. No generator is retrained, the test labels are the same.
  * The original and the retrained recognizer are scored here on the same stored sequences. Every result is reported.

    ..\\train_env\\Scripts\\python.exe -u run_recognizers_no_outliers.py B|C [--threads 2] [--smoke]
"""
import argparse
import json

import numpy as np
import torch

import run_all as R
from slp.common import (Encoder, Layout, Logger, MemoryGuard, acquire_lock, compute_stats, keep_awake, load_config,
                        load_meanings, load_splits, write_atomic)
from train_final_recognizer import train_member

ap = argparse.ArgumentParser()
ap.add_argument("which", choices=["B", "C"])
ap.add_argument("--threads", type=int, default=2)
ap.add_argument("--smoke", action="store_true")
a = ap.parse_args()
cfg = load_config()
out = cfg["paths"]["output"]
root = out.parent / ("outputs_smoke" if a.smoke else "outputs_no_outliers") / a.which
root.mkdir(parents=True, exist_ok=True)
log = Logger(root / f"run_{a.which}.log")
if not acquire_lock(root / "run.lock"):
    raise SystemExit("already running")
keep_awake()
torch.set_num_threads(a.threads)
L = Layout(cfg["features"])
D = load_splits(cfg)
gl, en = load_meanings(cfg)
n, cd = len(gl), L.coord_dim
tr, va, te = D["train"], D["validation"], D["test"]
enc = Encoder(L, *compute_stats(tr.items, L), cfg["data"]["seq_len"])
lim = json.loads((out / "baselines" / "review_checks.json").read_text())["outliers"]["limit_train_max"]
parts = (tr, va) if a.which == "B" else (va, te)
items = [i for p in parts for i in p.items]
labels, signers = (np.concatenate([getattr(p, k) for p in parts]) for k in ("labels", "signers"))
ms = np.concatenate([(enc.clean(items[s:s + 500])[..., :cd] ** 2).mean((1, 2)) for s in range(0, len(items), 500)])
keep = np.where(ms <= lim + 1e-6)[0]
bad = np.where(ms > lim + 1e-6)[0]
assert len(bad) == 19 and set(signers[bad].tolist()) == {18}, (len(bad), set(signers[bad].tolist()))
log(f"BT-{a.which}: {len(items)} clips, removed {len(bad)} (signer 18, signs {sorted({en[g] for g in labels[bad]})})")
epochs = cfg["final_recognizer"]["epochs"]
if a.smoke:
    keep, epochs = np.random.default_rng(0).choice(keep, 200, replace=False), 1
for name in cfg["final_recognizer"]["members"]:
    train_member(name, [items[i] for i in keep], labels[keep], signers[keep], L, cfg, epochs,
                 root / "checkpoints" / "final_recognizer", log, MemoryGuard(log))
M = {"original": R.load_final_recognizer(cfg, out if a.which == "B" else out.parent / "outputs_disjoint", L, n, log),
     "without": R.load_final_recognizer(cfg, root, L, n, log)}

y = te.labels
w = np.bincount(y, minlength=n)
idx = np.random.default_rng(0).integers(0, n, (5000, n))
S = out.parent / "outputs_seeds"
real = te if a.which == "B" else tr


def ci(q, ww=w):
    return [100 * float(z) for z in ((q * ww).sum() / ww.sum(), *np.percentile((q[idx] * ww[idx]).sum(1) / ww[idx].sum(1), [2.5, 97.5]))]


def sign(m, X, lab=y):
    h = np.concatenate([R.recognize_final(M[m], *enc.decode_all(X[s:s + 1000]), lab[s:s + 1000]) == 0 for s in range(0, len(X), 1000)])
    return np.array([h[lab == g].mean() for g in range(n)])


def gen(k, s):
    if s:
        p = S / f"seed{s}" / "generated" / f"{k}.npz"
    else:
        p = out / "baselines" / "gen_signllm_gated.npz" if k == "signllm_gated" else out / "generated" / f"{k}.npz"
    return np.load(p)["x"].astype(np.float32)


z = np.load(out / "baselines" / "class_mean_and_medoid.npz")
sets = {"class_mean": [z["class_mean"][y]], "central_clip": [z["medoid"][y]]}
for k in ("gnn_lstm", "gcdm", "gcdm_minilm", "gcdm_clip", "signllm_gated", "signllm"):
    sets[k] = [gen(k, s) for s in (0, 1, 2)]
    if k.startswith("gcdm"):
        sets[k + "_averaged"] = [np.stack([x[y == g].mean(0) for g in range(n)])[y] for x in sets[k]]
res, Q = {"removed": len(bad), "clips": len(keep), "epochs": epochs}, {}
for m in M:
    Q[m] = {k: np.array([sign(m, x) for x in v]) for k, v in sets.items()}
    Cr = enc.clean(real.items)
    wr = np.bincount(real.labels, minlength=n)
    rq = sign(m, Cr, real.labels)
    res[m] = {"real": ci(rq, wr)} | {k: {"mean_ci": ci(q.mean(0)), "seeds": [ci(s)[0] for s in q]} for k, q in Q[m].items()}
    res[m]["differences"] = {f"{p} - {q}": ci(Q[m][p].mean(0) - Q[m][q].mean(0)) for p, q in
                             [("class_mean", "gnn_lstm"), ("gnn_lstm", "gcdm"), ("gcdm", "gcdm_minilm"), ("gcdm", "gcdm_clip")]
                             + [(k + "_averaged", k) for k in ("gcdm", "gcdm_minilm", "gcdm_clip")]}
    for k, v in res[m].items():
        log(f"{m} {k}: {json.dumps(v)}")
res["change"] = {k: ci(Q["without"][k].mean(0) - Q["original"][k].mean(0)) for k in sets}
log("change: " + json.dumps(res["change"]))
write_atomic(root / "result.json", json.dumps(res, indent=2))
log("done")
