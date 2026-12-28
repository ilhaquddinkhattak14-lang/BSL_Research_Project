"""Third recognizer (BT-C) that shares NO signer with the generators (added 2026-12-28).

PROTOCOL, fixed before any score was seen:
  * Members, features, epochs and hyperparameters are those of BT-B (config [final_recognizer]); nothing is selected.
  * Training clips: the 6 signers that no generator was trained on (validation U5, U12, U18 and test U4, U7, U15).
    Real clips of the test signers are therefore used to TRAIN this recognizer. They are not used by any generator.
  * Everything stored is scored once with it: all generators and seeds, the class mean, the central clip, random training
    clips, and the averaged diffusion samples. The labels are the 1,399 test labels, as for BT-A and BT-B.
  * Real reference: the 6,510 real clips of the 12 training signers, whom BT-C has not seen.
  * Every result is reported, whatever it shows.

    ..\\train_env\\Scripts\\python.exe -u run_disjoint_recognizer.py [--threads 2] [--smoke]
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
ap.add_argument("--threads", type=int, default=2)
ap.add_argument("--smoke", action="store_true")
a = ap.parse_args()
cfg = load_config()
out = cfg["paths"]["output"]
root = out.parent / ("outputs_smoke/disjoint" if a.smoke else "outputs_disjoint")
root.mkdir(parents=True, exist_ok=True)
log = Logger(root / "run_disjoint_recognizer.log")
if not acquire_lock(root / "run.lock"):
    raise SystemExit("already running")
keep_awake()
torch.set_num_threads(a.threads)
L = Layout(cfg["features"])
D = load_splits(cfg)
gl, en = load_meanings(cfg)
n = len(gl)
tr, te, va = D["train"], D["test"], D["validation"]
items = va.items + te.items
labels, signers = np.concatenate([va.labels, te.labels]), np.concatenate([va.signers, te.signers])
assert not set(signers.tolist()) & set(tr.signers.tolist()), "signer overlap"
epochs = cfg["final_recognizer"]["epochs"]
if a.smoke:
    k = np.random.default_rng(0).choice(len(items), 200, replace=False)
    items, labels, signers, epochs = [items[i] for i in k], labels[k], signers[k], 1
ck = root / "checkpoints" / "final_recognizer"
for name in cfg["final_recognizer"]["members"]:
    train_member(name, items, labels, signers, L, cfg, epochs, ck, log, MemoryGuard(log))
C3 = R.load_final_recognizer(cfg, root, L, n, log)

mean, std = compute_stats(tr.items, L)
enc = Encoder(L, mean, std, cfg["data"]["seq_len"])
y = te.labels
w = np.bincount(y, minlength=n)
idx = np.random.default_rng(0).integers(0, n, (5000, n))


def ci(q, ww=w):
    v = (q[idx] * ww[idx]).sum(1) / ww[idx].sum(1)
    return [100 * float(z) for z in ((q * ww).sum() / ww.sum(), *np.percentile(v, [2.5, 97.5]))]


def hit(X, lab=y):
    r = [R.recognize_final(C3, *enc.decode_all(X[s:s + 1000]), lab[s:s + 1000]) == 0 for s in range(0, len(X), 1000)]
    return np.concatenate(r)


def by_sign(h, lab=y):
    return np.array([h[lab == g].mean() for g in range(n)])


res, Q = {"signers": sorted(set(signers.tolist())), "clips": len(items), "epochs": epochs, "systems": {}}, {}
S = out.parent / "outputs_seeds"


def gen(k, s):
    if s:
        p = S / f"seed{s}" / "generated" / f"{k}.npz"
    else:
        p = out / "baselines" / "gen_signllm_gated.npz" if k == "signllm_gated" else out / "generated" / f"{k}.npz"
    return np.load(p)["x"].astype(np.float32)


def add(name, qs):
    Q[name] = np.mean(qs, 0)
    seeds = [100 * float((q * w).sum() / w.sum()) for q in qs]
    res["systems"][name] = {"mean_ci": ci(Q[name]), "seeds": seeds, "signs_below_half": [en[g] for g in range(n) if Q[name][g] < .5]}
    log(f"{name}: BT-C {np.round(res['systems'][name]['mean_ci'], 1).tolist()} seeds {np.round(seeds, 1).tolist()}")


Ctr = enc.clean(tr.items)
hr = hit(Ctr, tr.labels)
wr = np.bincount(tr.labels, minlength=n)
Q["real"] = by_sign(hr, tr.labels)
res["real_training_signers"] = {"clips": len(hr), "ci": ci(Q["real"], wr), "ci_test_label_weights": ci(Q["real"]),
                                "by_signer": {str(u): 100 * float(hr[tr.signers == u].mean()) for u in np.unique(tr.signers)}}
log("real clips of the 12 training signers: " + json.dumps(res["real_training_signers"]))
z = np.load(out / "baselines" / "class_mean_and_medoid.npz")
add("class_mean", [by_sign(hit(z["class_mean"][y]))])
add("central_clip", [by_sign(hit(z["medoid"][y]))])
rnd = []
for s in range(1, 21):
    r = np.random.default_rng(s)
    pick = np.array([r.choice(np.where(tr.labels == g)[0]) for g in y])
    rnd.append(by_sign(hr[pick]))
add("random_clip_20_draws", rnd)
for k in ("gnn_lstm", "gcdm", "gcdm_minilm", "gcdm_clip", "signllm", "signllm_gated"):
    X = [gen(k, s) for s in (0, 1, 2)]
    add(k, [by_sign(hit(x)) for x in X])
    if k.startswith("gcdm"):
        add(k + "_averaged", [by_sign(hit(np.stack([x[y == g].mean(0) for g in range(n)])[y])) for x in X])
pairs = [("class_mean", "gnn_lstm"), ("class_mean", "random_clip_20_draws"), ("class_mean", "real"), ("gnn_lstm", "real"),
         ("gnn_lstm", "gcdm"), ("gcdm", "gcdm_minilm"), ("gcdm", "gcdm_clip"), ("gcdm_minilm", "gcdm_clip"),
         ("signllm_gated", "signllm")] + [(k + "_averaged", k) for k in ("gcdm", "gcdm_minilm", "gcdm_clip")]
res["differences"] = {f"{p} - {q}": ci(Q[p] - Q[q]) for p, q in pairs}
for k, v in res["differences"].items():
    log(f"{k}: {np.round(v, 1).tolist()}")
res["by_sign"] = {k: dict(zip(gl, v.tolist())) for k, v in Q.items()}
write_atomic(root / "disjoint.json", json.dumps(res, indent=2))
log("done")
