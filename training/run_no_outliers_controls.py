"""The averaging experiment and its controls (repeated, smoothed, exchanged flags) with BT-B and BT-C retrained without the 19 clips
(see run_recognizers_no_outliers.py). Definitions, draws and seeds are those of run_averaging_control.py and run_averaging_flags.py.
Stored sequences only, no training (added 2026-12-29).

    ..\\train_env\\Scripts\\python.exe run_no_outliers_controls.py
"""
import json

import numpy as np
import torch

import run_all as R
from slp.common import Encoder, Layout, Logger, compute_stats, load_config, load_meanings, load_splits, write_atomic

torch.set_num_threads(2)
cfg = load_config()
out = cfg["paths"]["output"]
N, S = out.parent / "outputs_no_outliers", out.parent / "outputs_seeds"
log = Logger(N / "run_no_outliers_controls.log")
L = Layout(cfg["features"])
D = load_splits(cfg)
_, en = load_meanings(cfg)
n, cd = len(en), L.coord_dim
enc = Encoder(L, *compute_stats(D["train"].items, L), cfg["data"]["seq_len"])
y, G = D["test"].labels, np.arange(n)
w = np.bincount(y, minlength=n)
idx = np.random.default_rng(0).integers(0, n, (5000, n))
ci = lambda q: [100 * float(z) for z in ((q * w).sum() / w.sum(), *np.percentile((q[idx] * w[idx]).sum(1) / w[idx].sum(1), [2.5, 97.5]))]
gen = lambda k, s: np.load((S / f"seed{s}" if s else out) / "generated" / f"{k}.npz")["x"].astype(np.float32)
KS = ("gcdm", "gcdm_minilm", "gcdm_clip")
rng = np.random.default_rng(1)
draws = {(k, s): [np.array([rng.choice(np.where(y == g)[0]) for g in range(n)]) for _ in range(8)] for k in KS for s in (0, 1, 2)}


def smooth(X, k=5):
    P = np.pad(X, ((0, 0), (k // 2, k // 2), (0, 0)), mode="edge")
    return np.mean([P[:, i:i + X.shape[1]] for i in range(k)], 0).astype(np.float32)


res = {}
for tag in "BC":
    M = R.load_final_recognizer(cfg, N / tag, L, n, log)

    def hit(X, lab):
        h = R.recognize_final(M, *enc.decode_all(X), lab) == 0
        return np.array([h[lab == g].mean() for g in range(n)])

    r = res[tag] = {}
    z = np.load(out / "baselines" / "class_mean_and_medoid.npz")
    r["class_mean_missed"] = [en[g] for g in np.where(hit(z["class_mean"], G) < .5)[0]]
    r["gnn_lstm_missed"] = [[en[g] for g in np.where(hit(gen("gnn_lstm", s), y) < .5)[0]] for s in (0, 1, 2)]
    for k in KS:
        Q = {}
        for s in (0, 1, 2):
            X = gen(k, s)
            A = np.stack([X[y == g].mean(0) for g in range(n)])
            Ay = A[y]
            V = {"samples": hit(X, y), "averaged": hit(A, G), "smoothed": hit(smooth(X), y),
                 "repeated": np.mean([hit(X[i], G) for i in draws[k, s]], 0),
                 "averaged_sample_flags": hit(np.concatenate([Ay[..., :cd], X[..., cd:]], -1), y),
                 "samples_averaged_flags": hit(np.concatenate([X[..., :cd], Ay[..., cd:]], -1), y)}
            for v, h in V.items():
                Q.setdefault(v, []).append(h)
        m = {v: np.mean(h, 0) for v, h in Q.items()}
        r[k] = {"mean_ci": {v: ci(h) for v, h in m.items()}, "seeds": {v: [ci(q)[0] for q in h] for v, h in Q.items()},
                "minus_samples": {v: ci(h - m["samples"]) for v, h in m.items() if v != "samples"},
                "averaged_minus_smoothed": ci(m["averaged"] - m["smoothed"])}
        log(f"BT-{tag} {k}: {json.dumps(r[k])}")
    log(f"BT-{tag} class mean misses {r['class_mean_missed']}; LSTM-GCN misses {r['gnn_lstm_missed']}")
write_atomic(N / "controls.json", json.dumps(res, indent=2))
log("done")
