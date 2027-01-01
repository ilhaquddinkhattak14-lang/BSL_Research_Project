"""Gain of the corrected rollout of the autoregressive model under BT-B and BT-C, original and retrained without the 19 clips
(see run_recognizers_no_outliers.py). Stored sequences only, no training (added 2026-12-29).

    ..\\train_env\\Scripts\\python.exe run_no_outliers_rollout.py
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
log = Logger(N / "run_no_outliers_rollout.log")
L = Layout(cfg["features"])
D = load_splits(cfg)
n = len(load_meanings(cfg)[0])
enc = Encoder(L, *compute_stats(D["train"].items, L), cfg["data"]["seq_len"])
y = D["test"].labels
w = np.bincount(y, minlength=n)
idx = np.random.default_rng(0).integers(0, n, (5000, n))
ci = lambda q: [100 * float(z) for z in ((q * w).sum() / w.sum(), *np.percentile((q[idx] * w[idx]).sum(1) / w[idx].sum(1), [2.5, 97.5]))]
gen = lambda k, s: np.load(S / f"seed{s}" / "generated" / f"{k}.npz" if s else out / ("baselines/gen_signllm_gated.npz" if "gated" in k else f"generated/{k}.npz"))["x"].astype(np.float32)
res = {}
for tag, root in (("B original", out), ("B without", N / "B"), ("C original", out.parent / "outputs_disjoint"), ("C without", N / "C")):
    M = R.load_final_recognizer(cfg, root, L, n, log)
    q = {k: np.array([[(R.recognize_final(M, *enc.decode_all(gen(k, s)), y) == 0)[y == g].mean() for g in range(n)] for s in (0, 1, 2)]) for k in ("signllm", "signllm_gated")}
    d = q["signllm_gated"] - q["signllm"]
    res[tag] = {"original_rollout": ci(q["signllm"].mean(0)), "corrected_rollout": ci(q["signllm_gated"].mean(0)), "gain": ci(d.mean(0)), "gain_by_seed": [ci(v) for v in d]}
    log(f"{tag}: {json.dumps(res[tag])}")
write_atomic(N / "rollout.json", json.dumps(res, indent=2))
