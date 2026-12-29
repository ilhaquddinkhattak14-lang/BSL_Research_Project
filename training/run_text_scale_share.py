"""Share of the gap to the learned code that normalisation closes, with intervals over signs (added 2026-12-29 after a review of the text).
Uses the stored outputs, as run_text_scale_ci.py. Also: norm of the vector for the dropped condition.

    ..\\train_env\\Scripts\\python.exe -u run_text_scale_share.py
"""
import json
import numpy as np
import torch
import run_all as R
from slp.common import Encoder, Layout, Logger, compute_stats, load_ckpt, load_config, load_meanings, load_splits, write_atomic
torch.set_num_threads(4)
cfg = load_config(); out = cfg["paths"]["output"]; T, DJ = out.parent / "outputs_textscale", out.parent / "outputs_disjoint"
log = Logger(T / "run_text_scale_share.log"); L = Layout(cfg["features"]); D = load_splits(cfg); n = len(load_meanings(cfg)[0])
enc = Encoder(L, *compute_stats(D["train"].items, L), cfg["data"]["seq_len"])
B, C = R.load_final_recognizer(cfg, out, L, n, log), R.load_final_recognizer(cfg, DJ, L, n, log)
y = D["test"].labels; w = np.bincount(y, minlength=n); idx = np.random.default_rng(0).integers(0, n, (5000, n))
F = {k: out / "generated" / f"{k}.npz" for k in ("gcdm", "gcdm_minilm", "gcdm_clip")} | {k: T / "generated" / f"{k}.npz" for k in ("minilm_norm", "clip_norm")}
Q = {}
for k, f in F.items():
    c, m = enc.decode_all(np.load(f)["x"].astype(np.float32))
    for a, rec in (("btB", B), ("btC", C)):
        h = R.recognize_final(rec, c, m, y) == 0
        Q[k, a] = np.array([h[y == g].mean() for g in range(n)])
res = {}
for a in ("btB", "btC"):
    for new, old in (("minilm_norm", "gcdm_minilm"), ("clip_norm", "gcdm_clip")):
        p, q = Q[new, a] - Q[old, a], Q["gcdm", a] - Q[old, a]
        s = (p[idx] * w[idx]).sum(1) / (q[idx] * w[idx]).sum(1)
        res[f"{new}_{a}"] = {"share": float((p * w).sum() / (q * w).sum()), "ci": [float(z) for z in np.percentile(s, [2.5, 97.5])], "resamples_above_half": float((s > .5).mean())}
write_atomic(T / "textscale_share.json", json.dumps(res, indent=2)); log(json.dumps(res))
