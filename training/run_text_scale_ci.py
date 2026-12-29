"""Intervals over signs and BT-C for run_text_scale.py (uses the stored outputs only; written 2026-12-29 before the random condition was known).
Comparisons fixed here: each new condition against the original run of the same encoder and against PoseDiff-Gloss, all with seed 0.

    ..\\train_env\\Scripts\\python.exe -u run_text_scale_ci.py
"""
import json
import numpy as np
import torch
import run_all as R
from slp.common import Encoder, Layout, Logger, compute_stats, load_ckpt, load_config, load_meanings, load_splits, write_atomic
from slp.models import BiGRUClassifier
torch.set_num_threads(4)
cfg = load_config(); out = cfg["paths"]["output"]; T, DJ = out.parent / "outputs_textscale", out.parent / "outputs_disjoint"
log = Logger(T / "run_text_scale_ci.log"); L = Layout(cfg["features"]); D = load_splits(cfg); n = len(load_meanings(cfg)[0])
enc = Encoder(L, *compute_stats(D["train"].items, L), cfg["data"]["seq_len"]); rc = cfg["recognizer"]
rec = BiGRUClassifier(L.input_dim, n, rc["hidden"], rc["layers"], rc["dropout"])
rec.load_state_dict(load_ckpt(out / "checkpoints" / "recognizer" / "best_val.pt")["model"])
B, C = R.load_final_recognizer(cfg, out, L, n, log), R.load_final_recognizer(cfg, DJ, L, n, log)
y = D["test"].labels; w = np.bincount(y, minlength=n); idx = np.random.default_rng(0).integers(0, n, (5000, n))
ci = lambda q: [100 * float(z) for z in ((q * w).sum() / w.sum(), *np.percentile((q[idx] * w[idx]).sum(1) / w[idx].sum(1), [2.5, 97.5]))]
F = {k: out / "generated" / f"{k}.npz" for k in ("gcdm", "gcdm_minilm", "gcdm_clip")} | {k: T / "generated" / f"{k}.npz" for k in ("minilm_norm", "clip_norm", "random")}
Q, res = {}, {}
for k, f in F.items():
    z = np.load(f); X = z["x"].astype(np.float32)
    if "labels" in z: assert (z["labels"] == y).all()
    c, m = enc.decode_all(X)
    h = {"btA": R.recognize(rec, enc.reencode(X), y)[0] == 0, "btB": R.recognize_final(B, c, m, y) == 0, "btC": R.recognize_final(C, c, m, y) == 0}
    Q[k] = {a: np.array([v[y == g].mean() for g in range(n)]) for a, v in h.items()}
    res[k] = {a: ci(q) for a, q in Q[k].items()}; log(f"{k}: {json.dumps(res[k])}")
for a, b in (("minilm_norm", "gcdm_minilm"), ("clip_norm", "gcdm_clip"), ("random", "gcdm_minilm"), ("random", "gcdm_clip"), ("minilm_norm", "gcdm"), ("clip_norm", "gcdm"), ("random", "gcdm"), ("gcdm_minilm", "gcdm"), ("gcdm_clip", "gcdm"), ("minilm_norm", "clip_norm")):
    res[f"{a} - {b}"] = {t: ci(Q[a][t] - Q[b][t]) for t in ("btA", "btB", "btC")}; log(f"{a} - {b}: {json.dumps(res[f'{a} - {b}'])}")
write_atomic(T / "textscale_ci.json", json.dumps(res, indent=2)); log("done")
