"""Values that are quoted in the text of the generator paper but had no result file of their own (added 2026-12-29).
No training; every value is reported.

A  standard deviation of the clean input coordinates per split, undetected joints counted as zeros.
B  number of principal directions of single training frames (coordinates and flags) and the variance that they hold.
C  original rollout of AR-Transformer, seed 0: root mean square of the coordinates that are fed back, for joints marked
   absent and present.
D  Spearman correlation across the 60 signs between the similarity of a word to its nearest neighbour and the drop in
   BT-B from learned codes to text embeddings, for seed 0 and for the mean over three seeds.

    ..\\train_env\\Scripts\\python.exe run_text_values.py
"""
import json

import numpy as np
import torch
from scipy.stats import spearmanr

import run_all as R
from slp.common import Encoder, Layout, Logger, compute_stats, load_ckpt, load_config, load_meanings, load_splits, write_atomic

torch.set_num_threads(1)
cfg = load_config()
out = cfg["paths"]["output"]
S = out.parent / "outputs_seeds"
log = Logger(out / "baselines" / "run_text_values.log")
L = Layout(cfg["features"])
D = load_splits(cfg)
gl, en = load_meanings(cfg)
n, cd, part = len(gl), L.coord_dim, torch.as_tensor(np.asarray(L.part_of_joint)).repeat_interleave(3)
enc = Encoder(L, *compute_stats(D["train"].items, L), cfg["data"]["seq_len"])
lim = json.loads((out / "baselines" / "review_checks.json").read_text())["outliers"]["limit_train_max"]
res = {"sd": {}}

for k in ("train", "validation", "test"):                            # A
    X = enc.clean(D[k].items)
    q = (X[..., :cd] ** 2).mean((1, 2))
    res["sd"][k] = {"all": float(X[..., :cd].std()), "without_clips_above_limit": float(X[q <= lim][..., :cd].std()),
                    "clips_above_limit": int((q > lim).sum())}
    if k == "train":                                                # B
        F = X.reshape(-1, X.shape[-1])
        c = np.zeros((F.shape[1],) * 2)
        mu = F.mean(0, dtype=np.float64)
        for a in range(0, len(F), 50000):
            z = F[a:a + 50000] - mu
            c += z.T @ z
        ev = np.sort(np.linalg.eigvalsh(c))[::-1]
        cs = np.cumsum(ev) / ev.sum()
        res["principal_directions"] = {"share_of_first_64": float(cs[63]), "needed_for_99.9_percent": int(np.searchsorted(cs, .999) + 1)}
        del F, z
    del X
log(json.dumps(res))

M = R.build_generator("signllm", cfg, L, n, R.text_embeddings(cfg, en, log))   # C
M.load_state_dict(load_ckpt(out / "checkpoints" / "signllm" / "final.pt")["model"])
M.eval()
prev = torch.zeros(n, 0, L.input_dim)
with torch.no_grad():
    for _ in range(enc.length):
        x = M._run(torch.arange(n), prev)[:, -1:]
        prev = torch.cat([prev, torch.cat([x[..., :cd], torch.sigmoid(x[..., cd:])], -1)], 1)
on = (prev[..., cd:] > .5)[..., part]
z = prev[..., :cd]
res["rollout_rms_seed0"] = {"absent": float((z[~on] ** 2).mean().sqrt()), "present": float((z[on] ** 2).mean().sqrt()),
                            "absent_as_fed_back_in_training": "0 plus noise of SD 0.1"}

J = lambda p: json.loads(p.read_text(encoding="utf8"))["metrics"]["bt2_top1_per_gloss"]   # D
acc = lambda m: np.array([[J((out if s == 0 else S / f"seed{s}") / "results" / f"{m}.json")[g] for g in gl] for s in range(3)])
T = np.load(cfg["paths"]["output"].parent / "data" / "text_embeddings.npz")
res["similarity_and_drop"] = {}
for k in ("minilm", "clip"):
    E = T[k] / np.linalg.norm(T[k], axis=1, keepdims=True)
    C = E @ E.T
    np.fill_diagonal(C, -1)
    d = acc("gcdm") - acc(f"gcdm_{k}")
    r = {"mean_similarity_to_nearest": float(C.max(1).mean())}
    for name, v in (("seed0", d[0]), ("mean_of_three_seeds", d.mean(0))):
        h = spearmanr(C.max(1), v.round(9))             # equal drops must stay ties after averaging
        r[name] = {"rho": float(h.statistic), "p": float(h.pvalue)}
    res["similarity_and_drop"][k] = r
log(json.dumps(res))
write_atomic(out / "baselines" / "text_values.json", json.dumps(res, indent=2))
