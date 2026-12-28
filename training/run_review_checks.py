"""Checks asked for by an internal review of the generator paper (added 2026-12-28). No training; every value is reported.

A  rollout ablation of AR-Transformer: which of the two corrections (0/1 flags, zero coordinates of absent joints) matters.
B  validation clips whose mean squared standardised coordinate exceeds the largest value of any training clip, and the
   next-frame error, coordinate SD and generator validation losses with and without them.
C  size of the condition vectors of the three PoseDiff variants after training.
D  BT-A and BT-B of the stored noise-target samples (test labels, seed 0).

    ..\\train_env\\Scripts\\python.exe run_review_checks.py
"""
import json

import numpy as np
import torch

import run_all as R
from slp.common import Encoder, Layout, Logger, compute_stats, load_ckpt, load_config, load_meanings, load_splits, write_atomic
from slp.models import BiGRUClassifier, GaussianDiffusion

torch.set_num_threads(1)
cfg = load_config()
out = cfg["paths"]["output"]
S = out.parent / "outputs_seeds"
log = Logger(out / "baselines" / "run_review_checks.log")
L = Layout(cfg["features"])
D = load_splits(cfg)
gl, en = load_meanings(cfg)
n, cd, part = len(gl), L.coord_dim, torch.as_tensor(np.asarray(L.part_of_joint))
m, s = compute_stats(D["train"].items, L)
enc = Encoder(L, m, s, cfg["data"]["seq_len"])
text = R.text_embeddings(cfg, en, log)
rc = cfg["recognizer"]
rec = BiGRUClassifier(L.input_dim, n, rc["hidden"], rc["layers"], rc["dropout"])
rec.load_state_dict(load_ckpt(out / "checkpoints" / "recognizer" / "best_val.pt")["model"])
final = R.load_final_recognizer(cfg, out, L, n, log)
yt = D["test"].labels
w = np.bincount(yt, minlength=n)
idx = np.random.default_rng(0).integers(0, n, (5000, n))
ci = lambda q: [100 * float(z) for z in ((q * w).sum() / w.sum(), *np.percentile((q[idx] * w[idx]).sum(1) / w[idx].sum(1), [2.5, 97.5]))]
res = {}


def load(name, seed):
    M = R.build_generator(name, cfg, L, n, text)
    M.load_state_dict(load_ckpt((out if seed == 0 else S / f"seed{seed}") / "checkpoints" / name / "final.pt")["model"])
    return M.eval()


# A
Y = torch.arange(n)


@torch.no_grad()
def roll(M, mode):
    prev, r = torch.zeros(n, 0, L.input_dim), []
    for _ in range(enc.length):
        x = M._run(Y, prev)[:, -1:]
        c, f = x[..., :cd], torch.sigmoid(x[..., cd:])
        r.append(torch.cat([c, f], -1))
        h = (f > .5).float()
        cz = c * h[..., part].repeat_interleave(3, -1)
        prev = torch.cat([prev, torch.cat([cz if mode in ("coords", "both") else c, h if mode in ("flags", "both") else f], -1)], 1)
    return torch.cat(r, 1).numpy().astype(np.float32)


hits = {}
for seed in (0, 1, 2):
    M = load("signllm", seed)
    for mode in ("none", "flags", "coords", "both"):
        X = roll(M, mode)
        b = R.recognize_final(final, *enc.decode_all(X), Y.numpy()) == 0
        a = R.recognize(rec, enc.reencode(X), Y.numpy())[0] == 0
        hits.setdefault(mode, []).append((b.astype(float), a.astype(float)))
res["rollout"] = {}
for mode, h in hits.items():
    B, A = np.array([q[0] for q in h]), np.array([q[1] for q in h])
    d = B.mean(0) - np.mean([q[0] for q in hits["none"]], 0)
    res["rollout"][mode] = r = {"btB_seeds": [100 * float((q * w).sum() / w.sum()) for q in B], "btB_mean_ci": ci(B.mean(0)), "signs_B": B.sum(1).tolist(),
                                "btA_seeds": [100 * float((q * w).sum() / w.sum()) for q in A], "btA_mean_ci": ci(A.mean(0)), "gain_over_original_B": ci(d)}
    log(f"A rollout {mode}: {json.dumps(r)}")

# B
q = {k: (enc.clean(D[k].items)[..., :cd] ** 2).mean((1, 2)) for k in ("train", "validation", "test")}
lim = float(q["train"].max())
V = D["validation"]
bad = q["validation"] > lim
X = torch.from_numpy(enc.clean(V.items)).float()
y = torch.as_tensor(V.labels, dtype=torch.long)
u = np.unique(V.signers[bad], return_counts=True)
b = res["outliers"] = {"limit_train_max": lim, "validation": int(bad.sum()), "of": len(bad), "signers": {str(i): int(j) for i, j in zip(*u)},
                       "test": int((q["test"] > lim).sum()), "largest": float(q["validation"].max()), "median_validation": float(np.median(q["validation"])),
                       "sample_ids": [str(V.ids[i]) for i in np.where(bad)[0]],
                       "sd": {"train": float(enc.clean(D["train"].items)[..., :cd].std()), "validation": float(X[..., :cd].std()), "validation_without": float(X[~bad][..., :cd].std())}}
M = load("signllm", 0)
with torch.no_grad():
    o = torch.cat([M(y[i:i + 64], X[i:i + 64]) for i in range(0, len(X), 64)])
p = X[..., cd:][..., part].repeat_interleave(3, -1)[:, 1:]
E = lambda a: (((a[..., :cd] - X[:, 1:, :cd]) ** 2) * p).sum((1, 2)).numpy()
N, a, c = p.sum((1, 2)).numpy(), E(o[:, 1:]), E(X[:, :-1])
f = lambda e, k: float(e[k].sum() / N[k].sum())
every = np.ones(len(N), bool)
b["next_frame_mse"] = {"model_all": f(a, every), "copy_all": f(c, every), "model_without": f(a, ~bad), "copy_without": f(c, ~bad),
                       "model_median_clip": float(np.median(a / np.maximum(N, 1))), "copy_median_clip": float(np.median(c / np.maximum(N, 1)))}
log("B " + json.dumps(b))
G = GaussianDiffusion(1000, "x0")
k512 = np.sort(np.random.default_rng(1).choice(len(X), 512, replace=False))
ok = ~bad[k512]
Xd, yd = R.to_diff(X[k512], cd), y[k512]
e = torch.randn(Xd.shape, generator=torch.Generator().manual_seed(7))
res["val_loss_512"] = {"outliers_in_512": int((~ok).sum())}
for seed in (0, 1, 2):
    for name in ("gcdm", "gcdm_minilm", "gcdm_clip"):
        M, r = load(name, seed), {}
        with torch.no_grad():
            for t in (100, 300, 500, 700, 900):
                al = G.alphas_cumprod[t]
                xt = al.sqrt() * Xd + (1 - al).sqrt() * e
                o = torch.cat([M(xt[i:i + 64], torch.full((len(xt[i:i + 64]),), t), yd[i:i + 64]) for i in range(0, len(xt), 64)])
                l = ((o - Xd) ** 2).mean((1, 2)).numpy()
                r[t] = {"all": float(l.mean()), "without": float(l[ok].mean())}
        res["val_loss_512"][f"{name}_seed{seed}"] = {**r, "mean_all": float(np.mean([v["all"] for v in r.values()])), "mean_without": float(np.mean([v["without"] for v in r.values()]))}
        log(f"B loss {name} seed {seed}: {json.dumps(res['val_loss_512'][f'{name}_seed{seed}'])}")

# C
res["condition"] = {}
for seed in (0, 1, 2):
    for name in ("gcdm", "gcdm_minilm", "gcdm_clip"):
        with torch.no_grad():
            c = load(name, seed).cond_emb(Y)
        d = torch.cdist(c, c) + 1e9 * torch.eye(n)
        res["condition"][f"{name}_seed{seed}"] = r = {"mean_norm": float(c.norm(dim=1).mean()), "mean_nearest_distance": float(d.min(1)[0].mean())}
        log(f"C {name} seed {seed}: {json.dumps(r)}")

# D
z = np.load(out.parent / "outputs_psl_recipe" / "generated" / "gcdm.npz")
X, lab = z["x"].astype(np.float32), (z["labels"] if "labels" in z else yt)
assert (np.asarray(lab) == yt).all()
res["noise_target_test"] = {"btA": 100 * float((R.recognize(rec, enc.reencode(X), yt)[0] == 0).mean()), "btB": 100 * float((R.recognize_final(final, *enc.decode_all(X), yt) == 0).mean())}
log("D " + json.dumps(res["noise_target_test"]))
write_atomic(out / "baselines" / "review_checks.json", json.dumps(res, indent=2))
log("done")
