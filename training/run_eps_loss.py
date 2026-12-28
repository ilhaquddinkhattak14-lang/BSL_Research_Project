"""Saved evidence for the full-budget noise-prediction run (added 2026-12-28; no training, validation clips only).

1. Target loss by timestep on 256 validation clips (subset seed 2, noise seed 7) for the saved eps and x0 PoseDiff-Gloss weights.
2. Dependence of the output on the condition: 60 samples with label g and 60 with label g+1 from the SAME start noise
   (50 DDIM steps, guidance 2, seed 1234); RMS difference of the coordinates, next to the SD of the samples.

    ..\\train_env\\Scripts\\python.exe run_eps_loss.py
"""
import json

import numpy as np
import torch

import run_all as R
from slp.common import Encoder, Layout, Logger, compute_stats, load_ckpt, load_config, load_meanings, load_splits, write_atomic
from slp.models import GaussianDiffusion

cfg = load_config(); out = cfg["paths"]["output"]; log = Logger(out / "baselines" / "run_eps_loss.log")
torch.set_num_threads(1)
L = Layout(cfg["features"]); D = load_splits(cfg); n = len(load_meanings(cfg)[0]); cd = L.coord_dim
m, s = compute_stats(D["train"].items, L); enc = Encoder(L, m, s, cfg["data"]["seq_len"]); dc = cfg["diffusion"]
v = D["validation"].subset(256, seed=2)
X = torch.from_numpy(enc.clean(v.items)).float(); X[..., cd:] = X[..., cd:] * 2 - 1
y = torch.as_tensor(v.labels, dtype=torch.long); e = torch.randn(X.shape, generator=torch.Generator().manual_seed(7)); res = {}
for pred, p in (("eps", out.parent / "outputs_psl_recipe"), ("x0", out)):
    model = R.build_generator("gcdm", cfg, L, n, None); model = model[0] if isinstance(model, tuple) else model
    model.load_state_dict(load_ckpt(p / "checkpoints" / "gcdm" / "final.pt")["model"]); model.eval()
    diff = GaussianDiffusion(dc["timesteps"], pred); lt = {}
    with torch.no_grad():
        for t in (0, 50, 100, 200, 300, 500, 700, 900, 999):
            a = diff.alphas_cumprod[t]; tt = torch.full((64,), t, dtype=torch.long)
            o = torch.cat([model(a.sqrt() * X[i:i + 64] + (1 - a).sqrt() * e[i:i + 64], tt, y[i:i + 64]) for i in range(0, 256, 64)])
            lt[t] = float(((o - (e if pred == "eps" else X)) ** 2).mean())
    g = torch.arange(n); S = [diff.sample(model, q, enc.length, L.input_dim, dc["sample_steps"], dc["guidance"], torch.Generator().manual_seed(1234))[..., :cd] for q in (g, (g + 1) % n)]
    res[pred] = {"loss_by_t": lt, "rms_difference_between_labels": float(((S[0] - S[1]) ** 2).mean() ** .5), "sd_samples": float(S[0].std())}
    log(f"{pred}: {json.dumps(res[pred])}")
write_atomic(out / "baselines" / "eps_loss.json", json.dumps(res, indent=2)); log("done")
