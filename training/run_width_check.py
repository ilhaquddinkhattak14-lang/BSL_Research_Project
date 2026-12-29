"""Target loss by timestep for the five conditions of run_width.py, with and without the validation clips outside the training
range (see run_review_checks.py). Same 256 clips, noise and steps as run_width.py. No training (added 2026-12-29).

    ..\\train_env\\Scripts\\python.exe run_width_check.py
"""
import json

import numpy as np
import torch
from torch import nn

from slp.common import Encoder, Layout, Logger, compute_stats, load_ckpt, load_config, load_splits, write_atomic
from slp.models import Denoiser, GaussianDiffusion, timestep_embedding

torch.set_num_threads(1)
cfg = load_config()
out = cfg["paths"]["output"].parent / "outputs_width"
log = Logger(out / "run_width_check.log")
L = Layout(cfg["features"])
D = load_splits(cfg)
cd, dc = L.coord_dim, cfg["diffusion"]
enc = Encoder(L, *compute_stats(D["train"].items, L), cfg["data"]["seq_len"])
lim = json.loads((cfg["paths"]["output"] / "baselines" / "review_checks.json").read_text())["outliers"]["limit_train_max"]


class SkipDenoiser(Denoiser):                                       # as in run_width.py
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.gate = nn.Linear(self.d_model, a[0])

    def forward(self, x, t, y):
        return super().forward(x, t, y) + self.gate(timestep_embedding(t, self.d_model))[:, None] * x


vs = D["validation"].subset(256, seed=2)
X, y = torch.from_numpy(enc.clean(vs.items)).float(), torch.as_tensor(vs.labels, dtype=torch.long)
ok = ((X[..., :cd] ** 2).mean((1, 2)) <= lim).numpy()
X[..., cd:] = X[..., cd:] * 2 - 1
res = {"clips": len(ok), "outside_training_range": int((~ok).sum())}
G = GaussianDiffusion(1000, "eps")
for tag, pred, d in (("eps_128", "eps", 128), ("x0_128", "x0", 128), ("eps_128_skip", "eps", 128), ("eps_288", "eps", 288), ("x0_288", "x0", 288)):
    M = (SkipDenoiser if "skip" in tag else Denoiser)(L.input_dim, 60, d, dc["layers"], dc["heads"], 2 * d)
    M.load_state_dict(load_ckpt(out / "checkpoints" / tag / "final.pt")["model"])
    M.eval()
    r = {}
    with torch.no_grad():
        for t in (0, 100, 300, 500, 700, 900, 999):
            e = torch.randn(X.shape, generator=torch.Generator().manual_seed(7))
            a = G.alphas_cumprod[t]
            xt = a.sqrt() * X + (1 - a).sqrt() * e
            o = torch.cat([M(xt[s:s + 64], torch.full((len(xt[s:s + 64]),), t), y[s:s + 64]) for s in range(0, len(X), 64)])
            l = ((o - (e if pred == "eps" else X)) ** 2).mean((1, 2)).numpy()
            r[t] = {"all": float(l.mean()), "without": float(l[ok].mean())}
    res[tag] = r
    log(f"{tag}: " + " ".join(f"{t}:{v['all']:.3f}/{v['without']:.3f}" for t, v in r.items()))
write_atomic(out / "width_check.json", json.dumps(res, indent=2))
