"""Noise prediction on real data at two widths and with an input skip connection (added 2026-12-28).

PROTOCOL (fixed before any result; every condition is reported): PoseDiff-Gloss as in config.toml, seed 0, same data,
augmentation and optimiser, but 32 epochs (3 warm-up) instead of 126 for ALL conditions. Conditions: target eps or x0;
width d = 128 (below the frame dimension D = 271) or d = 288 (above it), feed-forward 2d; and eps, d = 128, with an
input skip: output + g(t) * x, g = linear layer on the timestep embedding, initialised at zero.
Scoring: VALIDATION labels only, final weights, 50 DDIM steps, guidance 2, sampling seed 1234; BT-A top-1 is the main score
(BT-B was trained on the validation signers and is given for information), SD of the sampled coordinates, and the target
loss by timestep on 256 validation clips. No test clip is used. Reduced budget: compare conditions only with each other.

    ..\\train_env\\Scripts\\python.exe run_width.py [--smoke]
"""
import copy
import json
import sys

import numpy as np
import torch
from torch import nn

import run_all as R
from slp.common import (Augmenter, Encoder, Layout, Logger, MemoryGuard, acquire_lock, compute_stats, keep_awake,
                        load_ckpt, load_config, load_meanings, load_splits, write_atomic)
from slp.models import BiGRUClassifier, Denoiser, GaussianDiffusion, timestep_embedding

smoke = "--smoke" in sys.argv
cfg0 = load_config()
src = cfg0["paths"]["output"]
out = src.parent / ("outputs_width_smoke" if smoke else "outputs_width")
out.mkdir(exist_ok=True)
log = Logger(out / "run_width.log")
if not acquire_lock(out / "run.lock"):
    sys.exit(3)
rt = cfg0["runtime"]
R.GUARD = MemoryGuard(log, rt["memory_pause_gb"], rt["memory_resume_gb"])
keep_awake()
torch.set_num_threads(rt["threads"])
layout = Layout(cfg0["features"])
data = load_splits(cfg0)
glosses, _ = load_meanings(cfg0)
n, cd = len(glosses), layout.coord_dim
mean, std = compute_stats(data["train"].items, layout)
enc = Encoder(layout, mean, std, cfg0["data"]["seq_len"])
cfg0["train"].update(epochs=32, warmup_epochs=3, val_every=4)
if smoke:
    data = {"train": data["train"].subset(128), "validation": data["validation"].subset(64), "test": None}
    cfg0["train"].update(epochs=2, warmup_epochs=1, val_every=1)
    cfg0["diffusion"]["sample_steps"] = 5
aug = Augmenter(cfg0["augment"], layout)
rc = cfg0["recognizer"]
rec = BiGRUClassifier(layout.input_dim, n, rc["hidden"], rc["layers"], rc["dropout"])
rec.load_state_dict(load_ckpt(src / "checkpoints" / "recognizer" / "best_val.pt")["model"])
final = R.load_final_recognizer(cfg0, src, layout, n, log)
yv = data["validation"].labels


class SkipDenoiser(Denoiser):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.gate = nn.Linear(self.d_model, a[0])
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward(self, x, t, y):
        return super().forward(x, t, y) + self.gate(timestep_embedding(t, self.d_model))[:, None] * x


vs = data["validation"].subset(256, seed=2)
Xl, yl = torch.from_numpy(enc.clean(vs.items)).float(), torch.as_tensor(vs.labels, dtype=torch.long)
Xl[..., cd:] = Xl[..., cd:] * 2 - 1
res = {}
for tag, pred, d, skip in (("eps_128", "eps", 128, 0), ("x0_128", "x0", 128, 0), ("eps_128_skip", "eps", 128, 1),
                           ("eps_288", "eps", 288, 0), ("x0_288", "x0", 288, 0)):
    f = out / f"{tag}.json"
    if f.exists():
        res[tag] = json.loads(f.read_text())
        continue
    cfg = copy.deepcopy(cfg0)
    cfg["diffusion"].update(d_model=d, ff_dim=2 * d, prediction=pred)
    dc = cfg["diffusion"]
    torch.manual_seed(0)
    model = (SkipDenoiser if skip else Denoiser)(layout.input_dim, n, d, dc["layers"], dc["heads"], 2 * d)
    diff = GaussianDiffusion(dc["timesteps"], pred)
    log(f"--- {tag}: {sum(p.numel() for p in model.parameters()):,} parameters")
    ck = R.train_generator("gcdm", out / "checkpoints" / tag, model, diff, data, enc, aug, cfg, log)
    X = R.generate("gcdm", model, diff, yv, enc, cfg, 1234, log=lambda s: None).astype(np.float32)
    ra = R.recognize(rec, enc.reencode(X), yv)[0]
    lt = {}
    with torch.no_grad():
        for t in (0, 100, 300, 500, 700, 900, 999):
            e = torch.randn(Xl.shape, generator=torch.Generator().manual_seed(7))
            a = diff.alphas_cumprod[t]
            tt = torch.full((len(Xl),), t, dtype=torch.long)
            o = torch.cat([model(a.sqrt() * Xl[s:s + 64] + (1 - a).sqrt() * e[s:s + 64], tt[s:s + 64], yl[s:s + 64]) for s in range(0, len(Xl), 64)])
            lt[t] = float(((o - (e if pred == "eps" else Xl)) ** 2).mean())
    res[tag] = r = {"parameters": sum(p.numel() for p in model.parameters()), "btA_top1": float((ra == 0).mean()), "btA_top5": float((ra < 5).mean()),
                    "btB_top1": float((R.recognize_final(final, *enc.decode_all(X), yv) == 0).mean()), "sample_sd": float(X[..., :cd].std()),
                    "clean_sd": float(enc.clean(data["validation"].items)[..., :cd].std()), "loss_by_t": lt, "train_seconds": ck["elapsed"], "history": ck["history"]}
    write_atomic(f, json.dumps(r, indent=2))
    log(f"[{tag}] " + " ".join(f"{k}={v:.4f}" for k, v in r.items() if isinstance(v, float)) + " loss_by_t " + " ".join(f"{k}:{v:.3f}" for k, v in lt.items()))
write_atomic(out / "width.json", json.dumps(res, indent=2))
log("done")
