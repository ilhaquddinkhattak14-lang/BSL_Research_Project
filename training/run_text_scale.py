"""Control for the comparison of learned codes and text embeddings (added 2026-12-28, after an internal review).

In the original runs the learned code has a norm of about 11, whereas the projected text embedding is not normalised and is
about 14 times smaller. Lower label recovery could thus come from a weak condition signal and not from the text encoder.

PROTOCOL (fixed before any result; every condition is reported): PoseDiff exactly as in config.toml with 126 epochs, seed 0,
final weights, guidance 2, sampling seed 1234, scored on the same 1,399 test labels and on the validation labels. Conditions:
  minilm_norm  MiniLM embedding, projection as before, then LayerNorm without parameters (norm sqrt(128), as a learned code)
  clip_norm    the same with CLIP
  random       a fixed random unit vector of 384 values per sign through the ORIGINAL projection without normalisation:
               no meaning and no similar pairs, but the original weak scale

    ..\\train_env\\Scripts\\python.exe -u run_text_scale.py [--smoke]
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
from slp.models import BiGRUClassifier, Denoiser, GaussianDiffusion

smoke = "--smoke" in sys.argv
cfg = load_config()
src = cfg["paths"]["output"]
out = src.parent / ("outputs_smoke/textscale" if smoke else "outputs_textscale")
out.mkdir(parents=True, exist_ok=True)
log = Logger(out / "run_text_scale.log")
if not acquire_lock(out / "run.lock"):
    sys.exit(3)
rt = cfg["runtime"]
R.GUARD = MemoryGuard(log, rt["memory_pause_gb"], rt["memory_resume_gb"])
keep_awake()
torch.set_num_threads(rt["threads"])
L = Layout(cfg["features"])
data = load_splits(cfg)
gl, en = load_meanings(cfg)
n = len(gl)
text = R.text_embeddings(cfg, en, log)
r = np.random.default_rng(0).normal(size=(n, 384)).astype(np.float32)
text["random"] = r / np.linalg.norm(r, axis=1, keepdims=True)
mean, std = compute_stats(data["train"].items, L)
enc = Encoder(L, mean, std, cfg["data"]["seq_len"])
if smoke:
    data = {"train": data["train"].subset(900), "validation": data["validation"].subset(64), "test": data["test"].subset(120)}
    cfg["train"].update(epochs=2, warmup_epochs=1, val_every=1)
    cfg["diffusion"]["sample_steps"] = 5
aug = Augmenter(cfg["augment"], L)
rc = cfg["recognizer"]
rec = BiGRUClassifier(L.input_dim, n, rc["hidden"], rc["layers"], rc["dropout"])
rec.load_state_dict(load_ckpt(src / "checkpoints" / "recognizer" / "best_val.pt")["model"])
final = R.load_final_recognizer(cfg, src, L, n, log)
ref = R.real_reference(data, enc, rec, cfg, log)
res = {}
for tag, table, norm in (("minilm_norm", "minilm", 1), ("clip_norm", "clip", 1), ("random", "random", 0)):
    f = out / f"{tag}.json"
    if f.exists():
        res[tag] = json.loads(f.read_text(encoding="utf-8"))
        continue
    dc = cfg["diffusion"]
    torch.manual_seed(0)
    M = Denoiser(L.input_dim, n, dc["d_model"], dc["layers"], dc["heads"], dc["ff_dim"], text_table=text[table])
    if norm:
        M.text_proj.append(nn.LayerNorm(dc["d_model"], elementwise_affine=False))
    diff = GaussianDiffusion(dc["timesteps"], dc["prediction"])
    log(f"--- {tag}")
    ck = R.train_generator("gcdm", out / "checkpoints" / tag, M, diff, data, enc, aug, copy.deepcopy(cfg), log)
    M.eval()
    with torch.no_grad():
        c = M.cond_emb(torch.arange(n))
        d = torch.cdist(c, c) + 1e9 * torch.eye(n)
    r = {"condition_norm": float(c.norm(dim=1).mean()), "nearest_distance": float(d.min(1)[0].mean())}
    for split in ("validation", "test"):
        y = data[split].labels
        X = R.generate("gcdm", M, diff, y, enc, cfg, cfg["evaluation"]["seed"], log=lambda s: None).astype(np.float32)
        r[split] = {"btA": float((R.recognize(rec, enc.reencode(X), y)[0] == 0).mean()), "btB": float((R.recognize_final(final, *enc.decode_all(X), y) == 0).mean())}
        if split == "test":
            (out / "generated").mkdir(exist_ok=True)
            np.savez(out / "generated" / f"{tag}.npz", x=X.astype(np.float16), labels=y)
            r["metrics"] = R.evaluate(tag, X, data, enc, rec, ref, cfg, gl, final)
    res[tag] = {**r, "train_seconds": ck["elapsed"], "history": ck["history"]}
    write_atomic(f, json.dumps(res[tag], indent=2))
    log(f"[{tag}] {json.dumps({k: v for k, v in r.items() if k != 'metrics'})}")
write_atomic(out / "textscale.json", json.dumps(res, indent=2))
log("done")
