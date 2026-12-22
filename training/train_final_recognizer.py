"""Train the final back-translation recognizer: the ensemble chosen in recognizer_study.py, retrained on
the training + validation signers (15 signers) for a fixed number of epochs. Test signers are never used.

Crash-safe like run_all.py: checkpoint every epoch, resumes from the last one, pauses when memory is low,
and only one copy can run at a time (exit code 3 if another is running).

  ..\\train_env\\Scripts\\python.exe train_final_recognizer.py [--threads 3]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from recognizer_study import VARIANTS                                                     # noqa: E402
from slp.common import (Augmenter, Layout, Logger, MemoryGuard, Resumable, acquire_lock,  # noqa: E402
                        batches, compute_stats, keep_awake, load_ckpt, load_config, load_splits, lr_at,
                        save_ckpt)
from slp.recognition import FeatureBuilder, HandDrop, build_model                         # noqa: E402


def train_member(name, items, labels, signers, layout, cfg, epochs, out, log, guard):
    run_dir = out / name
    final = run_dir / "final.pt"
    if final.exists():
        log(f"[{name}] already trained - skipping")
        return
    v, rc = VARIANTS[name], cfg["recognizer"]
    fb = FeatureBuilder(layout, v["features"])
    fb.fit(items, cfg["data"]["seq_len"], compute_stats(items, layout))
    aug = Augmenter(cfg["augment"], layout)
    if v.get("hand_drop"):
        aug = HandDrop(aug, layout)
    model = build_model(v, len(fb.mean) + 4, 60)
    opt = torch.optim.AdamW(model.parameters(), lr=rc["lr"], weight_decay=rc["weight_decay"])
    r = Resumable(run_dir, model, opt, 1, log)
    y = torch.as_tensor(labels, dtype=torch.long)
    log(f"[{name}] {len(items)} clips, signers {sorted(set(signers.tolist()))}, epochs {epochs}, "
        f"starting at epoch {r.start}")
    for epoch in range(r.start, epochs):
        t0 = time.time()
        for g in opt.param_groups:
            g["lr"] = lr_at(epoch, epochs, rc["lr"], 3)
        rng = np.random.default_rng(3000 + epoch)
        torch.manual_seed(3000 + epoch)
        model.train()
        tot = nb = 0
        for idx in batches(len(items), rc["batch_size"], rng):
            guard.check()
            x = torch.from_numpy(fb.augmented(items, idx, aug, rng))
            loss = F.cross_entropy(model(x), y[idx], label_smoothing=rc["label_smoothing"])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item()
            nb += 1
        log(f"[{name}] epoch {epoch + 1}/{epochs} loss {tot / nb:.4f} {time.time() - t0:.0f}s")
        r.end_epoch(epoch, epochs)
    save_ckpt(final, {"model": model.state_dict(), "variant": v, "feat_mean": fb.mean, "feat_std": fb.std,
                      "epochs": epochs, "signers": sorted(set(signers.tolist())), "elapsed": r.total_elapsed()})
    log(f"[{name}] done in {r.total_elapsed() / 3600:.2f} h -> {final}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--smoke", action="store_true", help="200 clips, 2 epochs, separate output folder")
    args = ap.parse_args()
    cfg = load_config()
    fc = cfg["final_recognizer"]
    out = cfg["paths"]["smoke_output" if args.smoke else "output"] / "checkpoints" / "final_recognizer"
    out.mkdir(parents=True, exist_ok=True)
    log = Logger(out.parent.parent / "logs" / "final_recognizer.log")
    if not acquire_lock(out / "run.lock"):
        log("=== another train_final_recognizer is running - exiting (code 3)")
        sys.exit(3)
    keep_awake()
    torch.set_num_threads(args.threads)
    guard = MemoryGuard(log)
    layout = Layout(cfg["features"])
    data = load_splits(cfg)
    if "test" in fc["train_splits"]:
        raise SystemExit("the test split must not be used to train the evaluator")
    items = [it for s in fc["train_splits"] for it in data[s].items]
    labels = np.concatenate([data[s].labels for s in fc["train_splits"]])
    signers = np.concatenate([data[s].signers for s in fc["train_splits"]])
    epochs = fc["epochs"]
    if args.smoke:
        keep = np.random.default_rng(0).choice(len(items), 200, replace=False)
        items, labels, signers, epochs = [items[i] for i in keep], labels[keep], signers[keep], 2
    log(f"=== final recognizer: members {fc['members']}, splits {fc['train_splits']}")
    for name in fc["members"]:
        train_member(name, items, labels, signers, layout, cfg, epochs, out, log, guard)
    if all((out / n / "final.pt").exists() and load_ckpt(out / n / "final.pt") for n in fc["members"]):
        log("=== final recognizer complete")


if __name__ == "__main__":
    main()
