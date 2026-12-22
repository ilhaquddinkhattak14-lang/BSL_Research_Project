"""Shared data, feature and training utilities for the BSL sign-production comparison.

Joint selection, mirroring, nearest-frame resampling, standardisation, encoding,
augmentation and the learning-rate schedule are taken from the PSL training code
(psl_rerun/training/psl/features.py, augment.py, data.py, train.py) so that BSL is
trained the same way.
"""
import csv
import ctypes
import gc
import json
import math
import os
import sys
import time
import tomllib
from pathlib import Path

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]          # training/
HAND_POINTS = 21
MASK_PARTS = ("pose", "face", "left_hand", "right_hand")
SPLITS = {"train": "train_h5", "validation": "val_h5", "test": "test_h5"}

# --------------------------------------------------------------------------- config

def load_config(path=None):
    path = Path(path or ROOT / "config.toml")
    cfg = tomllib.loads(path.read_text(encoding="utf-8"))
    cfg["paths"] = {k: (ROOT / v).resolve() for k, v in cfg["paths"].items()}
    return cfg


class Logger:
    def __init__(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(path, "a", encoding="utf-8")

    def __call__(self, msg):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        self.f.write(line + "\n")
        self.f.flush()


# --------------------------------------------------------------------------- crash safety

class _MemStatus(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def free_memory_gb():
    """(available physical RAM, available commit = RAM + page file) in GB. Windows only."""
    if sys.platform != "win32":
        return float("inf"), float("inf")
    st = _MemStatus()
    st.dwLength = ctypes.sizeof(_MemStatus)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
    return st.ullAvailPhys / 2 ** 30, st.ullAvailPageFile / 2 ** 30


class MemoryGuard:
    """Pauses training when the machine runs low on memory instead of letting it crash.

    Checked every `every` batches. Below `pause_gb` (free RAM or free commit) it frees
    Python garbage and waits until both are above `resume_gb` again.
    """

    def __init__(self, log, pause_gb=1.0, resume_gb=1.5, every=10):
        self.log, self.pause_gb, self.resume_gb, self.every, self.n = log, pause_gb, resume_gb, every, 0

    def check(self, force=False):
        self.n += 1
        if not force and self.n % self.every:
            return
        ram, commit = free_memory_gb()
        if min(ram, commit) >= self.pause_gb:
            return
        gc.collect()
        ram, commit = free_memory_gb()
        if min(ram, commit) >= self.pause_gb:
            return
        self.log(f"  [memory] LOW: free RAM {ram:.2f} GB, free commit {commit:.2f} GB - pausing until both "
                 f"> {self.resume_gb} GB (close other programs to continue sooner)")
        t0 = last = time.time()
        while min(free_memory_gb()) < self.resume_gb:
            time.sleep(15)
            if time.time() - last > 600:
                ram, commit = free_memory_gb()
                self.log(f"  [memory] still waiting: free RAM {ram:.2f} GB, free commit {commit:.2f} GB")
                last = time.time()
        ram, commit = free_memory_gb()
        self.log(f"  [memory] resumed after {(time.time() - t0) / 60:.1f} min: free RAM {ram:.2f} GB, "
                 f"free commit {commit:.2f} GB")


def keep_awake():
    """Stop Windows from sleeping while this process runs (the screen may still turn off)."""
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)   # CONTINUOUS | SYSTEM_REQUIRED


def _pid_alive(pid):
    if sys.platform != "win32":
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False
    h = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)      # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return False
    code = ctypes.c_ulong()
    ok = ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code))
    ctypes.windll.kernel32.CloseHandle(h)
    return bool(ok) and code.value == 259                             # STILL_ACTIVE


def acquire_lock(path):
    """Single-instance lock. Returns False if another live run holds it."""
    if path.exists():
        try:
            pid = int(json.loads(path.read_text(encoding="utf-8"))["pid"])
            if pid != os.getpid() and _pid_alive(pid):
                return False
        except (ValueError, KeyError, OSError):
            pass
    write_atomic(path, json.dumps({"pid": os.getpid(), "started": time.strftime("%Y-%m-%d %H:%M:%S")}))
    return True


def write_atomic(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


# --------------------------------------------------------------------------- features (PSL)

POSE_MIRROR = {0: 0, 1: 4, 2: 5, 3: 6, 4: 1, 5: 2, 6: 3, 7: 8, 8: 7, 9: 10, 10: 9,
               11: 12, 12: 11, 13: 14, 14: 13, 15: 16, 16: 15, 17: 18, 18: 17,
               19: 20, 20: 19, 21: 22, 22: 21, 23: 24, 24: 23, 25: 26, 26: 25,
               27: 28, 28: 27, 29: 30, 30: 29, 31: 32, 32: 31}
_FACE_PAIRS = [(61, 291), (146, 375), (91, 321), (181, 405), (84, 314), (17, 17), (0, 0),
               (37, 267), (39, 269), (40, 270), (185, 409),
               (46, 276), (53, 283), (52, 282), (65, 295), (55, 285), (70, 300),
               (63, 293), (105, 334), (66, 296), (107, 336)]
FACE_MIRROR = {}
for _a, _b in _FACE_PAIRS:
    FACE_MIRROR[_a] = _b
    FACE_MIRROR[_b] = _a

HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
              (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18),
              (18, 19), (19, 20), (0, 17)]
POSE_EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]


class Layout:
    """Which joints are used and how they map to the four mask channels (PSL layout)."""

    def __init__(self, fcfg):
        self.pose_idx = list(fcfg["pose_points"])
        self.face_idx = list(fcfg["face_points"])
        parts = [0] * len(self.pose_idx) + [1] * len(self.face_idx) + [2] * HAND_POINTS + [3] * HAND_POINTS
        self.part_of_joint = np.asarray(parts, dtype=np.int64)
        self.num_joints = len(parts)
        self.coord_dim = self.num_joints * 3
        self.input_dim = self.coord_dim + len(MASK_PARTS)
        self.pose_slice = slice(0, len(self.pose_idx))
        self.face_slice = slice(self.pose_slice.stop, self.pose_slice.stop + len(self.face_idx))
        self.left_slice = slice(self.face_slice.stop, self.face_slice.stop + HAND_POINTS)
        self.right_slice = slice(self.left_slice.stop, self.left_slice.stop + HAND_POINTS)

    def select(self, pose, face, left, right, mask):
        coords = np.concatenate([pose[:, self.pose_idx], face[:, self.face_idx], left, right],
                                axis=1).astype(np.float32)
        return coords, np.asarray(mask, dtype=np.uint8)

    def mirror_permutation(self):
        perm = [self.pose_idx.index(POSE_MIRROR[i]) for i in self.pose_idx]
        off = self.face_slice.start
        perm += [off + self.face_idx.index(FACE_MIRROR[i]) for i in self.face_idx]
        perm += list(range(self.right_slice.start, self.right_slice.stop))
        perm += list(range(self.left_slice.start, self.left_slice.stop))
        return np.asarray(perm, dtype=np.int64)

    def edges(self):
        """Skeleton edges for drawing (pose + both hands)."""
        out = [(self.pose_idx.index(a), self.pose_idx.index(b)) for a, b in POSE_EDGES]
        for sl in (self.left_slice, self.right_slice):
            out += [(sl.start + a, sl.start + b) for a, b in HAND_EDGES]
        return out

    def graph_edges(self):
        """Anatomical graph for the GNN: drawing edges + wrist-hand links + face contours."""
        e = list(self.edges())
        p = self.pose_idx.index
        e += [(p(15), self.left_slice.start), (p(16), self.right_slice.start)]   # wrist -> hand root
        e += [(p(0), p(11)), (p(0), p(12))]                                       # nose -> shoulders
        f0 = self.face_slice.start
        lips = list(range(f0, f0 + 20))                                           # outer-lip ring
        e += [(lips[i], lips[(i + 1) % 20]) for i in range(20)]
        for start in (f0 + 20, f0 + 30):                                          # two eyebrows
            e += [(start + i, start + i + 1) for i in range(9)]
        e += [(p(0), f0), (p(0), f0 + 20), (p(0), f0 + 30)]                      # nose -> face parts
        return e


def resample(coords, mask, length, speed=1.0):
    """Nearest-frame resampling to `length` frames (PSL); never blends missing frames."""
    T = len(coords)
    centre = (T - 1) / 2.0
    span = (T - 1) * speed
    pos = centre + np.linspace(-0.5, 0.5, length) * span
    idx = np.clip(np.rint(pos), 0, T - 1).astype(np.int64)
    return coords[idx].copy(), mask[idx].copy()


def present_mask(mask, layout):
    return mask[:, layout.part_of_joint].astype(bool)


def encode(coords, mask, layout, mean, std):
    """(L,J,3)+(L,4) -> (L, coord_dim+4): standardised coords, missing joints exactly 0."""
    L = len(coords)
    x = (coords.reshape(L, -1) - mean) / std
    pres = np.repeat(present_mask(mask, layout), 3, axis=1)
    x = np.where(pres, x, 0.0)
    return np.concatenate([x, mask.astype(np.float32)], axis=1).astype(np.float32)


def decode(x, layout, mean, std):
    """Inverse of `encode`; mask channels (in [0,1]) thresholded at 0.5."""
    L = len(x)
    mask = (x[:, layout.coord_dim:] > 0.5).astype(np.uint8)
    coords = x[:, :layout.coord_dim] * std + mean
    pres = np.repeat(present_mask(mask, layout), 3, axis=1)
    coords = np.where(pres, coords, 0.0).reshape(L, layout.num_joints, 3)
    return coords.astype(np.float32), mask


class Augmenter:
    """PSL keypoint augmentation (training only)."""

    def __init__(self, acfg, layout):
        self.cfg, self.layout = acfg, layout

    def __call__(self, coords, mask, length, rng):
        a = self.cfg
        T = len(coords)
        if a["frame_drop_max"] > 0 and T > 4:
            keep = rng.random(T) >= rng.uniform(0, a["frame_drop_max"])
            if keep.sum() >= 2:
                coords, mask = coords[keep], mask[keep]
        c, m = resample(coords, mask, length, rng.uniform(*a["speed"]))
        theta = np.deg2rad(rng.uniform(-a["rotation_deg"], a["rotation_deg"]))
        rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]], dtype=np.float32)
        s = rng.uniform(*a["scale"])
        shift = rng.uniform(-a["shift"], a["shift"], 2).astype(np.float32)
        c[..., :2] = (c[..., :2] @ rot.T) * s + shift
        c[..., 2] *= s
        c += rng.normal(0, a["noise_std"], c.shape).astype(np.float32)
        c[~present_mask(m, self.layout)] = 0.0
        return c, m


# --------------------------------------------------------------------------- dataset

def _s(v):
    return v.decode() if isinstance(v, bytes) else str(v)


def build_cache(cfg, layout, log):
    path = cfg["paths"]["cache"]
    if path.exists():
        return
    perm = layout.mirror_permutation()
    canon = cfg["features"].get("canonical_right_hand", True)
    coords_l, mask_l, meta = [], [], []
    for split, key in SPLITS.items():
        with h5py.File(cfg["paths"][key], "r") as f:
            for sid in sorted(f["samples"].keys()):
                g = f["samples"][sid]
                c, m = layout.select(g["pose"][()], g["face"][()], g["left_hand"][()],
                                     g["right_hand"][()], g["detection_mask"][()])
                dom = _s(g.attrs["dominant_hand"])
                if canon and dom == "L":
                    c = c.copy()
                    c[..., 0] *= -1
                    c = c[:, perm]
                    m = m[:, [0, 1, 3, 2]]
                c[~present_mask(m, layout)] = 0.0
                if not np.isfinite(c).all():
                    raise ValueError(f"non-finite coordinates in {sid}")
                coords_l.append(c)
                mask_l.append(m)
                meta.append((sid, split, int(g.attrs["label_id"]), int(g.attrs["signer"]), dom, len(c)))
        log(f"  cache: read {split}")
    lengths = np.array([m[5] for m in meta])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    with open(tmp, "wb") as fh:
        np.savez(fh, coords=np.concatenate(coords_l), mask=np.concatenate(mask_l),
                 offsets=np.concatenate([[0], np.cumsum(lengths)]),
                 sample_id=np.array([m[0] for m in meta]), split=np.array([m[1] for m in meta]),
                 label=np.array([m[2] for m in meta]), signer=np.array([m[3] for m in meta]),
                 dominant=np.array([m[4] for m in meta]), canonical_right_hand=np.array(canon))
    tmp.replace(path)
    log(f"  cache: {len(meta)} samples, {int(lengths.sum())} frames -> {path.name}")


class Split:
    def __init__(self, items, labels, signers, ids):
        self.items, self.labels, self.signers, self.ids = items, np.asarray(labels), np.asarray(signers), list(ids)

    def __len__(self):
        return len(self.items)

    def subset(self, n, seed=0):
        if n is None or n >= len(self):
            return self
        idx = np.sort(np.random.default_rng(seed).choice(len(self), n, replace=False))
        return Split([self.items[i] for i in idx], self.labels[idx], self.signers[idx], [self.ids[i] for i in idx])


def load_splits(cfg):
    z = np.load(cfg["paths"]["cache"])
    coords, mask, off = z["coords"], z["mask"], z["offsets"]
    out = {}
    for split in SPLITS:
        sel = np.where(z["split"] == split)[0]
        items = [(coords[off[i]:off[i + 1]], mask[off[i]:off[i + 1]]) for i in sel]
        out[split] = Split(items, z["label"][sel], z["signer"][sel], z["sample_id"][sel])
    return out


def load_meanings(cfg):
    with open(cfg["paths"]["meanings"], encoding="utf-8") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: int(r["label_id"]))
    return [r["gloss"] for r in rows], [r["english"] for r in rows]


def compute_stats(items, layout):
    """Per-coordinate mean/std over detected joints of the training items (PSL)."""
    s = np.zeros(layout.coord_dim)
    ss = np.zeros(layout.coord_dim)
    n = np.zeros(layout.coord_dim)
    for c, m in items:
        pres = np.repeat(present_mask(m, layout), 3, axis=1)
        x = c.reshape(len(c), -1).astype(np.float64)
        s += (x * pres).sum(0)
        ss += (x * x * pres).sum(0)
        n += pres.sum(0)
    n = np.maximum(n, 1)
    mean = s / n
    std = np.maximum(np.sqrt(np.maximum(ss / n - mean ** 2, 1e-8)), 1e-3)
    return mean.astype(np.float32), std.astype(np.float32)


class Encoder:
    def __init__(self, layout, mean, std, length):
        self.layout, self.mean, self.std, self.length = layout, mean, std, length

    def clean(self, items):
        out = np.zeros((len(items), self.length, self.layout.input_dim), np.float32)
        for i, (c, m) in enumerate(items):
            c, m = resample(c, m, self.length)
            out[i] = encode(c, m, self.layout, self.mean, self.std)
        return out

    def augmented(self, items, idxs, aug, rng):
        out = np.zeros((len(idxs), self.length, self.layout.input_dim), np.float32)
        for k, i in enumerate(idxs):
            c, m = aug(items[i][0], items[i][1], self.length, rng)
            out[k] = encode(c, m, self.layout, self.mean, self.std)
        return out

    def decode_all(self, X):
        dec = [decode(x, self.layout, self.mean, self.std) for x in X]
        return np.stack([d[0] for d in dec]), np.stack([d[1] for d in dec])

    def reencode(self, X):
        """Generated (N,L,D) in encoded space with mask in [0,1] -> exactly what real data looks like."""
        out = np.zeros_like(X, dtype=np.float32)
        for i, x in enumerate(X):
            c, m = decode(x, self.layout, self.mean, self.std)
            out[i] = encode(c, m, self.layout, self.mean, self.std)
        return out


# --------------------------------------------------------------------------- training helpers

def lr_at(epoch, epochs, base, warmup):
    """Linear warm-up then cosine decay (PSL)."""
    if epoch < warmup:
        return base * (epoch + 1) / warmup
    p = (epoch - warmup) / max(1, epochs - warmup)
    return base * 0.5 * (1 + math.cos(math.pi * p))


def batches(n, bs, rng):
    perm = rng.permutation(n)
    return [perm[i:i + bs] for i in range(0, n, bs)]


def save_ckpt(path, state, keep_prev=False):
    """Atomic save (write temp file, then rename). keep_prev keeps the previous file as *.prev."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    if keep_prev and path.exists():
        path.replace(path.with_suffix(".prev"))
    tmp.replace(path)


def load_ckpt(path):
    """Load a checkpoint; if it is missing or damaged, fall back to the *.prev copy."""
    for p in (path, path.with_suffix(".prev")):
        if p.exists():
            try:
                return torch.load(p, map_location="cpu", weights_only=False)
            except Exception as e:                       # damaged file (e.g. power loss)
                print(f"WARNING: could not read {p}: {e}", flush=True)
    return None


class Resumable:
    """Epoch-loop helper: restores model/optimiser/epoch/elapsed/history from last.pt."""

    def __init__(self, run_dir, model, opt, save_every, log):
        self.dir, self.model, self.opt, self.save_every, self.log = run_dir, model, opt, save_every, log
        self.start, self.elapsed, self.extra = 0, 0.0, {}
        ck = load_ckpt(run_dir / "last.pt")
        if ck is not None:
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["opt"])
            self.start, self.elapsed, self.extra = ck["epoch"], ck["elapsed"], ck.get("extra", {})
            log(f"  resumed {run_dir.name} at epoch {self.start}")
        self.t0 = time.time()

    def total_elapsed(self):
        return self.elapsed + (time.time() - self.t0)

    def end_epoch(self, epoch, epochs):
        if (epoch + 1) % self.save_every == 0 or epoch + 1 == epochs:
            save_ckpt(self.dir / "last.pt", {"model": self.model.state_dict(), "opt": self.opt.state_dict(),
                                             "epoch": epoch + 1, "elapsed": self.total_elapsed(),
                                             "extra": self.extra}, keep_prev=True)
