"""Recognizers used as back-translation evaluators (shared by recognizer_study.py,
train_final_recognizer.py and run_all.py).

Feature sets (per frame):
  psl        - PSL encoding: 89 joints x (x, y, z) + 4 mask channels
  hands      - x/y only (MediaPipe z is noisy): 7 upper-body + 42 hand joints, hand shape relative to the
               wrist (scaled by palm size), frame-to-frame velocity, 4 mask channels; no face
  hands_face - hands + 40 lip/eyebrow points
"""
import numpy as np
import torch
import torch.nn as nn

from .common import encode, present_mask, resample
from .models import BiGRUClassifier


class HandDrop:
    """Wraps the PSL augmenter: in half of the samples, hide each hand in random stretches of frames."""

    def __init__(self, base, layout, p=0.5, max_rate=0.8):
        self.base, self.layout, self.p, self.max_rate = base, layout, p, max_rate

    def __call__(self, coords, mask, length, rng):
        c, m = self.base(coords, mask, length, rng)
        if rng.random() < self.p:
            for ch, sl in ((2, self.layout.left_slice), (3, self.layout.right_slice)):
                rate = rng.uniform(0, self.max_rate)
                seeds = rng.random(length) < rate / 4                 # block starts
                drop = np.convolve(seeds.astype(float), np.ones(5), mode="same") > 0
                m[drop, ch] = 0
                c[drop, sl] = 0.0
        return c, m


class FeatureBuilder:
    """Turns fixed-length raw (L,J,3)+(L,4) into a standardised feature matrix (L,F)."""

    def __init__(self, layout, kind):
        self.layout, self.kind = layout, kind
        lo = layout
        self.body = list(range(lo.pose_slice.start, lo.pose_slice.stop))
        self.face = list(range(lo.face_slice.start, lo.face_slice.stop))
        self.lh = list(range(lo.left_slice.start, lo.left_slice.stop))
        self.rh = list(range(lo.right_slice.start, lo.right_slice.stop))
        self.mean = self.std = None

    def raw(self, c, m):
        lo = self.layout
        if self.kind == "psl":
            return None, None
        pres = present_mask(m, lo)                                    # (L,J)
        glob = self.body + self.lh + self.rh + (self.face if self.kind == "hands_face" else [])
        xy = c[:, glob, :2]                                           # (L,G,2)
        pg = pres[:, glob]
        parts, presp = [xy.reshape(len(c), -1)], [np.repeat(pg, 2, axis=1)]
        for hand in (self.lh, self.rh):                               # hand shape relative to wrist
            h = c[:, hand, :2]
            wrist = h[:, :1]
            scale = np.linalg.norm(h[:, 9] - h[:, 0], axis=-1)[:, None, None] + 1e-3
            local = (h - wrist) / scale
            parts.append(local.reshape(len(c), -1))
            presp.append(np.repeat(pres[:, hand], 2, axis=1))
        moving = self.body + self.lh + self.rh                        # velocity of body and hands
        v = np.zeros((len(c), len(moving), 2), np.float32)
        v[1:] = c[1:, moving, :2] - c[:-1, moving, :2]
        pv = np.zeros((len(c), len(moving)), bool)
        pv[1:] = pres[1:, moving] & pres[:-1, moving]
        parts.append(v.reshape(len(c), -1) * 5.0)
        presp.append(np.repeat(pv, 2, axis=1))
        return np.concatenate(parts, 1).astype(np.float32), np.concatenate(presp, 1)

    def fit(self, items, length, psl_stats):
        self.length = length
        if self.kind == "psl":
            self.mean, self.std = psl_stats
            return
        s = ss = n = 0
        for c, m in items:
            c, m = resample(c, m, length)
            x, p = self.raw(c, m)
            s = s + (x * p).sum(0)
            ss = ss + (x * x * p).sum(0)
            n = n + p.sum(0)
        n = np.maximum(n, 1)
        self.mean = (s / n).astype(np.float32)
        self.std = np.maximum(np.sqrt(np.maximum(ss / n - self.mean ** 2, 1e-8)), 1e-3).astype(np.float32)

    def __call__(self, c, m):
        if self.kind == "psl":
            return encode(c, m, self.layout, self.mean, self.std)
        x, p = self.raw(c, m)
        x = np.where(p, (x - self.mean) / self.std, 0.0)
        return np.concatenate([x, m.astype(np.float32)], 1).astype(np.float32)

    def clean(self, items):
        return np.stack([self(*resample(c, m, self.length)) for c, m in items])

    def augmented(self, items, idx, aug, rng):
        return np.stack([self(*aug(items[i][0], items[i][1], self.length, rng)) for i in idx])


class TransformerClassifier(nn.Module):
    """SPOTER-style encoder: learnable positions, 4 layers, mean pooling."""

    def __init__(self, in_dim, num_classes, d_model=128, layers=4, heads=8, ff_dim=256, dropout=0.15, max_len=256):
        super().__init__()
        self.proj = nn.Linear(in_dim, d_model)
        self.pos = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model, heads, ff_dim, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model, num_classes))

    def features(self, x):
        h = self.proj(x) + self.pos[:, :x.size(1)]
        return self.norm(self.encoder(h)).mean(1)

    def forward(self, x):
        return self.head(self.features(x))


def build_model(v, in_dim, num_classes):
    if v["model"] == "gru":
        return BiGRUClassifier(in_dim, num_classes, hidden=v["hidden"], layers=2, dropout=v["dropout"])
    return TransformerClassifier(in_dim, num_classes, d_model=v["d_model"], dropout=v["dropout"])
