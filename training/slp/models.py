"""The five G2 PSL sign-production models, adapted to word-level BdSLW60, plus the
back-translation recognizer.

  gcdm         GCDM (Tang et al., TOMM 2025): gloss-conditioned DDPM over pose sequences.
               BdSLW60 is word level, so the gloss sequence is a single gloss and the gloss
               encoder reduces to a learned gloss embedding (the PSL label-conditioned denoiser).
  gcdm_minilm  Same denoiser; condition = frozen all-MiniLM-L6-v2 embedding of the English meaning.
  gcdm_clip    Same denoiser; condition = frozen CLIP ViT-B/32 text embedding of the English meaning.
  gnn_lstm     Neural Sign Actors-inspired (Baltatzis et al., CVPR 2024): LSTM over time plus graph
               convolutions over an anatomical skeleton graph; deterministic regression.
  signllm      SignLLM-inspired (Fang et al., ICCVW 2025): causal Transformer that writes the pose
               sequence autoregressively after a gloss prompt token; deterministic.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32) / half)
    args = t.float()[:, None] * freqs[None]
    return torch.cat([torch.sin(args), torch.cos(args)], dim=1)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# --------------------------------------------------------------------------- GCDM family

class Denoiser(nn.Module):
    """PSL label-conditioned Transformer denoiser; optionally conditioned on frozen text embeddings."""

    def __init__(self, in_dim, num_classes, d_model=128, layers=4, heads=4, ff_dim=256,
                 dropout=0.0, max_len=256, text_table=None):
        super().__init__()
        self.num_classes, self.d_model = num_classes, d_model
        self.proj = nn.Linear(in_dim, d_model)
        self.pos = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.time_mlp = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        if text_table is None:
            self.label_emb = nn.Embedding(num_classes + 1, d_model)       # last index = "no condition"
        else:
            tt = torch.as_tensor(np.asarray(text_table), dtype=torch.float32)
            self.register_buffer("text_table", tt)                         # frozen encoder output
            self.text_proj = nn.Sequential(nn.Linear(tt.shape[1], d_model), nn.SiLU(), nn.Linear(d_model, d_model))
            self.null_emb = nn.Parameter(torch.zeros(d_model))
        layer = nn.TransformerEncoderLayer(d_model, heads, ff_dim, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, in_dim))

    def cond_emb(self, y):
        if hasattr(self, "label_emb"):
            return self.label_emb(y)
        null = y == self.num_classes
        e = self.text_proj(self.text_table[y.clamp(max=self.num_classes - 1)])
        return torch.where(null[:, None], self.null_emb.expand_as(e), e)

    def forward(self, x, t, y):
        cond = self.time_mlp(timestep_embedding(t, self.d_model)) + self.cond_emb(y)
        h = self.proj(x) + self.pos[:, :x.size(1)] + cond[:, None]
        return self.out(self.encoder(h))


class GaussianDiffusion:
    """Cosine-schedule DDPM, DDIM + classifier-free guidance (PSL).

    prediction="eps" is the PSL recipe: the denoiser predicts the added noise. With a 128-wide
    denoiser and 271-value frames that cannot work - the noise does not fit through the 128-wide
    layer, eps-MSE stalls at ~0.54 even at t=999 (where eps is almost exactly the input), the
    label is ignored and samples are noise clamped at +-6 (the PSL run had the same failure:
    nearest real video was the same sign for 0.1% of samples, chance level).
    prediction="x0" (as in MDM, Tevet et al. ICLR 2023) predicts the clean sequence, which lies on
    a low-dimensional manifold and fits through the same denoiser.
    """

    def __init__(self, timesteps=1000, prediction="eps"):
        if prediction not in ("eps", "x0"):
            raise ValueError(f"unknown prediction {prediction!r}")
        self.prediction = prediction
        self.T = timesteps
        s = 0.008
        t = torch.arange(timesteps + 1, dtype=torch.float64) / timesteps
        f = torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2
        ac = (f / f[0])[1:]
        betas = (1 - ac / torch.cat([torch.ones(1, dtype=ac.dtype), ac[:-1]])).clamp(max=0.999)
        self.alphas_cumprod = torch.cumprod(1 - betas, 0).float()

    def loss(self, model, x0, y, label_dropout, generator=None):
        b = x0.size(0)
        t = torch.randint(0, self.T, (b,), generator=generator)
        noise = torch.randn(x0.shape, generator=generator)
        a = self.alphas_cumprod[t][:, None, None]
        xt = a.sqrt() * x0 + (1 - a).sqrt() * noise
        if label_dropout > 0:
            drop = torch.rand(b, generator=generator) < label_dropout
            y = torch.where(drop, torch.full_like(y, model.num_classes), y)
        return F.mse_loss(model(xt, t, y), noise if self.prediction == "eps" else x0)

    @torch.no_grad()
    def sample(self, model, y, length, dim, steps=50, guidance=2.0, generator=None, clip=6.0):
        b = y.size(0)
        x = torch.randn(b, length, dim, generator=generator)
        null = torch.full_like(y, model.num_classes)
        ts = torch.linspace(self.T - 1, 0, steps).round().long()
        for i, t in enumerate(ts):
            tt = torch.full((b,), int(t), dtype=torch.long)
            out_c = model(x, tt, y)
            out_u = model(x, tt, null)
            out = out_u + guidance * (out_c - out_u)
            a_t = self.alphas_cumprod[t]
            a_prev = self.alphas_cumprod[ts[i + 1]] if i + 1 < len(ts) else torch.tensor(1.0)
            if self.prediction == "eps":
                x0 = (x - (1 - a_t).sqrt() * out) / a_t.sqrt()
            else:
                x0 = out
            x0 = x0.clamp(-clip, clip)
            eps = (x - a_t.sqrt() * x0) / (1 - a_t).sqrt()
            x = a_prev.sqrt() * x0 + (1 - a_prev).sqrt() * eps
        return x


# --------------------------------------------------------------------------- GNN-LSTM

def normalized_adjacency(num_joints, edges):
    A = np.eye(num_joints, dtype=np.float32)
    for i, j in edges:
        A[i, j] = A[j, i] = 1.0
    d = 1.0 / np.sqrt(A.sum(1))
    return (A * d[:, None]) * d[None, :]


class GNNLSTM(nn.Module):
    """Gloss embedding + time code -> LSTM -> per-joint features -> residual graph convolutions."""

    def __init__(self, num_joints, edges, num_classes, cond_dim=128, hidden=192, lstm_layers=2,
                 joint_dim=16, gcn_layers=2, dropout=0.1, max_len=256):
        super().__init__()
        self.J, self.jd = num_joints, joint_dim
        self.cond = nn.Embedding(num_classes, cond_dim)
        self.time = nn.Parameter(torch.zeros(1, max_len, cond_dim))
        nn.init.trunc_normal_(self.time, std=0.02)
        self.lstm = nn.LSTM(cond_dim, hidden, lstm_layers, batch_first=True,
                            dropout=dropout if lstm_layers > 1 else 0.0)
        self.to_joints = nn.Linear(hidden, num_joints * joint_dim)
        self.joint_emb = nn.Parameter(torch.zeros(num_joints, joint_dim))
        self.register_buffer("A", torch.as_tensor(normalized_adjacency(num_joints, edges)))
        self.gcn = nn.ModuleList([nn.Linear(joint_dim, joint_dim) for _ in range(gcn_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(joint_dim) for _ in range(gcn_layers)])
        self.joint_out = nn.Linear(joint_dim, 3)
        self.mask_out = nn.Linear(hidden, 4)

    def forward(self, y, length):
        h0 = self.cond(y)[:, None] + self.time[:, :length]
        h, _ = self.lstm(h0)
        B, L, _ = h.shape
        z = self.to_joints(h).view(B, L, self.J, self.jd) + self.joint_emb
        for lin, norm in zip(self.gcn, self.norms):
            z = z + F.gelu(lin(torch.einsum("ij,bljd->blid", self.A, norm(z))))
        coords = self.joint_out(z).reshape(B, L, self.J * 3)
        return torch.cat([coords, self.mask_out(h)], dim=-1)          # mask part = logits


# --------------------------------------------------------------------------- SignLLM-inspired

class ARTransformer(nn.Module):
    """Causal Transformer: [gloss token, frame_0 .. frame_{L-2}] -> frame_0 .. frame_{L-1}."""

    def __init__(self, in_dim, num_classes, d_model=128, layers=4, heads=4, ff_dim=256,
                 dropout=0.1, max_len=257):
        super().__init__()
        self.in_dim = in_dim
        self.cond = nn.Embedding(num_classes, d_model)
        self.inp = nn.Linear(in_dim, d_model)
        self.pos = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model, heads, ff_dim, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, in_dim))

    def _run(self, y, prev):
        tok = self.cond(y)[:, None]
        if prev is not None and prev.size(1) > 0:
            tok = torch.cat([tok, self.inp(prev)], dim=1)
        L = tok.size(1)
        tok = tok + self.pos[:, :L]
        causal = nn.Transformer.generate_square_subsequent_mask(L)
        return self.out(self.encoder(tok, mask=causal, is_causal=True))

    def forward(self, y, x_in):
        """Teacher forcing: x_in (B,L,D) target frames (mask channels in [0,1])."""
        return self._run(y, x_in[:, :-1])

    @torch.no_grad()
    def generate(self, y, length, coord_dim):
        prev = torch.zeros(y.size(0), 0, self.in_dim)
        for _ in range(length):
            nxt = self._run(y, prev)[:, -1:]
            nxt = torch.cat([nxt[..., :coord_dim], torch.sigmoid(nxt[..., coord_dim:])], dim=-1)
            prev = torch.cat([prev, nxt], dim=1)
        return prev


# --------------------------------------------------------------------------- recognizer

class BiGRUClassifier(nn.Module):
    """PSL experiment A (BiGRU) - used as the back-translation evaluator."""

    def __init__(self, in_dim, num_classes, hidden=128, layers=2, dropout=0.1):
        super().__init__()
        self.proj = nn.Linear(in_dim, hidden)
        self.gru = nn.GRU(hidden, hidden, layers, batch_first=True, bidirectional=True,
                          dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.LayerNorm(2 * hidden), nn.Dropout(dropout), nn.Linear(2 * hidden, num_classes))

    def features(self, x):
        h, _ = self.gru(torch.relu(self.proj(x)))
        return h.mean(1)

    def forward(self, x):
        return self.head(self.features(x))
