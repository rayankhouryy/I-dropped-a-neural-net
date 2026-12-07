"""Toy residual network with an input embedding and pre-norm blocks, plus the surgeries
that change depth, width, or the residual basis.

  x_0 = E u                                (E: d x n_in, the anchor)
  x_{l+1} = S_l x_l + W_out relu(W_in N(x_l) + b_in) + b_out    (S_l = I unless sliced per block)
  y = head(N_f(x_L))

N is RMSNorm or LayerNorm with learned gains. Gains start at exp(0.5 z), z ~ N(0,1), so they
are as uneven as trained LM gains (with all-ones gains, folding would be a no-op in the toy).
"""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------- data
def synthetic_target(X, key):
    g = torch.Generator().manual_seed(key)
    A = torch.randn(X.shape[1], 8, generator=g) * 0.5
    B = torch.randn(8, generator=g)
    bias = torch.randn(1, generator=g)
    return torch.tanh(X @ A) @ B + bias


def make_data(n_in, n, seed, key=42, spectrum="iso"):
    """spectrum='power' scales input k by (k+1)^-0.75, so the residual stream is anisotropic
    (low effective rank), as in trained LMs; 'iso' keeps all inputs at unit variance."""
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(n, n_in, generator=g)
    if spectrum == "power":
        X = X * (torch.arange(1, n_in + 1, dtype=torch.float32) ** -0.75)
    return X, synthetic_target(X, key)


# ----------------------------------------------------------------- model
class Norm(nn.Module):
    def __init__(self, d, kind, gen=None):
        super().__init__()
        self.kind = kind
        init = torch.exp(0.5 * torch.randn(d, generator=gen)) if gen is not None else torch.ones(d)
        self.weight = nn.Parameter(init)
        self.bias = nn.Parameter(torch.zeros(d)) if kind == "ln" else None

    def forward(self, x):
        if self.kind == "ln":
            return F.layer_norm(x, (x.shape[-1],), self.weight, self.bias, eps=1e-5)
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)


class Block(nn.Module):
    def __init__(self, d, h, kind, gen=None):
        super().__init__()
        self.norm = Norm(d, kind, gen)
        self.inp = nn.Linear(d, h)
        self.out = nn.Linear(h, d)

    def forward(self, x, skip=None):
        y = x if skip is None else x @ skip.T
        return y + self.out(F.relu(self.inp(self.norm(x))))


class ToyLM(nn.Module):
    def __init__(self, n_in, d, h, L, kind, seed=None):
        super().__init__()
        gen = torch.Generator().manual_seed(seed + 77) if seed is not None else None
        if seed is not None:
            torch.manual_seed(seed)
        self.n_in, self.d, self.h, self.kind = n_in, d, h, kind
        self.emb = nn.Linear(n_in, d, bias=False)
        self.blocks = nn.ModuleList([Block(d, h, kind, gen) for _ in range(L)])
        self.norm_f = Norm(d, kind, gen)
        self.head = nn.Linear(d, 1)
        self.skips = None  # optional list of (d x d) tensors, frozen

    def forward(self, u):
        x = self.emb(u)
        for i, b in enumerate(self.blocks):
            x = b(x, None if self.skips is None else self.skips[i])
        return self.head(self.norm_f(x))

    @torch.no_grad()
    def states(self, u):
        xs = [self.emb(u)]
        for i, b in enumerate(self.blocks):
            xs.append(b(xs[-1], None if self.skips is None else self.skips[i]))
        return xs


def train(model, X, y, epochs, lr=1e-3, batch=256):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        perm = torch.randperm(len(X))
        for s in range(0, len(X), batch):
            idx = perm[s:s + batch]
            loss = F.mse_loss(model(X[idx]).squeeze(-1), y[idx])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    return model


# ----------------------------------------------------------------- what the verifier reads
def extract(m):
    """Products (unfolded and gain-folded), anchors, and skip matrices, as float64 numpy."""
    import lineage_map as lm
    un, fo = [], []
    for b in m.blocks:
        M = (b.out.weight.detach().double() @ b.inp.weight.detach().double()).numpy()
        un.append(M)
        fo.append(lm.fold_gain(M, b.norm.weight.detach().double().numpy(), m.kind))
    skips = None if m.skips is None else [s.detach().double().numpy() for s in m.skips]
    return {"unfolded": un, "folded": fo, "X": m.emb.weight.detach().double().numpy(), "skips": skips}


# ----------------------------------------------------------------- depth surgery
def drop_blocks(m, idx):
    c = copy.deepcopy(m)
    c.blocks = nn.ModuleList([b for i, b in enumerate(c.blocks) if i not in set(idx)])
    return c


def depth_upscale(m, k):
    """SOLAR-style: blocks[:L-k] + blocks[k:]."""
    c = copy.deepcopy(m)
    bl = list(c.blocks)
    c.blocks = nn.ModuleList([copy.deepcopy(b) for b in bl[:len(bl) - k]] +
                             [copy.deepcopy(b) for b in bl[k:]])
    return c


def block_expand(m, every, seed):
    """LLaMA-Pro-style: insert a new block with zero output weights after every `every` blocks."""
    c = copy.deepcopy(m)
    torch.manual_seed(seed)
    out = []
    for i, b in enumerate(c.blocks):
        out.append(b)
        if (i + 1) % every == 0:
            nb = Block(m.d, m.h, m.kind)
            nn.init.zeros_(nb.out.weight)
            nn.init.zeros_(nb.out.bias)
            out.append(nb)
    c.blocks = nn.ModuleList(out)
    return c


# ----------------------------------------------------------------- width / basis surgery
def global_map(m, T, Tp, fold=False, scale=1.0):
    """Model with residual stream x_B = T x_A (T: dB x dA, Tp: dA x dB).
    fold=False needs one-hot rows in T (subset or duplication): gains map as T @ gamma.
    fold=True absorbs the gains into W_in and the head first (needed for dense maps; RMS)."""
    T = torch.as_tensor(T, dtype=torch.float32)
    Tp = torch.as_tensor(Tp, dtype=torch.float32)
    c = ToyLM(m.n_in, T.shape[0], m.h, len(m.blocks), m.kind)
    with torch.no_grad():
        c.emb.weight.copy_(T @ m.emb.weight)
        for bc, bm in zip(c.blocks, m.blocks):
            g = bm.norm.weight
            if fold:
                assert m.kind == "rms"
                bc.inp.weight.copy_((bm.inp.weight * g[None, :]) @ Tp * scale)
                bc.norm.weight.fill_(1.0)
            else:
                bc.inp.weight.copy_(bm.inp.weight @ Tp)
                bc.norm.weight.copy_(T @ g)
                if m.kind == "ln":
                    bc.norm.bias.copy_(T @ bm.norm.bias)
            bc.inp.bias.copy_(bm.inp.bias)
            bc.out.weight.copy_(T @ bm.out.weight)
            bc.out.bias.copy_(T @ bm.out.bias)
        gf = m.norm_f.weight
        if fold:
            c.head.weight.copy_((m.head.weight * gf[None, :]) @ Tp * scale)
            c.norm_f.weight.fill_(1.0)
        else:
            c.head.weight.copy_(m.head.weight @ Tp)
            c.norm_f.weight.copy_(T @ gf)
            if m.kind == "ln":
                c.norm_f.bias.copy_(T @ m.norm_f.bias)
        c.head.bias.copy_(m.head.bias)
    return c


def perblock_map(m, Qs, k):
    """SliceGPT-style: fold gains, then give boundary l its own orthonormal basis Qs[l][:, :k].
    Adds skip matrices S_l = Q_{l+1}^T Q_l. Exactly function-preserving when k = d (RMS)."""
    assert m.kind == "rms" and m.skips is None
    s = (m.d / k) ** 0.5
    Qk = [torch.as_tensor(Q[:, :k], dtype=torch.float32) for Q in Qs]
    c = ToyLM(m.n_in, k, m.h, len(m.blocks), "rms")
    with torch.no_grad():
        c.emb.weight.copy_(Qk[0].T @ m.emb.weight)
        for i, (bc, bm) in enumerate(zip(c.blocks, m.blocks)):
            bc.inp.weight.copy_((bm.inp.weight * bm.norm.weight[None, :]) @ Qk[i] * s)
            bc.inp.bias.copy_(bm.inp.bias)
            bc.norm.weight.fill_(1.0)
            bc.out.weight.copy_(Qk[i + 1].T @ bm.out.weight)
            bc.out.bias.copy_(Qk[i + 1].T @ bm.out.bias)
        c.head.weight.copy_((m.head.weight * m.norm_f.weight[None, :]) @ Qk[-1] * s)
        c.head.bias.copy_(m.head.bias)
        c.norm_f.weight.fill_(1.0)
    c.skips = [(Qk[i + 1].T @ Qk[i]).detach() for i in range(len(m.blocks))]
    return c


def pca_bases(m, X, pooled=False):
    """Eigenvectors (descending) of the uncentered covariance of each boundary's stream."""
    xs = [x.double().numpy() for x in m.states(X)]
    if pooled:
        C = sum(x.T @ x for x in xs)
        w, V = np.linalg.eigh(C)
        return V[:, np.argsort(-w)]
    out = []
    for x in xs:
        w, V = np.linalg.eigh(x.T @ x)
        out.append(V[:, np.argsort(-w)])
    return out


def add_noise(m, rel, seed):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in m.parameters():
            if p.numel() > 1:
                p.add_(torch.randn(p.shape, generator=g) * p.std() * rel)
    return m


@torch.no_grad()
def fn_gap(a, b, X):
    return float((a(X) - b(X)).abs().max())
