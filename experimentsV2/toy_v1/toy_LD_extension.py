"""Scratch toy test (not part of the paper): can the centered-residual lineage
score handle a suspect whose depth L or residual width d differs from the
reference?

Toy model: residual MLP with an input embedding (n_in -> d), L blocks
x <- x + W_out relu(W_in x) (the paper's Block), and a linear head. The
embedding stands in for an LM token embedding: rows are residual coordinates,
columns are a shared input space, so it can anchor a residual-basis map.

Depth changes (d fixed), scored with the paper's gated score, unchanged code
(the Hungarian step is simply rectangular):
  drop4   remove 4 of 12 blocks, heal             -> L_B = 8
  dus4    SOLAR-style depth up-scaling, train     -> L_B = 16
  expand4 LLaMA-Pro-style zero-output new blocks  -> L_B = 16

Width changes (L fixed). Every width descendant also gets a random residual
permutation. A residual map T (x_B ~ T x_A) is estimated, both models are
brought to the smaller width, then scored (ungated, as in the paper's
LLaMA-2/Pythia tables):
  rot32       dense orthogonal rotation (function-preserving here: no LN)
  prune24/16  keep top-energy coordinates, heal  (Minitron-style)
  grow64      duplicate the stream x -> [x; x], noise, train (HyperCloning-style)
  rotslice24  PCA rotation then drop low-variance directions, heal (SliceGPT-style)
  drop4+prune24  both at once
T estimators:
  desc    weights only; generalizes App. B.3 (row/col-norm descriptors,
          rectangular or many-to-one assignment, then graph-matching refinement)
  anchor  least squares on the embedding, T = E_B pinv(E_A)
Nulls: independently trained models of the suspect's shape, scored the same way.
"""
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "experiments" / "scripts"))
import lineage_detection as ldet  # noqa: E402
from lineage_phase1_mlp import Block, make_data, train_model  # noqa: E402

torch.set_num_threads(4)
N_IN, D, H, L = 64, 32, 64, 12
EPOCHS, HEAL, N_NULL, N_REF = 120, 20, 5, 2
TARGET_KEY = 42


class EmbResNet(nn.Module):
    def __init__(self, n_in, d, h, depth):
        super().__init__()
        self.emb = nn.Linear(n_in, d, bias=False)
        self.blocks = nn.ModuleList([Block(d, h) for _ in range(depth)])
        self.last = nn.Linear(d, 1)

    def forward(self, u):
        x = self.emb(u)
        for b in self.blocks:
            x = b(x)
        return self.last(x)

    @torch.no_grad()
    def states(self, u):
        xs = [self.emb(u)]
        for b in self.blocks:
            xs.append(b(xs[-1]))
        return torch.cat(xs, 0)


def fresh(seed, depth=L, d=D):
    torch.manual_seed(seed)
    return EmbResNet(N_IN, d, H, depth)


def Ms_of(m):
    return [(b.out.weight.detach().double() @ b.inp.weight.detach().double()).numpy()
            for b in m.blocks]


def width(m):
    return m.emb.weight.shape[0]


# ------------------------------------------------------------ depth surgery
def drop_blocks(m, idx):
    c = copy.deepcopy(m)
    c.blocks = nn.ModuleList([b for i, b in enumerate(c.blocks) if i not in set(idx)])
    return c


def dus(m, k):
    bl = list(copy.deepcopy(m).blocks)
    c = copy.deepcopy(m)
    c.blocks = nn.ModuleList([copy.deepcopy(b) for b in bl[:len(bl) - k]] +
                             [copy.deepcopy(b) for b in bl[k:]])
    return c


def expand(m, every, seed):
    c = copy.deepcopy(m)
    torch.manual_seed(seed)
    out = []
    for i, b in enumerate(c.blocks):
        out.append(b)
        if (i + 1) % every == 0:
            nb = Block(width(m), H)
            nn.init.zeros_(nb.out.weight)
            nn.init.zeros_(nb.out.bias)
            out.append(nb)
    c.blocks = nn.ModuleList(out)
    return c


# ------------------------------------------------------------ width surgery
def map_width(m, T, Tp):
    """Model whose residual stream is x_B = T x_A. T (dB,dA), Tp (dA,dB)."""
    T = torch.as_tensor(T, dtype=torch.float32)
    Tp = torch.as_tensor(Tp, dtype=torch.float32)
    c = EmbResNet(N_IN, T.shape[0], H, len(m.blocks))
    with torch.no_grad():
        c.emb.weight.copy_(T @ m.emb.weight)
        for bc, bm in zip(c.blocks, m.blocks):
            bc.inp.weight.copy_(bm.inp.weight @ Tp)
            bc.inp.bias.copy_(bm.inp.bias)
            bc.out.weight.copy_(T @ bm.out.weight)
            bc.out.bias.copy_(T @ bm.out.bias)
        c.last.weight.copy_(m.last.weight @ Tp)
        c.last.bias.copy_(m.last.bias)
    return c


def rand_perm(n, rng):
    return np.eye(n)[rng.permutation(n)]


def add_noise(m, rel, seed):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in m.parameters():
            if p.numel() > 1:
                p.add_(torch.randn(p.shape, generator=g) * p.std() * rel)
    return m


def heal(m, X, y, epochs=HEAL):
    train_model(m, X, y, epochs=epochs, lr=3e-4)
    return m


# ------------------------------------------------------------ scoring
def unitR(M):
    R = M - np.trace(M) / M.shape[0] * np.eye(M.shape[0])
    return R / (np.linalg.norm(R) + 1e-12)


def block_score(MsA, MsB):
    """Ungated centered-signature score, rectangular Hungarian over blocks.
    Returns (mean over matched pairs, sum / max(L_A, L_B))."""
    PA = np.stack([ldet.residual_signature(M) for M in MsA])
    PB = np.stack([ldet.residual_signature(M) for M in MsB])
    C = PA @ PB.T
    r, c = linear_sum_assignment(-C)
    return float(C[r, c].mean()), float(C[r, c].sum() / max(len(MsA), len(MsB)))


def to_common(MsA, MsB, T):
    """Bring both models to the smaller width with x_B ~ T x_A."""
    Tp = np.linalg.pinv(T)
    if T.shape[0] >= T.shape[1]:
        return MsA, [Tp @ M @ T for M in MsB]
    return [T @ M @ Tp for M in MsA], MsB


def coord_desc(Ms):
    cols = []
    for M in Ms:
        R = M - np.trace(M) / M.shape[0] * np.eye(M.shape[0])
        cols += [np.linalg.norm(R, axis=1), np.linalg.norm(R, axis=0)]
    Fm = np.stack(cols, 1)
    return Fm / (np.linalg.norm(Fm, axis=1, keepdims=True) + 1e-12)


def assign(C):
    """Row j of B -> column of A. One-to-one if B is not wider, else many-to-one."""
    dB, dA = C.shape
    if dB <= dA:
        r, c = linear_sum_assignment(-C)
        out = np.empty(dB, dtype=int)
        out[r] = c
        return out
    return C.argmax(1)


def onehot(cols, dA):
    T = np.zeros((len(cols), dA))
    T[np.arange(len(cols)), cols] = 1.0
    return T


def estimate_T_desc(MsA, MsB, n_refine=10):
    """Weights-only map. Needs L_A == L_B with blocks in order."""
    cols = assign(coord_desc(MsB) @ coord_desc(MsA).T)
    RA, RB = [unitR(M) for M in MsA], [unitR(M) for M in MsB]
    for _ in range(n_refine):
        T = onehot(cols, MsA[0].shape[0])
        G = sum(rb @ T @ ra.T + rb.T @ T @ ra for ra, rb in zip(RA, RB))
        new = assign(G)
        if np.array_equal(new, cols):
            break
        cols = new
    return onehot(cols, MsA[0].shape[0]), cols


def estimate_T_anchor(mA, mB):
    EA = mA.emb.weight.detach().double().numpy()
    EB = mB.emb.weight.detach().double().numpy()
    return EB @ np.linalg.pinv(EA)


def width_scores(mA, mB, true_cols=None):
    MsA, MsB = Ms_of(mA), Ms_of(mB)
    out = {}
    if width(mA) == width(mB) and len(MsA) == len(MsB):
        out["none"] = block_score(MsA, MsB)[0]
    if len(MsA) == len(MsB):
        T, cols = estimate_T_desc(MsA, MsB)
        out["desc"] = block_score(*to_common(MsA, MsB, T))[0]
        if true_cols is not None:
            out["desc_coord_acc"] = float(np.mean(cols == true_cols))
    out["anchor"] = block_score(*to_common(MsA, MsB, estimate_T_anchor(mA, mB)))[0]
    return out


# ------------------------------------------------------------ main
def main():
    t0 = time.time()
    X, y = make_data(N_IN, n=2000, seed=0, target_key=TARGET_KEY)
    Xv, _ = make_data(N_IN, n=500, seed=100, target_key=TARGET_KEY)
    rng = np.random.default_rng(0)

    refs = []
    for r in range(N_REF):
        m = fresh(r)
        train_model(m, X, y, epochs=EPOCHS)
        refs.append(m)
    print(f"refs trained ({time.time() - t0:.0f}s)", flush=True)

    # prerequisite: trace concentration on correct vs mispaired vs untrained
    m0 = refs[0]
    s_ok = np.mean([ldet.diag_score(M) for M in Ms_of(m0)])
    s_mis = np.mean([ldet.diag_score(m0.blocks[(i + 1) % L].out.weight.detach().double().numpy()
                                     @ m0.blocks[i].inp.weight.detach().double().numpy())
                     for i in range(L)])
    s_init = np.mean([ldet.diag_score(M) for M in Ms_of(fresh(0))])
    print(f"s(M): trained pairs {s_ok:.2f} | mispaired {s_mis:.2f} | untrained {s_init:.2f} "
          f"| sqrt(d)={np.sqrt(D):.2f}", flush=True)
    tau_s = ldet.choose_tau_s([Ms_of(m) for m in refs])

    shapes = [(L, D), (8, D), (16, D), (L, 16), (L, 24), (L, 64), (8, 24)]
    nulls = {}
    for (lb, db) in shapes:
        nulls[(lb, db)] = []
        for k in range(N_NULL):
            m = fresh(1000 + 100 * lb + db + k, lb, db)
            train_model(m, X, y, epochs=EPOCHS)
            nulls[(lb, db)].append(m)
    print(f"nulls trained ({time.time() - t0:.0f}s)", flush=True)

    res = {"depth": {}, "width": {}, "meta": {"n_in": N_IN, "d": D, "h": H, "L": L,
                                              "tau_s": tau_s, "s_trained": s_ok,
                                              "s_mispaired": s_mis, "s_untrained": s_init}}

    # ---------------- depth
    def gated(mA, mB):
        sc, _, G = ldet.lineage_score(Ms_of(mA), Ms_of(mB), tau_s)
        r, c = linear_sum_assignment(-G)
        return sc, float(G[r, c].sum() / max(G.shape))

    depth_cases = {
        "ft (same shape)": (lambda m, s: heal(copy.deepcopy(m), X, y), (L, D)),
        "drop4": (lambda m, s: heal(drop_blocks(m, [2, 5, 8, 11]), X, y), (8, D)),
        "dus4": (lambda m, s: heal(dus(m, 4), X, y), (16, D)),
        "expand4": (lambda m, s: heal(expand(m, 3, s), X, y), (16, D)),
    }
    for name, (fn, shp) in depth_cases.items():
        desc = [gated(m, fn(m, 50 + i)) for i, m in enumerate(refs)]
        null = [gated(m, u) for m in refs for u in nulls[shp]]
        res["depth"][name] = {"shape": shp,
                              "desc_min": [min(d[0] for d in desc), min(d[1] for d in desc)],
                              "null_max": [max(n[0] for n in null), max(n[1] for n in null)]}
        print(f"[depth] {name:16s} L_B={shp[0]:2d}  desc min (min-norm, max-norm) = "
              f"{res['depth'][name]['desc_min'][0]:.3f}, {res['depth'][name]['desc_min'][1]:.3f}"
              f"   null max = {res['depth'][name]['null_max'][0]:.3f}, "
              f"{res['depth'][name]['null_max'][1]:.3f}", flush=True)

    # ---------------- width
    def energy(m):
        S = m.states(Xv)
        return (S ** 2).mean(0).numpy()

    def make_width(m, case, seed):
        r_ = np.random.default_rng(seed)
        if case == "rot32":
            Q, _ = np.linalg.qr(r_.standard_normal((D, D)))
            c = map_width(m, Q.T, Q)
            with torch.no_grad():
                gap = float((c(Xv) - m(Xv)).abs().max())
            return c, None, gap
        if case.startswith("prune") or case == "drop4+prune24":
            dB = 24 if case.endswith("24") else 16
            base = drop_blocks(m, [2, 5, 8, 11]) if case.startswith("drop4") else m
            keep = np.sort(np.argsort(-energy(base))[:dB])
            P = rand_perm(dB, r_)
            T = P @ np.eye(D)[keep]
            return heal(map_width(base, T, T.T), X, y), keep[P.argmax(1)], None
        if case == "grow64":
            P = rand_perm(2 * D, r_)
            T = P @ np.vstack([np.eye(D), np.eye(D)])
            Tp = 0.5 * np.hstack([np.eye(D), np.eye(D)]) @ P.T
            c = map_width(m, T, Tp)
            with torch.no_grad():
                gap = float((c(Xv) - m(Xv)).abs().max())
            c = heal(add_noise(c, 0.01, seed), X, y)
            return c, T.argmax(1), gap
        if case == "rotslice24":
            S = m.states(X).double().numpy()
            w, V = np.linalg.eigh(S.T @ S)
            Qk = V[:, np.argsort(-w)[:24]]
            T = rand_perm(24, r_) @ Qk.T
            return heal(map_width(m, T, T.T), X, y), None, None
        raise ValueError(case)

    width_cases = {"rot32": (L, D), "prune24": (L, 24), "prune16": (L, 16),
                   "grow64": (L, 64), "rotslice24": (L, 24), "drop4+prune24": (8, 24)}
    for case, shp in width_cases.items():
        desc, gaps = [], []
        for i, m in enumerate(refs):
            c, true_cols, gap = make_width(m, case, 500 + i)
            desc.append(width_scores(m, c, true_cols))
            gaps.append(gap)
        null = [width_scores(m, u) for m in refs for u in nulls[shp]]
        row = {"shape": shp, "fn_gap": gaps}
        for k in desc[0]:
            if k == "desc_coord_acc":
                row[k] = [d[k] for d in desc]
                continue
            row[k] = {"desc_min": min(d[k] for d in desc), "null_max": max(n[k] for n in null)}
        res["width"][case] = row
        msg = "  ".join(f"{k}: {v['desc_min']:.3f} vs {v['null_max']:.3f}"
                        for k, v in row.items() if isinstance(v, dict))
        extra = f"  coord acc {row['desc_coord_acc']}" if "desc_coord_acc" in row else ""
        print(f"[width] {case:14s} (L_B,d_B)={shp}  {msg}{extra}", flush=True)

    res["meta"]["seconds"] = time.time() - t0
    (HERE / "toy_LD_results.json").write_text(json.dumps(res, indent=2, default=str))
    print(f"done ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
