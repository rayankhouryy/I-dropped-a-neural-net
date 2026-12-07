"""Toy v2 for the width/depth extension (map-then-score, lineage_map.py).

Pre-norm toy with learned gains (RMSNorm or LayerNorm), 5 reference roots, 6 nulls per
suspect shape. Every width descendant also gets a random residual permutation.

Nulls: independently trained models of the suspect's shape ("native"). For the SliceGPT-
style per-block cases the suspect carries skip matrices, so its nulls are independent
models put through the same surgery.

Verifier variants:
  none          identity map (paper's current score; same width only)
  weights_only  App. B.3 generalized (needs equal depth, identity skips)
  orth/ls/perm  anchor maps fitted on the input embedding (orth = Procrustes / polar(LS))
  orth+skips    orth, plus per-block frames composed from the suspect's skip matrices
Each on unfolded (W_out W_in, the paper) and gain-folded products. Ungated: like the
paper's synthetic MLPs, this toy shows little trace concentration (printed at the start).

Usage: python3 -I experimentsV2/toy_v2.py [rms|ln|both] [--n-in 256] [--spectrum power]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lineage_map as lm  # noqa: E402
import toy_models as tm  # noqa: E402

torch.set_num_threads(4)
N_IN, D, H, L = 64, 32, 64, 12
SPECTRUM, TAG = "iso", ""
EPOCHS, HEAL, N_REF, N_NULL = 120, 20, 5, 6
DROP = [2, 5, 8, 11]


def rand_perm(n, rng):
    return np.eye(n)[rng.permutation(n)]


def build_cases(kind, X, y, Xv):
    heal = lambda m: tm.train(m, X, y, HEAL, lr=3e-4)  # noqa: E731

    def energy(m):
        return np.mean([(x.double().numpy() ** 2).mean(0) for x in m.states(Xv)], axis=0)

    def prune(m, dB, seed, base=None):
        r = np.random.default_rng(seed)
        base = base or m
        keep = np.sort(np.argsort(-energy(base))[:dB])
        P = rand_perm(dB, r)
        T = P @ np.eye(base.d)[keep]
        return heal(tm.global_map(base, T, T.T)), keep[P.argmax(1)], None

    def grow(m, seed):
        r = np.random.default_rng(seed)
        P = rand_perm(2 * m.d, r)
        T = P @ np.vstack([np.eye(m.d), np.eye(m.d)])
        Tp = 0.5 * np.hstack([np.eye(m.d), np.eye(m.d)]) @ P.T
        c = tm.global_map(m, T, Tp)
        gap = tm.fn_gap(c, m, Xv)
        return heal(tm.add_noise(c, 0.01, seed)), T.argmax(1), gap

    def rot(m, seed):
        Q = np.linalg.qr(np.random.default_rng(seed).standard_normal((m.d, m.d)))[0]
        c = tm.global_map(m, Q.T, Q, fold=True)
        return c, None, tm.fn_gap(c, m, Xv)

    def rotslice(m, k, seed):
        Q = tm.pca_bases(m, X, pooled=True)[:, :k]
        T = rand_perm(k, np.random.default_rng(seed)) @ Q.T
        return heal(tm.global_map(m, T, T.T, fold=True, scale=(m.d / k) ** 0.5)), None, None

    def perblock(m, k, seed):
        if k == m.d:
            r = np.random.default_rng(seed)
            Qs = [np.linalg.qr(r.standard_normal((m.d, m.d)))[0] for _ in range(len(m.blocks) + 1)]
            c = tm.perblock_map(m, Qs, k)
            return c, None, tm.fn_gap(c, m, Xv)
        c = tm.perblock_map(m, tm.pca_bases(m, X), k)
        return heal(c), None, None

    anchor = ["orth", "ls", "perm"]
    cases = {
        "ft (same shape)": (lambda m, s: (heal(tm.copy.deepcopy(m)), None, None), (L, D), "native",
                            ["none", "weights_only"] + anchor),
        "drop 4 blocks": (lambda m, s: (heal(tm.drop_blocks(m, DROP)), None, None), (8, D), "native",
                          ["none"] + anchor),
        "depth up-scale +4": (lambda m, s: (heal(tm.depth_upscale(m, 4)), None, None), (16, D), "native",
                              ["none"] + anchor),
        "block expand +4": (lambda m, s: (heal(tm.block_expand(m, 3, s)), None, None), (16, D), "native",
                            ["none"] + anchor),
        "prune 32->24": (lambda m, s: prune(m, 24, s), (L, 24), "native", ["weights_only"] + anchor),
        "prune 32->16": (lambda m, s: prune(m, 16, s), (L, 16), "native", ["weights_only"] + anchor),
        "grow 32->64": (lambda m, s: grow(m, s), (L, 64), "native", ["weights_only"] + anchor),
        "drop 4 + prune 24": (lambda m, s: prune(m, 24, s, base=tm.drop_blocks(m, DROP)), (8, 24), "native",
                              anchor),
    }
    if kind == "rms":
        cases.update({
            "dense rotation": (lambda m, s: rot(m, s), (L, D), "native", ["none", "weights_only"] + anchor),
            "PCA rotate+slice 24": (lambda m, s: rotslice(m, 24, s), (L, 24), "native",
                                    ["weights_only"] + anchor),
            "per-block rotations": (lambda m, s: perblock(m, D, s), (L, D), "surgery", ["orth", "orth+skips"]),
            "per-block slice 24": (lambda m, s: perblock(m, 24, s), (L, 24), "surgery", ["orth", "orth+skips"]),
        })
    return cases


def score(eA, eB, est, prod):
    MsA, MsB = eA[prod], eB[prod]
    if est == "none":
        if MsA[0].shape != MsB[0].shape:
            return None
        return lm.lineage_score(MsA, MsB, U0=np.eye(MsA[0].shape[0]))
    if est == "weights_only":
        if len(MsA) != len(MsB) or eB["skips"] is not None:
            return None
        return lm.lineage_score(MsA, MsB, method="weights_only")
    if est == "orth+skips":
        return lm.lineage_score(MsA, MsB, eA["X"], eB["X"], method="orth", skipsB=eB["skips"])
    return lm.lineage_score(MsA, MsB, eA["X"], eB["X"], method=est)


def coord_acc(U, true_cols):
    """Fraction of coordinates mapped to their true partner. true_cols[j] = A-coordinate of B's j."""
    if true_cols is None:
        return None
    dB, dA = U.shape
    if dB <= dA:
        return float(np.mean(np.abs(U).argmax(1) == true_cols))
    return float(np.mean(true_cols[np.abs(U).argmax(0)] == np.arange(dA)))


def run(kind):
    t0 = time.time()
    X, y = tm.make_data(N_IN, 2000, seed=0, spectrum=SPECTRUM)
    Xv, _ = tm.make_data(N_IN, 500, seed=100, spectrum=SPECTRUM)
    refs = [tm.train(tm.ToyLM(N_IN, D, H, L, kind, seed=r), X, y, EPOCHS) for r in range(N_REF)]
    e_refs = [tm.extract(m) for m in refs]
    init = tm.extract(tm.ToyLM(N_IN, D, H, L, kind, seed=0))
    tc = {p: (float(np.mean([lm.trace_concentration(M) for e in e_refs for M in e[p]])),
              float(np.mean([lm.trace_concentration(M) for M in init[p]]))) for p in ("unfolded", "folded")}
    print(f"[{kind}] refs trained ({time.time() - t0:.0f}s). normalized trace concentration "
          f"trained/untrained: unfolded {tc['unfolded'][0]:.3f}/{tc['unfolded'][1]:.3f}, "
          f"folded {tc['folded'][0]:.3f}/{tc['folded'][1]:.3f} (random ~ {1 / D:.3f})", flush=True)

    cases = build_cases(kind, X, y, Xv)
    native = {}
    for shape in sorted({c[1] for c in cases.values() if c[2] == "native"} | {(L, D)}):
        native[shape] = [tm.train(tm.ToyLM(N_IN, shape[1], H, shape[0], kind,
                                           seed=1000 + 100 * shape[0] + shape[1] + k), X, y, EPOCHS)
                         for k in range(N_NULL)]
    print(f"[{kind}] nulls trained ({time.time() - t0:.0f}s)", flush=True)

    out = {"kind": kind, "n_in": N_IN, "spectrum": SPECTRUM, "trace_concentration": tc, "cases": {}}
    for name, (builder, shape, null_kind, ests) in cases.items():
        built = [builder(m, 500 + i) for i, m in enumerate(refs)]
        e_desc = [tm.extract(b[0]) for b in built]
        if null_kind == "native":
            e_null = [tm.extract(u) for u in native[shape]]
        else:
            e_null = [tm.extract(builder(u, 900 + k)[0]) for k, u in enumerate(native[(L, D)])]
        row = {"shape": shape, "nulls": null_kind,
               "fn_gap": [b[2] for b in built if b[2] is not None], "verifiers": {}}
        for est in ests:
            for prod in ("unfolded", "folded"):
                rd = [score(eA, eB, est, prod) for eA, eB in zip(e_refs, e_desc)]
                if rd[0] is None:
                    continue
                rn = [score(eA, eB, est, prod)["score"] for eA in e_refs for eB in e_null]
                ds = [r["score"] for r in rd]
                v = {"desc": ds, "null": rn, "desc_min": min(ds), "null_max": max(rn),
                     "auroc": float(roc_auc_score([1] * len(ds) + [0] * len(rn), ds + rn)),
                     "shared_fraction_min": min(r["shared_fraction"] for r in rd)}
                acc = [coord_acc(r["U0"], b[1]) for r, b in zip(rd, built)]
                if acc[0] is not None and est in ("weights_only", "perm", "orth", "ls"):
                    v["coord_acc"] = acc
                row["verifiers"][f"{est}|{prod}"] = v
        out["cases"][name] = row
        gap = f"  fn-gap {max(row['fn_gap']):.1e}" if row["fn_gap"] else ""
        print(f"[{kind}] {name}  (L_B, d_B)={shape}{gap}", flush=True)
        for k, v in row["verifiers"].items():
            acc = f"  coord acc {np.mean(v['coord_acc']):.2f}" if "coord_acc" in v else ""
            print(f"      {k:22s} desc min {v['desc_min']:.3f}   null max {v['null_max']:.3f}   "
                  f"AUROC {v['auroc']:.2f}{acc}", flush=True)
    out["seconds"] = time.time() - t0
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / f"toy_v2_{kind}{TAG}.json").write_text(json.dumps(out, indent=1, default=float))
    print(f"[{kind}] done ({out['seconds']:.0f}s)", flush=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", nargs="?", default="both", choices=["rms", "ln", "both"])
    ap.add_argument("--n-in", type=int, default=64, help="input dim = number of anchors")
    ap.add_argument("--spectrum", default="iso", choices=["iso", "power"])
    args = ap.parse_args()
    N_IN, SPECTRUM = args.n_in, args.spectrum
    TAG = "" if (N_IN, SPECTRUM) == (64, "iso") else f"_n{N_IN}_{SPECTRUM}"
    for k in (["rms", "ln"] if args.kind == "both" else [args.kind]):
        run(k)
