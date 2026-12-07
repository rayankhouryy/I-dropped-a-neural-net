"""Llama-3.1-8B vs NVIDIA's pruned-and-distilled Minitron-4B models (public, real).

Depth: Llama-3.1-Minitron-4B-Depth keeps 16 of the 32 layers (width 4096 unchanged).
  Identity residual map, rectangular Hungarian (32 x 16); reports which original layers
  the matching assigns to the 16 kept layers.
Width: Llama-3.1-Minitron-4B-Width cuts the residual width 4096 -> 3072 (all 32 layers
  kept). Coordinate-matching map ('perm') from the shared token embedding (same Llama-3
  tokenizer), then the paper's score (diagonal and Hungarian). The dense map ('orth') is
  reported too.

Nulls (independent of Llama-3.1, 4096 wide, cached): Mistral-7B and LLaMA-2-7B.
  depth nulls: a random 16 of their 32 layers (5 subsets each), identity map
  width nulls: their residual width cut to 3072 (keep the highest-energy embedding
               coordinates, then permute), scored with the same maps. Anchors are the token
               strings shared with the Llama-3 vocabulary after normalizing the space marker.

Usage: python3 -I experimentsV2/minitron_test.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lineage_map as lm  # noqa: E402
from fetch_weights import fetch  # noqa: E402
from gonogo_llama import prep, sim  # noqa: E402

MAX_ANCHORS = 60000
NULLS = ["mistral-7b", "llama2-7b"]


def norm_vocab(v):
    return [None if t is None else t.replace("▁", " ").replace("Ġ", " ") for t in v]


def anchors(eA, eB, rng):
    ia = {t: i for i, t in enumerate(norm_vocab(eA["vocab"])) if t is not None and i < eA["E"].shape[0]}
    pairs = [(ia[t], j) for j, t in enumerate(norm_vocab(eB["vocab"]))
             if t is not None and t in ia and j < eB["E"].shape[0]]
    pairs = sorted(set(pairs))
    if len(pairs) > MAX_ANCHORS:
        pairs = [pairs[k] for k in sorted(rng.choice(len(pairs), MAX_ANCHORS, replace=False))]
    ra, rb = map(np.array, zip(*pairs))
    return eA["E"][ra].astype(np.float32).T, eB["E"][rb].astype(np.float32).T, len(pairs)


def hungarian(G):
    r, c = linear_sum_assignment(-G)
    order = np.argsort(c)
    return float(G[r, c].mean()), float(G[r, c].sum() / max(G.shape)), r[order].tolist()


def subset(e, idx):
    return {**e, "Ms": e["Ms"][idx], "g": e["g"][idx]}


def width_cut(e, k, rng):
    E = e["E"].astype(np.float32)
    keep = np.sort(np.argsort(-(E ** 2).sum(0))[:k])
    perm = rng.permutation(k)
    sel = keep[perm]
    Ms = e["Ms"][:, sel][:, :, sel]
    return {**e, "Ms": Ms, "g": e["g"][:, sel], "E": e["E"][:, sel]}


def width_scores(eA, eB, rng):
    XA, XB, n = anchors(eA, eB, rng)
    out = {"n_anchor": n}
    for est in ("perm", "orth"):
        U = lm.fit_map(XA, XB, est)
        if est == "perm":
            cols = np.abs(U).argmax(1)
            out["perm_monotone_fraction"] = float(np.mean(np.diff(cols) > 0))
        for prod in ("un", "fo"):
            G = sim(eA, eB, U, prod)
            out[f"{est}|{prod}|diagonal"] = float(np.mean(np.diag(G)))
            out[f"{est}|{prod}|hungarian"] = hungarian(G)[0]
    return out


def main():
    torch.set_num_threads(8)
    rng = np.random.default_rng(0)
    res = {}
    for t in ["llama31-8b", "minitron-4b-depth", "minitron-4b-width"] + NULLS:
        fetch(t)
    eA = prep("llama31-8b")
    L = eA["Ms"].shape[0]

    # ---------------- depth
    eD = prep("minitron-4b-depth")
    G = sim(eA, eD, np.eye(eA["Ms"].shape[1]), "un")
    s, frac, rec = hungarian(G)
    res["depth"] = {"score": s, "shared_fraction": frac, "assigned_original_layers": rec,
                    "best_value_per_kept_layer": [round(float(x), 4) for x in G.max(0)]}
    print(f"[depth] minitron-4b-depth score {s:.4f} shared {frac:.3f}; kept layers map to original {rec}",
          flush=True)
    nulls = []
    for t in NULLS:
        eN = prep(t)
        for k in range(5):
            idx = np.sort(rng.choice(eN["Ms"].shape[0], eD["Ms"].shape[0], replace=False))
            nulls.append(hungarian(sim(eA, subset(eN, idx), np.eye(eA["Ms"].shape[1]), "un"))[0])
    res["depth"]["nulls"] = nulls
    print(f"[depth] nulls (Mistral, LLaMA-2; random 16 of 32 layers, n={len(nulls)}): "
          f"max {max(nulls):.2e}", flush=True)
    del eD

    # ---------------- width
    eW = prep("minitron-4b-width")
    res["width"] = width_scores(eA, eW, rng)
    w = res["width"]
    print(f"[width] minitron-4b-width anchors={w['n_anchor']} perm diag {w['perm|un|diagonal']:.4f} "
          f"hung {w['perm|un|hungarian']:.4f} | orth diag {w['orth|un|diagonal']:.4f} | "
          f"perm map monotone {w['perm_monotone_fraction']:.3f}", flush=True)
    res["width_nulls"] = {}
    for t in NULLS:
        eN = width_cut(prep(t), eW["Ms"].shape[1], rng)
        res["width_nulls"][t] = width_scores(eA, eN, rng)
        n = res["width_nulls"][t]
        print(f"[width] null {t} (cut to 3072) anchors={n['n_anchor']} perm diag {n['perm|un|diagonal']:.2e} "
              f"hung {n['perm|un|hungarian']:.2e} | orth diag {n['orth|un|diagonal']:.2e} "
              f"hung {n['orth|un|hungarian']:.2e}", flush=True)
    (HERE / "results" / "minitron.json").write_text(json.dumps(res, indent=1))
    print("done", flush=True)


if __name__ == "__main__":
    main()
