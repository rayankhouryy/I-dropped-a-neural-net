"""Sketch-based CRS lineage estimates for every pair of fingerprinted public models that
share a residual width, calibrated against independently trained models of that width.
Outside the paper: the website labels every one of these as a sketch estimate.

Inputs : results/site_fingerprints/<tag>.npy   (export_site_fingerprints.py; k = 4096, seed 0)
Output : adds/replaces edges with scorer "site-sketch-estimate" in SITE_DATA_DIR/catalog.json,
         catalog.js and models/<id>.json. Pairs that already have a measured score keep it;
         the site shows the measured score first (common.js: best()).

Score   : mean cosine between matched block sketches. Same depth: block i with block i
          (diagonal). Different depth: rectangular Hungarian matching, as in sketch_test.py.
Null    : NULL_POOLS[d] are independently trained public models of width d. For a pair
          (A, B), tau = the largest score A or B reaches against any pool model other than
          A and B, under the same matching rule, and at least Z_NOISE standard deviations of
          the sketch noise (1/sqrt(k n) for a mean of n block cosines). Related if score > tau.

Usage: python3 -I experimentsV2/site_pair_estimates.py SITE_DATA_DIR [--check]
       --check prints the agreement with every measured verdict and writes nothing.
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

FP = Path(__file__).resolve().parent / "results" / "site_fingerprints"
SCORER = "site-sketch-estimate"
K = 4096
Z_NOISE = 5.0        # diagonal matching: floor = Z_NOISE / sqrt(k n)
MC_TRIALS = 4000     # Hungarian matching: floor = max over this many simulated null matchings
WEAK = 0.05          # below this, an above-null sketch score is "inconclusive": the weakest
                     # relative confirmed in the paper scores 0.072 (Pythia shared init)
_FLOOR = {}


def noise_floor(la, lb, how):
    """Score an estimator would reach on pure sketch noise. Cosines between independent
    k-dim sketches are ~N(0, 1/k). Diagonal: mean of n of them, Z_NOISE sigmas. Hungarian:
    the matching picks the best pairs, so simulate it and take the maximum over trials."""
    n = min(la, lb)
    if how == "diagonal":
        return Z_NOISE / np.sqrt(K * n)
    if (la, lb) not in _FLOOR:
        rng = np.random.default_rng([la, lb])
        best = 0.0
        for _ in range(MC_TRIALS):
            G = rng.standard_normal((la, lb)) / np.sqrt(K)
            r, c = linear_sum_assignment(-G)
            best = max(best, float(G[r, c].mean()))
        _FLOOR[(la, lb)] = best
    return _FLOOR[(la, lb)]
NULL_POOLS = {
    4096: ["openllama-7b", "openllama-7b-v2", "amber", "baichuan-7b", "baichuan2-7b", "internlm-7b", "yi-6b"],
    768: [f"pythia-160m-seed{i}" for i in range(1, 10)],
}
NOTE = ("Sketch estimate from the published fingerprints (CountSketch k=4096, seed 0). Related only "
        "if it beats every independently trained model of the same width and the sketch's own noise "
        "floor, and reaches 0.05; above the nulls but below 0.05 is inconclusive. Outside the paper.")


def load_sketches(ids):
    S = {}
    for t in ids:
        p = FP / f"{t}.npy"
        if p.exists():
            A = np.load(p, allow_pickle=False).astype(np.float64)
            S[t] = A / np.linalg.norm(A, axis=1, keepdims=True)
    return S


def score(A, B, how):
    G = A @ B.T
    if how == "diagonal" and A.shape[0] == B.shape[0]:
        return float(np.diag(G).mean()), None
    r, c = linear_sum_assignment(-G)
    bmap = [-1] * B.shape[0]
    for i, j in zip(r, c):
        bmap[int(j)] = int(i)  # block j of B matched to block i of A
    return float(G[r, c].mean()), bmap


def estimates(S, d_of):
    out = []
    for a, b in itertools.combinations(sorted(S), 2):
        d = d_of[a]
        if d_of[b] != d:
            continue
        how = "diagonal" if S[a].shape[0] == S[b].shape[0] else "hungarian"
        s, bmap = score(S[a], S[b], how)
        pool = [p for p in NULL_POOLS.get(d, []) if p in S and p not in (a, b)]
        tau = max((score(S[x], S[p], how)[0] for x in (a, b) for p in pool), default=None)
        if tau is not None:
            # A small pool undersamples the sketch's own noise, so also require the score to
            # clear the noise floor of the estimator itself.
            tau = max(tau, noise_floor(S[a].shape[0], S[b].shape[0], how))
        e = {"a": a, "b": b, "score": round(s, 4), "score_type": "sketch", "map": how, "scorer": SCORER,
             "primary": False, "null_max": None if tau is None else round(tau, 4), "n_null": len(pool),
             "detected": None if tau is None else bool(s > tau)}  # definition: meta.sketch_estimate
        if tau is None:
            e["verdict"] = None  # no independent models of this width: no verdict
        elif s <= tau:
            e["verdict"] = "unrelated"
        elif s < WEAK:
            e["verdict"] = "inconclusive"  # above the nulls, but far weaker than any confirmed relative
        else:
            e["verdict"] = "related"
        if bmap is not None:
            e["block_map"] = bmap
        out.append(e)
    return out


def main():
    site = Path(sys.argv[1])
    check = "--check" in sys.argv
    cat = json.loads((site / "catalog.json").read_text())
    models = {m["id"]: m for m in cat["models"]}
    S = load_sketches(models)
    d_of = {t: models[t]["d"] for t in S}
    est = estimates(S, d_of)
    est = [e for e in est if e["verdict"] is not None]

    measured = {}
    for e in cat["edges"]:
        if e.get("scorer") == SCORER:
            continue
        if e.get("primary") and e.get("score_type") == "exact":
            measured[tuple(sorted((e["a"], e["b"])))] = e
    agree = dis = 0
    for e in est:
        m = measured.get(tuple(sorted((e["a"], e["b"]))))
        if not m:
            continue
        mv = "related" if m["verdict"] in ("related", "shared-init") else "unrelated"
        if mv == e["verdict"]:
            agree += 1
        else:
            dis += 1
            print(f"DISAGREE {e['a']} ~ {e['b']}: measured {m['verdict']} {m['score']:.4g}, "
                  f"sketch {e['score']:.4f} vs tau {e['null_max']}")
    new = [e for e in est if tuple(sorted((e["a"], e["b"]))) not in measured]
    new_pairs = len(new)
    if check:
        for e in sorted(new, key=lambda e: -e["score"]):
            if e["verdict"] == "related":
                print(f"NEW related  {e['a']} ~ {e['b']}: sketch {e['score']:.4f} vs tau {e['null_max']} ({e['map']})")
        top = sorted((e for e in new if e["verdict"] == "unrelated"), key=lambda e: -e["score"])[:5]
        for e in top:
            print(f"NEW unrelated (highest) {e['a']} ~ {e['b']}: sketch {e['score']:.4f} vs tau {e['null_max']}")
    print(f"{len(S)} fingerprints, {len(est)} same-width pairs with a null pool; "
          f"vs measured verdicts: {agree} agree, {dis} disagree; {new_pairs} pairs had no measured score")
    if check:
        return

    cat["edges"] = [e for e in cat["edges"] if e.get("scorer") != SCORER] + est
    cat["meta"]["sketch_estimate"] = {"scorer": SCORER, "definition": NOTE,
                                      "source": "experimentsV2/site_pair_estimates.py (outside the paper)",
                                      "weak_threshold": WEAK, "k": K}
    (site / "catalog.json").write_text(json.dumps(cat, separators=(",", ":"), ensure_ascii=False))
    (site / "catalog.js").write_text("window.__CRS__=" + json.dumps(cat, separators=(",", ":"), ensure_ascii=False) + ";")
    by = {}
    for e in est:
        by.setdefault(e["a"], []).append(e)
        by.setdefault(e["b"], []).append(e)
    for mid in models:
        p = site / "models" / f"{mid}.json"
        if p.exists():
            d = json.loads(p.read_text())
            d["edges"] = [e for e in d["edges"] if e.get("scorer") != SCORER] + by.get(mid, [])
            p.write_text(json.dumps(d, separators=(",", ":"), ensure_ascii=False))
    print("wrote", site / "catalog.json")


if __name__ == "__main__":
    main()
