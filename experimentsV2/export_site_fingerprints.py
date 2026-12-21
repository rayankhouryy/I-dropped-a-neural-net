"""Export public fingerprints for the website from branch products already cached by
fetch_weights.py. Downloads nothing and changes nothing in the cache.

For each cached tag it writes, in results/site_fingerprints/:
  <tag>.npy    CountSketch of every block's centered signature, k = 4096, public seed 0,
               float16, shape (L, 4096)
  <tag>.json   L, d, trace_conc per block, and a 40-coordinate "sample" per block used to
               draw the site's dot-matrix picture

One file per model, so outputs from different machines (laptop, SageMaker) can be copied
into the same folder without overwriting each other.

Definitions match scripts/sketch_test.py (the sketch feasibility test):
  centered signature  phi_l = (M_l - tr(M_l)/d * I) / ||M_l - tr(M_l)/d * I||_F
  CountSketch         hash h and sign s from np.random.default_rng([seed, d]),
                      h drawn on [0, 16384) and reduced mod k, so k = 4096 here equals the
                      k = 4096 sketch in sketch_test.py
  trace_conc          |tr M_l| / (||M_l||_F sqrt(d))
  sample              first 40 sketch coordinates of each block, times sqrt(k). phi is unit
                      norm, so each sketch coordinate has variance about 1/k; the sqrt(k)
                      factor puts every model on the same unit scale.

Runs on CUDA when available (float64 throughout, same as the CPU path), else NumPy on CPU.

Env:   LINEAGE_CACHE   cache directory (default ~/lineage_v2_cache, as in fetch_weights.py)
Usage: python3 -I experimentsV2/export_site_fingerprints.py [TAG ...]   (default: every cached tag)
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

CACHE = Path(os.environ.get("LINEAGE_CACHE", Path.home() / "lineage_v2_cache"))
OUT = Path(__file__).resolve().parent / "results" / "site_fingerprints"
K = 4096
KMAX = 16384  # sketch_test.py draws hashes on [0, KMAX) and reduces mod k
SEED = 0
N_SAMPLE = 40

try:
    import torch
    GPU = torch.device("cuda") if torch.cuda.is_available() else None
except ImportError:  # NumPy-only environments
    torch, GPU = None, None

_HASH: dict[int, tuple] = {}


def hash_sign(d: int):
    if d not in _HASH:
        rng = np.random.default_rng([SEED, d])
        h = rng.integers(0, KMAX, d * d, dtype=np.int32) % K
        s = (rng.integers(0, 2, d * d, dtype=np.int8) * 2 - 1).astype(np.float64)
        if GPU is not None:
            h, s = torch.from_numpy(h.astype(np.int64)).to(GPU), torch.from_numpy(s).to(GPU)
        _HASH[d] = (h, s)
    return _HASH[d]


def block_cpu(M: np.ndarray, h, s, d: int):
    M = np.asarray(M, dtype=np.float64)
    tr = np.trace(M)
    tc = abs(tr) / (np.linalg.norm(M) * np.sqrt(d))
    M[np.diag_indices(d)] -= tr / d
    phi = M.ravel()
    phi /= np.linalg.norm(phi)
    return tc, np.bincount(h, weights=phi * s, minlength=K)


def block_gpu(M: np.ndarray, h, s, d: int):
    M = torch.from_numpy(np.asarray(M)).to(GPU, torch.float64)
    tr = torch.trace(M)
    tc = (tr.abs() / (torch.linalg.norm(M) * d ** 0.5)).item()
    M.diagonal().sub_(tr / d)
    phi = M.reshape(-1)
    phi = phi / torch.linalg.norm(phi)
    sk = torch.zeros(K, dtype=torch.float64, device=GPU).index_add_(0, h, phi * s)
    return tc, sk.cpu().numpy()


def export(tag: str) -> dict:
    P = np.load(CACHE / tag / "products.npy", mmap_mode="r")
    L, d, _ = P.shape
    h, s = hash_sign(d)
    block = block_gpu if GPU is not None else block_cpu
    sketch = np.empty((L, K), dtype=np.float64)
    trace_conc = []
    for l in range(L):
        tc, sketch[l] = block(P[l], h, s, d)
        trace_conc.append(tc)
    np.save(OUT / f"{tag}.npy", sketch.astype(np.float16))
    sample = sketch[:, :N_SAMPLE] * np.sqrt(K)
    rec = {"tag": tag, "L": int(L), "d": int(d),
           "trace_conc": [round(float(x), 4) for x in trace_conc],
           "sample": [[round(float(x), 2) for x in row] for row in sample]}
    (OUT / f"{tag}.json").write_text(json.dumps(rec))
    return rec


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tags = sys.argv[1:] or sorted(p.name for p in CACHE.iterdir() if (p / "products.npy").exists())
    print(f"device: {'cuda' if GPU is not None else 'cpu'}  cache: {CACHE}", flush=True)
    t0 = time.time()
    for tag in tags:
        t = time.time()
        rec = export(tag)
        print(f"{tag:28s} L={rec['L']:2d} d={rec['d']:4d}  {time.time() - t:5.1f}s", flush=True)
    print(f"{len(tags)} models in {time.time() - t0:.0f}s -> {OUT}")


if __name__ == "__main__":
    main()
