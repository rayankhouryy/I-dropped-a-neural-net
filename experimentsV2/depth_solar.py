"""Real public depth change: SOLAR-10.7B vs Mistral-7B.

SOLAR-10.7B was built from Mistral-7B by depth up-scaling (two copies of the 32 layers,
keeping layers 0-23 of the first and 8-31 of the second, 48 layers) and then continued
pretraining. Width is unchanged, so the verifier needs no residual map (identity) and only
rectangular block matching (32 x 48).

Nulls: independent 4096-wide 32-layer models up-scaled the same way (0-23 + 8-31), so they
have SOLAR's shape. Also reports, for each SOLAR block, its best Mistral block, which should
reveal the up-scaling pattern without metadata.

Usage: python3 -I experimentsV2/depth_solar.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fetch_weights import drop, fetch  # noqa: E402
from gonogo_llama import prep, sim  # noqa: E402

NULLS = ["llama2-7b", "amber", "openllama-7b-v2"]
KEEP = {"llama2-7b", "mistral-7b", "solar-10.7b"}


def upscale(e):
    """SOLAR-style depth up-scaling of cached products (no training)."""
    idx = list(range(24)) + list(range(8, 32))
    return {**e, "Ms": e["Ms"][idx], "g": e["g"][idx]}


def score(eA, eB):
    out = {}
    for prod in ("un", "fo"):
        G = sim(eA, eB, np.eye(eA["Ms"].shape[1]), prod)
        r, c = linear_sum_assignment(-G)
        out[prod] = {"score": float(G[r, c].mean()), "shared_fraction": float(G[r, c].sum() / max(G.shape)),
                     "best_ref_block_per_suspect_block": G.argmax(0).tolist(),
                     "best_value_per_suspect_block": [round(float(x), 4) for x in G.max(0)]}
    return out


def main():
    torch.set_num_threads(8)
    res = {}
    fetch("mistral-7b")
    eA = prep("mistral-7b")
    fetch("solar-10.7b")
    res["solar-10.7b"] = score(eA, prep("solar-10.7b"))
    s = res["solar-10.7b"]["un"]
    print(f"[desc] solar-10.7b  score {s['score']:.4f}  shared {s['shared_fraction']:.3f}", flush=True)
    print(f"       best Mistral block for each SOLAR block: {s['best_ref_block_per_suspect_block']}", flush=True)
    for tag in NULLS:
        try:
            fetch(tag)
            res[tag] = score(eA, upscale(prep(tag)))
            print(f"[null] {tag:16s} (up-scaled to 48) score {res[tag]['un']['score']:.2e}  "
                  f"folded {res[tag]['fo']['score']:.2e}", flush=True)
        finally:
            if tag not in KEEP:
                drop(tag)
        (HERE / "results" / "depth_solar.json").write_text(json.dumps(res, indent=1))
    (HERE / "results" / "depth_solar.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
