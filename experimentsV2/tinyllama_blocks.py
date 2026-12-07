"""Per-block breakdown of the LLaMA-2-7B vs TinyLlama null (paper App F, Dense changes).

Recomputes the dense (orth) and coordinate (perm) scores of gonogo_llama.score for this pair
from the cached products, and saves every matched block pair, so that the App F sentence
"its first block alone scores 0.073" has a saved result. Read-only on the cache.

Usage: python3 -I experimentsV2/tinyllama_blocks.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lineage_map as lm  # noqa: E402
from gonogo_llama import prep, sim  # noqa: E402
from gonogo_pythia import shared_rows  # noqa: E402


def main():
    eA, eB = prep("llama2-7b"), prep("tinyllama-1.1b")
    ra, rb = shared_rows(eA["vocab"], eB["vocab"])
    keep = (ra < eA["E"].shape[0]) & (rb < eB["E"].shape[0])
    ra, rb = ra[keep], rb[keep]
    XA = eA["E"][ra].astype(np.float64).T
    XB = eB["E"][rb].astype(np.float64).T
    out = {"n_anchor": int(len(ra))}
    for est in ("orth", "perm"):
        U = lm.fit_map(XA, XB, est, rng=np.random.default_rng(0))
        G = sim(eA, eB, U, "un")
        r, c = linear_sum_assignment(-G)
        order = np.argsort(c)
        pairs = [{"tinyllama_block": int(c[k]), "llama2_block": int(r[k]), "score": float(G[r[k], c[k]])}
                 for k in order]
        out[est] = {"score": float(G[r, c].mean()), "pairs": pairs}
        top = sorted(pairs, key=lambda p: -p["score"])[:3]
        print(f"[{est}] mean {out[est]['score']:.3e}  block 0 -> llama2 block {pairs[0]['llama2_block']} "
              f"score {pairs[0]['score']:.4f}  top3 {[(p['tinyllama_block'], round(p['score'], 4)) for p in top]}",
              flush=True)
    (HERE / "results" / "tinyllama_blocks.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
