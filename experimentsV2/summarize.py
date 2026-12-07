"""Summaries for the go/no-go runs, including the combined rule
'best of {perm, orth}' = per pair, the larger of the permutation-map and orthogonal-map
scores (nulls are scored with the same rule, so the threshold stays calibrated).

Usage: python3 -I experimentsV2/summarize.py pythia|llama
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def combined(r, prod, how):
    vals = [r.get(f"{e}|{prod}|{how}") for e in ("perm", "orth")]
    vals = [v for v in vals if v is not None]
    return max(vals) if vals else None


def pythia():
    rows = json.loads((HERE / "results" / "gonogo_pythia.json").read_text())
    for r in rows:
        for prod in ("un", "fo"):
            for how in ("diagonal", "hungarian"):
                r[f"best|{prod}|{how}"] = combined(r, prod, how)
    print("Per related pair, unfolded diagonal score (paper convention):")
    print(f"{'kind':9s} {'B':30s} {'none':>8s} {'orth':>8s} {'ls':>8s} {'perm':>8s} {'best':>8s}")
    for r in rows:
        if r["kind"] in ("sib", "desc", "rot-desc", "cut-desc"):
            v = [r.get(f"{e}|un|diagonal") for e in ("none", "orth", "ls", "perm", "best")]
            print(f"{r['kind']:9s} {r['B']:30s} " + " ".join(f"{x:8.4f}" if x is not None else f"{'-':>8s}"
                                                         for x in v))
    print("\nNull pools (max |score| / mean):")
    for kind in ("null", "null-deduped", "cut-null"):
        for key in ("none|un|diagonal", "orth|un|diagonal", "perm|un|diagonal", "best|un|diagonal",
                    "random|un|diagonal", "best|fo|diagonal", "best|un|hungarian"):
            v = [r[key] for r in rows if r["kind"] == kind and r.get(key) is not None]
            if v:
                print(f"  {kind:13s} {key:20s} n={len(v):2d} max|.|={max(map(abs, v)):.2e} "
                      f"mean={np.mean(v):+.2e}")


def llama():
    res = {}
    for p in sorted((HERE / "results").glob("gonogo_llama*.json")):
        res.update(json.loads(p.read_text()))
    keys = ["none|un|diagonal", "orth|un|diagonal", "ls|un|diagonal", "perm|un|diagonal",
            "best|un|diagonal", "orth|fo|diagonal", "best|un|hungarian", "random|un|hungarian"]
    print(f"{'suspect':16s} {'role':5s} {'anchors':>7s} " + " ".join(f"{k.replace('|', ' '):>20s}" for k in keys))
    for tag, r in res.items():
        for prod in ("un", "fo"):
            for how in ("diagonal", "hungarian"):
                r[f"best|{prod}|{how}"] = combined(r, prod, how)
        cells = [f"{r[k]:>20.2e}" if r.get(k) is not None else f"{'-':>20s}" for k in keys]
        print(f"{tag:16s} {r['role']:5s} {r['n_anchor']:7d} " + " ".join(cells))


def toy(tag="_n256_iso"):
    """Per case: paper's score (none, unfolded) and the proposed verifier (best of {perm, orth}
    on folded products; orth+skips for per-block cases). Entries: min descendant / max null."""
    for kind in ("rms", "ln"):
        p = HERE / "results" / f"toy_v2_{kind}{tag}.json"
        if not p.exists():
            continue
        res = json.loads(p.read_text())
        print(f"\n[{kind}{tag}]  {'case':22s} {'paper (none, unfolded)':>24s} {'proposed (folded)':>20s}")
        for name, row in res["cases"].items():
            V = row["verifiers"]
            paper = V.get("none|unfolded")
            if "orth+skips|folded" in V:
                prop = V["orth+skips|folded"]
                d, n = prop["desc"], prop["null"]
            else:
                a, b = V["perm|folded"], V["orth|folded"]
                d = [max(x, y) for x, y in zip(a["desc"], b["desc"])]
                n = [max(x, y) for x, y in zip(a["null"], b["null"])]
            ps = f"{paper['desc_min']:.3f} / {paper['null_max']:.3f}" if paper else "n/a (shape differs)"
            print(f"{'':10s}{name:22s} {ps:>24s} {min(d):>9.3f} / {max(n):.3f}")


if __name__ == "__main__":
    arg = sys.argv[1]
    if arg.startswith("toy"):
        toy(arg[3:] or "_n256_iso")
    else:
        {"pythia": pythia, "llama": llama}[arg]()
