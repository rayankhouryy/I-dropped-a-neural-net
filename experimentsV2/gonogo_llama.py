"""Null go/no-go on the paper's LLaMA-2 case study (Table 4), plus TinyLlama.

Reference: LLaMA-2-7B. Suspects: chat and CodeLlama (descendants, CodeLlama is the paper's
weakest at 0.337); Amber (independent, same tokenizer and shape); TinyLlama-1.1B
(independent, same tokenizer, d=2048 and L=22, so it needs the width map and rectangular
block matching); OpenLLaMA v1/v2, Baichuan v1/v2, InternLM, Yi (independent, own tokenizers:
anchors are the token strings both vocabularies share).

Same verifier variants as gonogo_pythia.py (one random draw). Each suspect is fetched,
scored, written to results/gonogo_llama.json, and its cache deleted (disk is tight).

Usage: python3 -I experimentsV2/gonogo_llama.py [TAG ...]
"""
import gc
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lineage_map as lm  # noqa: E402
from fetch_weights import drop, fetch, load  # noqa: E402
from gonogo_pythia import shared_rows  # noqa: E402

torch.set_num_threads(8)
REF = "llama2-7b"
SUSPECTS = ["llama2-7b-chat", "codellama-7b", "amber", "tinyllama-1.1b", "openllama-7b",
            "openllama-7b-v2", "yi-6b", "internlm-7b", "baichuan2-7b", "baichuan-7b"]
KEEP = {REF, "tinyllama-1.1b"}
OUT = HERE / "results" / os.environ.get("GONOGO_OUT", "gonogo_llama.json")


def prep(tag):
    """Products stay float16 in memory; each layer is upcast (and gain-folded) on use."""
    m = load(tag)
    return {"meta": m["meta"], "Ms": torch.from_numpy(m["Ms"].astype(np.float16)),
            "g": torch.from_numpy(m["gammas"].astype(np.float32)), "E": m["embed"], "vocab": m["vocab"]}


def layer(e, i, prod):
    M = e["Ms"][i].float()
    return M * e["g"][i][None, :] if prod == "fo" else M


def sig(M):
    d = M.shape[0]
    R = M - (torch.trace(M) / d) * torch.eye(d)
    return (R / torch.linalg.norm(R.double()).float()).reshape(-1)


def sim(eA, eB, U, prod):
    """G (L_A x L_B) for a global map U (d_B x d_A); maps the wider model into the narrower."""
    U = torch.from_numpy(U.astype(np.float32))
    Up = torch.linalg.pinv(U.double()).float()
    dB, dA = U.shape
    LA, LB = eA["Ms"].shape[0], eB["Ms"].shape[0]
    if dB <= dA:
        PhiB = torch.stack([sig(layer(eB, j, prod)) for j in range(LB)])
        return torch.stack([PhiB @ sig(U @ layer(eA, i, prod) @ Up) for i in range(LA)]).numpy().astype(np.float64)
    PhiA = torch.stack([sig(layer(eA, i, prod)) for i in range(LA)])
    return torch.stack([PhiA @ sig(Up @ layer(eB, j, prod) @ U) for j in range(LB)]).T.numpy().astype(np.float64)


def score(eA, eB, rng):
    ra, rb = shared_rows(eA["vocab"], eB["vocab"])
    keep = (ra < eA["E"].shape[0]) & (rb < eB["E"].shape[0])
    ra, rb = ra[keep], rb[keep]
    XA = eA["E"][ra].astype(np.float64).T
    XB = eB["E"][rb].astype(np.float64).T
    out = {"n_anchor": int(len(ra)), "dB": int(XB.shape[0]), "LB": int(eB["Ms"].shape[0])}
    for est in ["none", "orth", "ls", "perm", "random"]:
        if est == "none" and XA.shape[0] != XB.shape[0]:
            continue
        t = time.time()
        U = np.eye(XA.shape[0]) if est == "none" else lm.fit_map(XA, XB, est, rng=rng)
        for prod in ("un", "fo"):
            G = sim(eA, eB, U, prod)
            if G.shape[0] == G.shape[1]:
                out[f"{est}|{prod}|diagonal"] = float(np.mean(np.diag(G)))
            r, c = linear_sum_assignment(-G)
            out[f"{est}|{prod}|hungarian"] = float(G[r, c].mean())
            out[f"{est}|{prod}|hungarian_identity_frac"] = float(np.mean(c == r)) if G.shape[0] == G.shape[1] else None
        out[f"{est}|seconds"] = round(time.time() - t, 1)
    return out


def main(tags):
    rng = np.random.default_rng(0)
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    fetch(REF)
    eA = prep(REF)
    for tag in tags:
        if tag in res:
            print(f"[skip] {tag} already scored", flush=True)
            continue
        free = shutil.disk_usage(Path.home()).free / 1e9
        if free < 6:
            print(f"[stop] only {free:.1f} GB free", flush=True)
            break
        t0 = time.time()
        try:
            fetch(tag)
            eB = prep(tag)
            r = score(eA, eB, rng)
            r.update({"role": eB["meta"]["role"], "repo": eB["meta"]["repo"], "sha": eB["meta"]["sha"],
                      "fetch_seconds": eB["meta"]["seconds"], "total_seconds": round(time.time() - t0, 1)})
            res[tag] = r
            disk = json.loads(OUT.read_text()) if OUT.exists() else {}
            disk[tag] = r
            OUT.write_text(json.dumps(disk, indent=1))
            main_keys = ["none|un|diagonal", "orth|un|diagonal", "perm|un|diagonal", "orth|fo|diagonal",
                         "orth|un|hungarian", "random|un|hungarian"]
            print(f"[score] {tag:16s} anchors={r['n_anchor']:6d} " +
                  "  ".join(f"{k}={r[k]:+.2e}" for k in main_keys if k in r), flush=True)
        except Exception as e:
            print(f"[fail] {tag}: {e!r}", flush=True)
        finally:
            eB = None
            gc.collect()
            if tag not in KEEP:
                drop(tag)


if __name__ == "__main__":
    main(sys.argv[1:] or SUSPECTS)
