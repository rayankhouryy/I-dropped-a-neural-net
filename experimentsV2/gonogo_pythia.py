"""Null go/no-go on public Pythia-160M checkpoints (paper Appendix D.7 set).

Question: once the verifier fits a residual map from the token embeddings, do independently
seeded models stay at the null floor, and do descendants and siblings keep their scores?

Pairs
  null       45 pairs among pythia-160m and seed1-9 (+ 9 deduped vs seed pairs)
  sib        12 same-init variants vs pythia-160m
  desc       SFT, DPO, 5 PPO vs pythia-160m; chess vs deduped
Simulated controls (exact basis changes applied to the cached weights; not public models)
  rot        each descendant with its residual basis rotated by a random orthogonal Q
  cut576     residual width cut 768 -> 576 (keep the 576 highest-energy embedding coordinates,
             then permute); applied to descendants and to the seed models (width-changed nulls)
Verifier variants: none (paper), orth, ls, perm, random (3 draws: chance floor at the same
shape) x products (unfolded = paper, folded) x matching (diagonal = paper's public-checkpoint
score, hungarian).

Usage: python3 -I experimentsV2/gonogo_pythia.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lineage_map as lm  # noqa: E402
from fetch_weights import load  # noqa: E402
from manifest import PYTHIA  # noqa: E402

ESTS = ["none", "orth", "ls", "perm", "random"]
N_RANDOM = 3


def shared_rows(va, vb):
    ia = {t: i for i, t in enumerate(va) if t is not None}
    common = [(ia[t], j) for j, t in enumerate(vb) if t is not None and t in ia]
    a, b = zip(*sorted(common))
    return np.array(a), np.array(b)


def prep(tag):
    m = load(tag)
    Ms = m["Ms"].astype(np.float64)
    norm = m["meta"]["norm"]
    return {"tag": tag, "un": list(Ms),
            "fo": [lm.fold_gain(M, g.astype(np.float64), norm) for M, g in zip(Ms, m["gammas"])],
            "E": m["embed"], "vocab": m["vocab"]}


def transform(e, U, tag):
    """Exact basis change x -> U x on cached weights (U: d' x d, orthonormal rows)."""
    Up = U.T
    return {"tag": tag, "un": [U @ M @ Up for M in e["un"]], "fo": [U @ M @ Up for M in e["fo"]],
            "E": (e["E"].astype(np.float64) @ U.T).astype(np.float32), "vocab": e["vocab"]}


def score_pair(eA, eB, rng):
    ra, rb = shared_rows(eA["vocab"], eB["vocab"])
    XA = eA["E"][ra].astype(np.float64).T
    XB = eB["E"][rb].astype(np.float64).T
    same = XA.shape[0] == XB.shape[0]
    out = {"n_anchor": int(len(ra))}
    for est in ESTS:
        if est == "none" and not same:
            continue
        draws = N_RANDOM if est == "random" else 1
        for k in range(draws):
            U0 = np.eye(XA.shape[0]) if est == "none" else lm.fit_map(XA, XB, est, rng=rng)
            for prod in ("un", "fo"):
                G = lm.similarity_matrix(eA[prod], eB[prod], U0)
                for how in ("diagonal", "hungarian"):
                    key = f"{est}|{prod}|{how}"
                    s = lm.match(G, how)[0]
                    out.setdefault(key, []).append(s)
    return {k: (float(np.mean(v)) if isinstance(v, list) else v) for k, v in out.items()}


def main():
    t0 = time.time()
    rng = np.random.default_rng(0)
    roles = {t: (role, ref) for t, _, _, role, ref in PYTHIA}
    E = {t: prep(t) for t in roles}
    seeds = ["pythia-160m"] + [f"pythia-160m-seed{k}" for k in range(1, 10)]
    pairs = []
    for i in range(len(seeds)):
        for j in range(i + 1, len(seeds)):
            pairs.append(("null", seeds[i], seeds[j]))
    pairs += [("null-deduped", "pythia-160m-deduped", s) for s in seeds[1:]]
    pairs += [("sib", "pythia-160m", t) for t, (r, _) in roles.items() if r == "sib"]
    pairs += [("desc", ref, t) for t, (r, ref) in roles.items() if r == "desc"]

    # simulated controls
    descs = [(ref, t) for t, (r, ref) in roles.items() if r == "desc"]
    for ref, t in descs:
        Q = np.linalg.qr(rng.standard_normal((768, 768)))[0]
        E[f"{t}~rot"] = transform(E[t], Q, f"{t}~rot")
        pairs.append(("rot-desc", ref, f"{t}~rot"))

    def cut(tag):
        energy = (E[tag]["E"].astype(np.float64) ** 2).sum(0)
        keep = np.sort(np.argsort(-energy)[:576])
        U = np.eye(576)[rng.permutation(576)] @ np.eye(768)[keep]
        return transform(E[tag], U, f"{tag}~cut576")

    for ref, t in descs:
        E[f"{t}~cut576"] = cut(t)
        pairs.append(("cut-desc", ref, f"{t}~cut576"))
    for s in seeds[1:]:
        E[f"{s}~cut576"] = cut(s)
        pairs.append(("cut-null", "pythia-160m", f"{s}~cut576"))
    print(f"{len(pairs)} pairs, models loaded ({time.time() - t0:.0f}s)", flush=True)

    rows = []
    for kind, a, b in pairs:
        r = score_pair(E[a], E[b], rng)
        rows.append({"kind": kind, "A": a, "B": b, **r})
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "gonogo_pythia.json").write_text(json.dumps(rows, indent=1))

    keys = [k for k in rows[0] if "|" in k]
    keys_cut = [k for r in rows if r["kind"] == "cut-null" for k in r if "|" in k][:]
    kinds = ["null", "null-deduped", "sib", "desc", "rot-desc", "cut-desc", "cut-null"]
    print(f"\nscored in {time.time() - t0:.0f}s. Entries: max |score| for nulls, min score for related.\n")
    allkeys = sorted(set(keys) | set(keys_cut), key=lambda k: (k.split("|")[2], k.split("|")[1],
                                                                  ESTS.index(k.split("|")[0])))
    hdr = f"{'variant':26s}" + "".join(f"{k:>14s}" for k in kinds)
    print(hdr)
    for key in allkeys:
        line = f"{key:26s}"
        for kd in kinds:
            vals = [r[key] for r in rows if r["kind"] == kd and key in r]
            if not vals:
                line += f"{'-':>14s}"
            elif kd.startswith(("null", "cut-null")):
                line += f"{max(abs(v) for v in vals):>14.2e}"
            else:
                line += f"{min(vals):>14.4f}"
        print(line)


if __name__ == "__main__":
    main()
