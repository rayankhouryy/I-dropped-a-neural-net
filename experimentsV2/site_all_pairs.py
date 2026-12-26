"""Exact CRS lineage scores for EVERY pair of cached public checkpoints that share a residual
architecture class, for the website. Outside the paper except where a pair is in it; the site
keeps the paper's measured value first for those.

  compute            score all pairs from ~/lineage_v2_cache (or LINEAGE_CACHE); GPU if available
  merge SITE_DATA    write the results into the site's catalog.json / catalog.js / models/*.json

Score (as in the paper and minitron_test.py / depth_solar.py):
  same width  : identity residual map; diagonal matching if depths match, else rectangular
                Hungarian. Unfolded branch products M = W_out W_in, centered, unit-normalised.
  other width : the coordinate-matching width map ('perm', App. F): a partial permutation of the
                wider model's residual coordinates fitted on shared-token embeddings, applied to
                the wider model's products; then the same matching. Reproduces Llama-3.1-8B vs
                Minitron-4B-Width = 0.6745.
Null threshold tau for a pair (A, B): every independently trained public model P of the same
  architecture class (POOL), P not in {A, B}, reshaped like the partner (residual width cut to the
  narrower width as in App. F, layers subsampled when the partner is shallower) and scored with the
  same estimator and matching rule. Both A and B are scored against the pool reshaped like the
  other (the paper scores the wider model only; using both is more conservative). tau = the largest.
Verdict: related if score > tau and score >= WEAK; inconclusive if tau < score < WEAK; else unrelated.

Usage: python3 -I experimentsV2/site_all_pairs.py compute [TAG ...]
       python3 -I experimentsV2/site_all_pairs.py merge SITE_DATA_DIR
Env:   LINEAGE_CACHE, SITE_POOL (comma-separated tags, overrides POOL for tests)
"""
from __future__ import annotations

import itertools
import json
import os
import sys
import time
import zlib
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
CACHE = Path(os.environ.get("LINEAGE_CACHE", Path.home() / "lineage_v2_cache"))
OUT = Path(os.environ.get("SITE_OUT", HERE / "results" / "site_all_pairs.json"))
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SCORER = "site-exact"
WEAK = 0.05
MAX_ANCHORS = 60000
POOL = {
    "rms": ["openllama-7b", "openllama-7b-v2", "amber", "baichuan-7b", "baichuan2-7b", "internlm-7b", "yi-6b"],
    "ln": [f"pythia-160m-seed{i}" for i in range(1, 10)],
}
if os.environ.get("SITE_POOL"):
    _p = os.environ["SITE_POOL"].split(",")
    POOL = {"rms": _p, "ln": _p}


# ----------------------------------------------------------------- model cache
class Model:
    def __init__(self, tag):
        p = CACHE / tag
        self.tag = tag
        self.meta = json.loads((p / "meta.json").read_text())
        self.P = np.load(p / "products.npy", mmap_mode="r")          # (L, d, d)
        self.E = np.load(p / "embed.npy", mmap_mode="r")             # (V, d)
        self._vocab = p / "vocab.json"
        self.L, self.d = self.P.shape[0], self.P.shape[1]
        self.norm = self.meta["norm"]

    def vocab_index(self):
        """{normalised token string: row} and the normalised list, cached."""
        if not hasattr(self, "_vi"):
            v = norm_vocab(json.loads(self._vocab.read_text()))
            self._vl = v
            self._vi = {t: i for i, t in enumerate(v) if t is not None and i < self.E.shape[0]}
        return self._vi, self._vl


_LOADED: dict[str, Model] = {}
_PHI: "OrderedDict[tuple, torch.Tensor]" = OrderedDict()
PHI_SLOTS = int(os.environ.get("SITE_PHI_SLOTS", "6"))
# Optional byte budget for the signature cache (GB). When set it replaces the slot count, so a
# few 40-block models cannot push the device past its memory (L4: 22 GB usable).
PHI_GB = float(os.environ.get("SITE_PHI_GB", "0"))
# Raw branch products pinned on the device (same dtype as on disk, so results are bit-identical
# to reading the mmap). Used for the null pool, whose products every pair re-reads.
_RAW: dict[str, torch.Tensor] = {}
_PERM: dict[tuple, np.ndarray] = {}


def pin_raw(tag):
    m = model(tag)
    if tag not in _RAW:
        _RAW[tag] = torch.as_tensor(np.asarray(m.P), device=DEV)
    return _RAW[tag]


def forget(tag):
    """Drop every in-memory reference to a model (mmaps, signatures, pinned products) so its
    cache directory can be deleted and the disk space actually freed."""
    _RAW.pop(tag, None)
    for k in [k for k in _PHI if k[0] == tag]:
        del _PHI[k]
    m = _LOADED.pop(tag, None)
    if m is not None:
        for a in ("P", "E", "_vi", "_vl"):
            if hasattr(m, a):
                delattr(m, a)


def _block(m: "Model", l: int) -> torch.Tensor:
    if m.tag in _RAW:
        return _RAW[m.tag][l].float()
    return torch.as_tensor(np.asarray(m.P[l], dtype=np.float32), device=DEV)


def model(tag):
    if tag not in _LOADED:
        _LOADED[tag] = Model(tag)
    return _LOADED[tag]


def phi(m: Model, cols=None, layers=None):
    """(L', d'^2) float32 unit-norm centered signatures, optionally on a coordinate subset
    (cols, in order) and a layer subset. Cached (LRU) because pool models recur."""
    key = (m.tag, None if cols is None else cols.tobytes(), None if layers is None else tuple(layers))
    if key in _PHI:
        _PHI.move_to_end(key)
        return _PHI[key]
    idx = list(range(m.L) if layers is None else layers)
    ci = None if cols is None else torch.as_tensor(cols, device=DEV)
    d = m.d if cols is None else len(cols)
    # Make room BEFORE allocating, and fill one preallocated tensor in place (no list + stack
    # copy): peak device memory is the cache budget plus one block, not the budget plus two
    # copies of the new signature. Values are identical to the old list/stack path.
    need = len(idx) * d * d * 4
    if PHI_GB:
        while _PHI and sum(t.numel() * 4 for t in _PHI.values()) + need > PHI_GB * 1e9:
            _PHI.popitem(last=False)
    else:
        while len(_PHI) >= PHI_SLOTS:
            _PHI.popitem(last=False)
    out = torch.empty((len(idx), d * d), dtype=torch.float32, device=DEV)
    for i, l in enumerate(idx):
        M = _block(m, l)
        if ci is not None:
            M = M.index_select(0, ci).index_select(1, ci)
        R = M.double()
        R.diagonal().sub_(torch.trace(R) / d)
        out[i] = (R / torch.linalg.norm(R)).float().reshape(-1)
        del M, R
    _PHI[key] = out
    return out


def gram(PA, PB, chunk=1 << 22):
    """Exact cosine matrix with float64 accumulation (float32 GEMM loses ~0.5% at K = d^2)."""
    G = torch.zeros(PA.shape[0], PB.shape[0], dtype=torch.float64, device=DEV)
    for a in range(0, PA.shape[1], chunk):
        G += PA[:, a:a + chunk].double() @ PB[:, a:a + chunk].double().T
    return G.cpu().numpy()


def matched(G, force_hungarian=False):
    """Diagonal when depths match, else rectangular Hungarian. Returns (score, how, block_map)."""
    if G.shape[0] == G.shape[1] and not force_hungarian:
        return float(np.diag(G).mean()), "diagonal", None
    r, c = linear_sum_assignment(-G)
    bmap = [-1] * G.shape[1]
    for i, j in zip(r, c):
        bmap[int(j)] = int(i)
    return float(G[r, c].mean()), "hungarian", bmap


# ----------------------------------------------------------------- width map
def norm_vocab(v):
    return [None if t is None else t.replace("\u2581", " ").replace("\u0120", " ") for t in v]


def anchors(W: Model, N: Model, rng):
    """Embedding rows of tokens whose strings both vocabularies share (space marker normalised)."""
    iw, _ = W.vocab_index()
    _, vn = N.vocab_index()
    pairs = sorted({(iw[t], j) for j, t in enumerate(vn) if t is not None and t in iw and j < N.E.shape[0]})
    if len(pairs) > MAX_ANCHORS:
        pairs = [pairs[k] for k in sorted(rng.choice(len(pairs), MAX_ANCHORS, replace=False))]
    rw, rn = map(np.array, zip(*pairs))
    return np.asarray(W.E[rw], dtype=np.float32).T, np.asarray(N.E[rn], dtype=np.float32).T, len(pairs)


def perm_cols(XW, XN, narrow_cols=None):
    """For each narrow coordinate, the wide coordinate whose anchor profile correlates best
    (one-to-one, Hungarian), as lineage_map._perm. Returns wide column indices, narrow order."""
    if narrow_cols is not None:
        XN = XN[narrow_cols]
    Yc = XN - XN.mean(1, keepdims=True)
    Xc = XW - XW.mean(1, keepdims=True)
    Yc /= np.linalg.norm(Yc, axis=1, keepdims=True) + 1e-30
    Xc /= np.linalg.norm(Xc, axis=1, keepdims=True) + 1e-30
    r, c = linear_sum_assignment(-(Yc @ Xc.T))
    out = np.empty(len(r), dtype=np.int64)
    out[r] = c
    return out


def perm_memo(key, XW, XN, narrow_cols=None):
    """perm_cols, memoised by a caller-supplied key: the Hungarian step on d x d is the slowest
    part of a width-mapped pair and recurs for every partner of the same width."""
    if key not in _PERM:
        _PERM[key] = perm_cols(XW, XN, narrow_cols)
    return _PERM[key]


def cut_cols(m: Model, k, rng):
    """App. F width cut: keep the k highest-energy embedding coordinates, in a random order."""
    E = np.asarray(m.E, dtype=np.float32)
    keep = np.sort(np.argsort(-(E ** 2).sum(0))[:k])
    return keep[rng.permutation(k)]


# ----------------------------------------------------------------- scoring
def score_pair(A: Model, B: Model, rng=None):
    """Score of the pair itself. Returns dict(score, how, map, block_map, n_anchor).
    rng=None: the anchor subsample is seeded by the two tags, so the score does not depend on the
    order in which pairs are scored (needed for chunked, resumable runs). compute() still passes
    its shared generator, as in the 2026-12-25 run."""
    if A.d == B.d:
        s, how, bmap = matched(gram(phi(A), phi(B)))
        return {"score": s, "how": how, "map": "identity", "block_map": bmap}
    W, N = (A, B) if A.d > B.d else (B, A)
    XW, XN, n = anchors(W, N, rng if rng is not None else _rng("pair", W.tag, N.tag))
    cols = perm_cols(XW, XN) if rng is not None else perm_memo(("pair", W.tag, N.tag), XW, XN)
    G = gram(phi(W, cols=cols), phi(N))
    if W is B:
        G = G.T
    s, how, bmap = matched(G)
    return {"score": s, "how": how, "map": "width-map (perm)", "block_map": bmap, "n_anchor": n}


def _rng(*key):
    return np.random.default_rng([zlib.crc32(k.encode()) if isinstance(k, str) else int(k) for k in key])


_NULL: dict = {}


def null_score(X: Model, Y: Model, P: Model, force_hungarian):
    """Score of X against independent model P reshaped like Y (Y's width and depth), with the
    pair's matching rule. Memoised: the same (X, shape, P) recurs across many pairs. The random
    width cut and layer subset are fixed per (P, shape) so every reuse sees the same null."""
    key = (X.tag, Y.d, Y.L, P.tag, force_hungarian)
    if key in _NULL:
        return _NULL[key]
    layers = sorted(_rng(P.tag, "layers", Y.L).choice(P.L, Y.L, replace=False).tolist()) if Y.L < P.L else None
    k = min(Y.d, P.d)
    if P.d == Y.d == X.d:
        v = matched(gram(phi(X), phi(P, layers=layers)), force_hungarian)[0]
    else:
        pc = cut_cols(P, k, _rng(P.tag, "cut", k)) if P.d > k else np.arange(P.d)
        if X.d <= k:                              # X no wider than P's cut: map P (cut) into X's frame
            key = ("null-in", P.tag, X.tag, k)
            if key in _PERM:
                cols = _PERM[key]
            else:
                XW, XN, _ = anchors(P, X, _rng(P.tag, X.tag))
                cols = _PERM.setdefault(key, pc[perm_cols(XW[pc], XN)])
            v = matched(gram(phi(X), phi(P, cols=cols, layers=layers)), force_hungarian)[0]
        else:                                     # X wider: map X into P's (cut) frame
            key = ("null-out", X.tag, P.tag, k)
            if key in _PERM:
                xc = _PERM[key]
            else:
                XW, XN, _ = anchors(X, P, _rng(X.tag, P.tag))
                xc = _PERM.setdefault(key, perm_cols(XW, XN, narrow_cols=pc))
            v = matched(gram(phi(X, cols=xc), phi(P, cols=pc, layers=layers)), force_hungarian)[0]
    _NULL[key] = v
    return v


def score_edge(A: Model, B: Model, pool: list, rng=None) -> dict:
    """One site edge for (A, B): the pair's score, tau over the pool reshaped like the partner on
    both sides, and the raw verdict. Same fields as compute() writes."""
    r = score_pair(A, B, rng)
    sides = [(A, B), (B, A)]
    fh = r["how"] == "hungarian"
    nulls = [null_score(X, Y, P, fh) for X, Y in sides for P in pool]
    tau = max(nulls) if nulls else None
    s = r["score"]
    verdict = None if tau is None else "unrelated" if s <= tau else "inconclusive" if s < WEAK else "related"
    e = {"a": A.tag, "b": B.tag, "score": round(s, 6), "score_type": "exact", "map": r["map"], "match": r["how"],
         "scorer": SCORER, "primary": False, "null_max": None if tau is None else round(tau, 6),
         "n_null": len(nulls), "detected": None if tau is None else bool(s > tau), "verdict": verdict}
    if r.get("block_map"):
        e["block_map"] = r["block_map"]
    if r.get("n_anchor"):
        e["n_anchor"] = r["n_anchor"]
    return e


def compute(tags):
    rng = np.random.default_rng(0)
    tags = [t for t in tags if (CACHE / t / "products.npy").exists() and (CACHE / t / "embed.npy").exists()]
    ms = {t: model(t) for t in tags}
    pairs = [(a, b) for a, b in itertools.combinations(sorted(tags), 2) if ms[a].norm == ms[b].norm]
    print(f"device {DEV}; {len(tags)} models, {len(pairs)} same-architecture pairs", flush=True)
    out, t0 = [], time.time()
    for k, (a, b) in enumerate(pairs):
        A, B = ms[a], ms[b]
        r = score_pair(A, B, rng)
        pool = [ms[p] for p in POOL[A.norm] if p in ms and p not in (a, b)]
        sides = [(A, B), (B, A)]  # both members against the pool reshaped like the other
        fh = r["how"] == "hungarian"
        nulls = [null_score(X, Y, P, fh) for X, Y in sides for P in pool]
        tau = max(nulls) if nulls else None
        s = r["score"]
        verdict = None if tau is None else "unrelated" if s <= tau else "inconclusive" if s < WEAK else "related"
        e = {"a": a, "b": b, "score": round(s, 6), "score_type": "exact", "map": r["map"], "match": r["how"],
             "scorer": SCORER, "primary": False, "null_max": None if tau is None else round(tau, 6),
             "n_null": len(nulls), "detected": None if tau is None else bool(s > tau), "verdict": verdict}
        if r.get("block_map"):
            e["block_map"] = r["block_map"]
        if r.get("n_anchor"):
            e["n_anchor"] = r["n_anchor"]
        out.append(e)
        print(f"[{k + 1}/{len(pairs)}] {a:28s} {b:28s} {s:+.4f}  tau {('%.2e' % tau) if tau is not None else '  n/a  '}  "
              f"{verdict or 'no pool'}  {r['map']}/{r['how']}  {time.time() - t0:.0f}s", flush=True)
        OUT.write_text(json.dumps({"built": time.strftime("%Y-%m-%d"), "edges": out}, indent=0))
    print(f"done: {len(out)} pairs in {time.time() - t0:.0f}s -> {OUT}")


MARGIN = 5.0  # an above-null but weak score must clear MARGIN x tau to be called inconclusive


def site_verdict(e):
    """Site verdict, more conservative than the raw compute() verdict:
    - related:      score > tau and score >= WEAK (unchanged)
    - width map:    below WEAK is 'unrelated'. The width map's own noise reaches ~0.01 (paper:
                    0.0093 for an independent model mapped the same way), and the pool is too
                    small to resolve that tail.
    - identity map: inconclusive only if score >= MARGIN x tau (tau is a max over 10-18 nulls and
                    undersamples the tail; pairs containing a pool member also lose that member
                    from their own null). Otherwise 'unrelated'."""
    s, tau = e["score"], e["null_max"]
    if tau is None:
        return None
    if s > tau and s >= WEAK:
        return "related"
    if e["map"].startswith("width-map"):
        return "unrelated"
    return "inconclusive" if s >= MARGIN * max(tau, 1e-12) else "unrelated"


def merge(site):
    res = json.loads(OUT.read_text())
    cat = json.loads((site / "catalog.json").read_text())
    ids = {m["id"] for m in cat["models"]}
    for e in res["edges"]:
        e["verdict"] = site_verdict(e)
        e["detected"] = None if e["null_max"] is None else bool(e["score"] > e["null_max"])
    new = [e for e in res["edges"] if e["a"] in ids and e["b"] in ids and e["verdict"] is not None]
    covered = {tuple(sorted((e["a"], e["b"]))) for e in new}
    keep = [e for e in cat["edges"] if e.get("scorer") != SCORER and not (
        e.get("scorer") == "site-sketch-estimate" and tuple(sorted((e["a"], e["b"]))) in covered)]
    cat["edges"] = keep + new
    cat["meta"]["site_exact"] = {"scorer": SCORER, "weak_threshold": WEAK, "margin": MARGIN, "built": res["built"],
                                 "source": "experimentsV2/site_all_pairs.py (outside the paper)",
                                 "definition": __doc__.split("Usage:")[0].strip() + "\n" + site_verdict.__doc__}
    js = json.dumps(cat, separators=(",", ":"), ensure_ascii=False)
    (site / "catalog.json").write_text(js)
    (site / "catalog.js").write_text("window.__CRS__=" + js + ";")
    by = {}
    for e in cat["edges"]:
        by.setdefault(e["a"], []).append(e)
        by.setdefault(e["b"], []).append(e)
    for mid in ids:
        p = site / "models" / f"{mid}.json"
        if p.exists():
            d = json.loads(p.read_text())
            d["edges"] = by.get(mid, [])
            p.write_text(json.dumps(d, separators=(",", ":"), ensure_ascii=False))
    print(f"merged {len(new)} exact pairs; {len(covered)} replace sketch estimates where present")


if __name__ == "__main__":
    if sys.argv[1:2] == ["merge"]:
        merge(Path(sys.argv[2]))
    else:
        compute(sys.argv[2:] or sorted(p.name for p in CACHE.iterdir() if (p / "products.npy").exists()))
