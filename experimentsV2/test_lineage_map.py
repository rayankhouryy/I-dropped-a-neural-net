"""Checks for lineage_map.py. Run: python3 -I experimentsV2/test_lineage_map.py

1. J = I signatures match the paper's lineage_detection.residual_signature.
2. Exact width/depth/basis changes score 1 with the right map.
3. Swapping A and B gives the same score (fixed fit orientation).
4. Independent random products score near 1/d.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lineage_map as lm  # noqa: E402

rng = np.random.default_rng(0)
dA, L, n = 32, 8, 96


def rand_model(d=dA, depth=L, alpha=-0.3):
    Ms = [alpha * np.eye(d) + rng.standard_normal((d, d)) / d for _ in range(depth)]
    X = rng.standard_normal((d, n))
    return Ms, X


def orth(d):
    return np.linalg.qr(rng.standard_normal((d, d)))[0]


def check(name, ok):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    return ok


results = []
MsA, XA = rand_model()

# 1. matches the paper's signature
sys.path.insert(0, str(HERE.parent / "experiments" / "scripts"))
import lineage_detection as ldet  # noqa: E402
M = rng.standard_normal((dA, dA))
results.append(check("signature == paper residual_signature",
                     np.allclose(lm.signature(M), ldet.residual_signature(M), atol=1e-12)))

# 2a. coordinate subset + permutation (width 32 -> 24)
keep = np.sort(rng.choice(dA, 24, replace=False))
U = np.eye(24)[rng.permutation(24)] @ np.eye(dA)[keep]
MsB = [U @ A @ U.T for A in MsA]
XB = U @ XA
for meth in ["orth", "ls", "perm", "weights_only"]:
    r = lm.lineage_score(MsA, MsB, XA, XB, method=meth)
    results.append(check(f"subset 32->24 [{meth}] score={r['score']:.6f}", abs(r["score"] - 1) < 1e-6))

# 2b. duplication growth 32 -> 64
T = np.eye(2 * dA)[rng.permutation(2 * dA)] @ np.vstack([np.eye(dA), np.eye(dA)])
MsB = [T @ A @ np.linalg.pinv(T) for A in MsA]
XB = T @ XA
for meth in ["orth", "ls", "perm", "weights_only"]:
    r = lm.lineage_score(MsA, MsB, XA, XB, method=meth)
    results.append(check(f"duplicate 32->64 [{meth}] score={r['score']:.6f}", abs(r["score"] - 1) < 1e-6))

# 2c. dense rotation (same width)
Q = orth(dA)
MsB = [Q @ A @ Q.T for A in MsA]
XB = Q @ XA
for meth, want_one in [("orth", True), ("ls", True), ("perm", False), ("identity", False)]:
    r = lm.lineage_score(MsA, MsB, XA, XB, method=meth)
    ok = abs(r["score"] - 1) < 1e-6 if want_one else r["score"] < 0.3
    results.append(check(f"dense rotation [{meth}] score={r['score']:.6f} (expect {'1' if want_one else 'low'})", ok))

# 2d. per-block rotations with skip matrices (SliceGPT-style, no slicing)
Qs = [orth(dA) for _ in range(L + 1)]
MsB = [Qs[j + 1] @ MsA[j] @ Qs[j].T for j in range(L)]
skips = [Qs[j + 1] @ Qs[j].T for j in range(L)]
XB = Qs[0] @ XA
r = lm.lineage_score(MsA, MsB, XA, XB, method="orth", skipsB=skips)
results.append(check(f"per-block rotations, skips composed: score={r['score']:.6f}", abs(r["score"] - 1) < 1e-6))
r = lm.lineage_score(MsA, MsB, XA, XB, method="orth")
results.append(check(f"per-block rotations, skips ignored: score={r['score']:.4f} (expect low)", r["score"] < 0.3))
r = lm.lineage_score(MsB, MsA, XB, XA, method="orth", skipsA=skips)
results.append(check(f"per-block rotations, roles swapped: score={r['score']:.6f}", abs(r["score"] - 1) < 1e-6))

# 2e. depth change: drop 3 blocks (rectangular Hungarian), and depth up-scaling
MsB = [MsA[i] for i in range(L) if i not in (1, 4, 6)]
r = lm.lineage_score(MsA, MsB, XA, XA, method="identity")
results.append(check(f"drop 3 of 8 blocks: mean={r['score']:.6f} shared={r['shared_fraction']:.3f}",
                     abs(r["score"] - 1) < 1e-9 and abs(r["shared_fraction"] - 5 / 8) < 1e-9))
MsB = MsA[:6] + MsA[2:]
r = lm.lineage_score(MsA, MsB, XA, XA, method="identity")
results.append(check(f"up-scale 8->12 blocks: mean={r['score']:.6f} shared={r['shared_fraction']:.3f}",
                     abs(r["score"] - 1) < 1e-9))

# 3. symmetry
Ms2, X2 = rand_model()
Ms3, X3 = rand_model(d=24)
for meth in ["orth", "perm"]:
    a = lm.lineage_score(MsA, Ms2, XA, X2, method=meth)["score"]
    b = lm.lineage_score(Ms2, MsA, X2, XA, method=meth)["score"]
    results.append(check(f"swap symmetry, equal width [{meth}] |diff|={abs(a - b):.1e}", abs(a - b) < 1e-10))
for meth in ["orth", "ls", "perm"]:
    a = lm.lineage_score(MsA, Ms3, XA, X3, method=meth)["score"]
    b = lm.lineage_score(Ms3, MsA, X3, XA, method=meth)["score"]
    results.append(check(f"swap symmetry, 32 vs 24 [{meth}] |diff|={abs(a - b):.1e}", abs(a - b) < 1e-10))
a = lm.lineage_score(MsA, Ms2, XA, X2, method="ls")["score"]
b = lm.lineage_score(Ms2, MsA, X2, XA, method="ls")["score"]
print(f"[info] ls at equal width is not symmetric: |diff|={abs(a - b):.1e}")

# 4. independent models
s = [lm.lineage_score(MsA, rand_model()[0], XA, rand_model()[1], method="orth", how="diagonal")["score"]
     for _ in range(20)]
results.append(check(f"independent, diagonal: mean={np.mean(s):+.4f} sd={np.std(s):.4f} (1/d={1 / dA:.4f})",
                     abs(np.mean(s)) < 3 / dA))

# 5. width-normalized trace concentration is width-invariant for alpha*I
results.append(check("trace_concentration(alpha I) == 1 at any width",
                     all(abs(lm.trace_concentration(-0.2 * np.eye(d)) - 1) < 1e-12 for d in (8, 64))))

print(f"\n{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
