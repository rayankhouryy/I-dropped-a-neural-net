"""Map-then-score lineage score for checkpoints whose depth L or residual width d differ.

Conventions
-----------
Ms      list of branch products. Block l reads residual basis l and writes basis l+1.
skips   optional list of skip matrices S_l, x_{l+1} = S_l x_l + F_l(x_l). None means identity
        skips (a standard residual network). SliceGPT-style descendants carry explicit S_l.
X       anchor matrix (d x n). Column k is the residual-stream vector the model writes for
        anchor input k: token-embedding rows (transposed) for LMs, input-embedding columns
        in the toy. Both models must use the same n anchor inputs (shared tokens).
U       residual map with x_B ~ U x_A, shape (d_B, d_A).

Score
-----
1. Fit U0 from the anchors in a fixed orientation: the narrower model's anchors are
   regressed on the wider model's (on A's when widths match). Swapping A and B therefore
   fits the same map, so the score stays symmetric for every estimator at unequal widths,
   and for the orthogonal and permutation estimators at equal widths.
2. Per-boundary maps for B: U_j = S^B_{j-1} ... S^B_0 U0. With identity skips U_j = U0.
3. Map the wider model's products into the narrower model's frame:
     d_B <= d_A:  A_i  ->  U_{j+1} A_i U_j^+   compared with B_j, identity image J_j = S^B_j
     d_B >  d_A:  B_j  ->  U_{j+1}^+ B_j U_j   compared with A_i, identity image J = I
4. Generalized centering R = M - <M,J>/<J,J> J. With J = I this is the paper's
   R = M - tr(M)/d I. Unit-normalize vec(R).
5. Cosine matrix G (L_A x L_B). Diagonal matching (same depth, the paper's public-checkpoint
   score) or rectangular Hungarian matching. Report the mean over matched pairs (the paper's
   L when depths match) and sum / max(L_A, L_B) (fraction of blocks shared).

Norm gains: `fold_gain` multiplies the input side of each product by the pre-branch norm
gain, M = W_out W_in diag(gamma) (RMSNorm), or projects out the mean direction on both sides
for LayerNorm, M = C W_out W_in diag(gamma) C with C = I - 11^T/d. Folded products are what
a dense residual rotation preserves once the gains are absorbed into W_in.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

EPS = 1e-30


# ----------------------------------------------------------------- products
def fold_gain(M, gamma, norm="rms"):
    """Fold a pre-branch norm gain into a branch product (see module docstring)."""
    Mf = M * gamma[None, :]
    if norm == "ln":
        Mf = Mf - Mf.mean(0, keepdims=True)
        Mf = Mf - Mf.mean(1, keepdims=True)
    return Mf


# ----------------------------------------------------------------- signatures
def center(M, J=None):
    if J is None:
        d = M.shape[0]
        R = M.copy()
        R[np.diag_indices(d)] -= np.trace(M) / d
        return R
    return M - (np.vdot(J, M) / np.vdot(J, J)) * J


def signature(M, J=None):
    R = np.asarray(center(np.asarray(M, dtype=np.float64), J), dtype=np.float64)
    return (R / (np.linalg.norm(R) + EPS)).ravel()


def trace_concentration(M, J=None):
    """Width-normalized trace concentration |<M,J>| / (||M|| ||J||). With J = I this is
    s(M)/sqrt(d) in the paper's notation, so it lies in [0, 1] at every width."""
    J = np.eye(M.shape[0]) if J is None else J
    return float(abs(np.vdot(J, M)) / (np.linalg.norm(M) * np.linalg.norm(J) + EPS))


# ----------------------------------------------------------------- anchor maps
def _polar(Z):
    """Nearest matrix with orthonormal rows (wide Z) or columns (tall Z)."""
    P, _, Qt = np.linalg.svd(Z, full_matrices=False)
    return P @ Qt


def _ridge(Y, X, lam=1e-6):
    """argmin_W ||Y - W X||_F + ridge. Y (p x n), X (q x n) -> W (p x q)."""
    K = X @ X.T
    lam = lam * np.trace(K) / K.shape[0]
    return np.linalg.solve(K + lam * np.eye(K.shape[0]), X @ Y.T).T


def _perm(Y, X):
    """Partial permutation W (p x q, p <= q): one distinct wide coordinate per narrow one,
    matched by the correlation of their anchor profiles."""
    Yc = Y - Y.mean(1, keepdims=True)
    Xc = X - X.mean(1, keepdims=True)
    Yc = Yc / (np.linalg.norm(Yc, axis=1, keepdims=True) + EPS)
    Xc = Xc / (np.linalg.norm(Xc, axis=1, keepdims=True) + EPS)
    C = Yc @ Xc.T
    r, c = linear_sum_assignment(-C)
    W = np.zeros_like(C)
    W[r, c] = 1.0
    return W


def fit_map(XA, XB, method, rng=None):
    """U (d_B x d_A) with x_B ~ U x_A. Methods: identity, orth, ls, perm, random.

    orth: classical orthogonal Procrustes at equal widths (symmetric, exact for rotations
    and permutations). At unequal widths, the polar factor of the least-squares map: plain
    projection Procrustes is biased when the anchor covariance is not isotropic (a pure
    coordinate subset scored 0.93 in test 2a), while polar(LS) recovers it exactly."""
    dA, dB = XA.shape[0], XB.shape[0]
    if method == "identity":
        if dA != dB:
            raise ValueError("identity map needs equal widths")
        return np.eye(dB)
    narrow_is_B = dB <= dA
    Y, X = (XB, XA) if narrow_is_B else (XA, XB)
    if method == "orth":
        W = _polar(Y @ X.T) if dA == dB else _polar(_ridge(Y, X))
    elif method == "ls":
        W = _ridge(Y, X)
    elif method == "perm":
        W = _perm(Y, X)
    elif method == "random":
        rng = rng or np.random.default_rng(0)
        W = _polar(rng.standard_normal((Y.shape[0], X.shape[0])))
    else:
        raise ValueError(method)
    return W if narrow_is_B else np.linalg.pinv(W)


# ----------------------------------------------------------------- weights-only map
def _coord_descriptors(Ms):
    cols = []
    for M in Ms:
        R = center(np.asarray(M, dtype=np.float64))
        cols += [np.linalg.norm(R, axis=1), np.linalg.norm(R, axis=0)]
    F = np.stack(cols, 1)
    return F / (np.linalg.norm(F, axis=1, keepdims=True) + EPS)


def _assign(C):
    """Rows of the narrower model -> columns of the wider one (C is p x q, p <= q)."""
    r, c = linear_sum_assignment(-C)
    out = np.empty(C.shape[0], dtype=int)
    out[r] = c
    return out


def fit_map_weights_only(MsA, MsB, n_refine=10):
    """Weights-only map for coordinate subsets and duplication (App. B.3 generalized):
    row/column-norm descriptors, one-to-one assignment from the narrower model's
    coordinates into the wider model's, then graph-matching refinement
    max_W sum_l <W R^wide_l W^T, R^narrow_l>. Needs equal depth and identity skips."""
    if len(MsA) != len(MsB):
        raise ValueError("weights-only map needs equal depth")
    dA, dB = MsA[0].shape[0], MsB[0].shape[0]
    narrow_is_B = dB <= dA
    Mn, Mw = (MsB, MsA) if narrow_is_B else (MsA, MsB)
    cols = _assign(_coord_descriptors(Mn) @ _coord_descriptors(Mw).T)
    Rn = [center(np.asarray(M, dtype=np.float64)) for M in Mn]
    Rw = [center(np.asarray(M, dtype=np.float64)) for M in Mw]
    Rn = [R / (np.linalg.norm(R) + EPS) for R in Rn]
    Rw = [R / (np.linalg.norm(R) + EPS) for R in Rw]
    dn, dw = Mn[0].shape[0], Mw[0].shape[0]
    for _ in range(n_refine):
        W = np.zeros((dn, dw))
        W[np.arange(dn), cols] = 1.0
        Gr = sum(rn @ W @ rw.T + rn.T @ W @ rw for rn, rw in zip(Rn, Rw))
        new = _assign(Gr)
        if np.array_equal(new, cols):
            break
        cols = new
    W = np.zeros((dn, dw))
    W[np.arange(dn), cols] = 1.0
    return (W if narrow_is_B else W.T), cols


# ----------------------------------------------------------------- scoring
def _frames(U0, n_blocks, skips):
    frames = [U0]
    for j in range(n_blocks):
        frames.append(frames[-1] if skips is None else skips[j] @ frames[-1])
    return frames


def similarity_matrix(MsA, MsB, U0, skipsA=None, skipsB=None, gate_tau=None):
    """Cosine matrix G (L_A x L_B) between centered signatures in the narrower frame."""
    if skipsA is not None:
        if skipsB is not None:
            raise NotImplementedError("both models carry skip matrices")
        return similarity_matrix(MsB, MsA, np.linalg.pinv(U0), skipsA=None,
                                 skipsB=skipsA, gate_tau=gate_tau).T
    dB, dA = U0.shape
    LA, LB = len(MsA), len(MsB)
    frames = _frames(U0, LB, skipsB)
    G = np.zeros((LA, LB))
    S = np.zeros((LA, LB, 2)) if gate_tau else None
    if dB <= dA:
        JB = [None if skipsB is None else skipsB[j] for j in range(LB)]
        PhiB = [signature(MsB[j], JB[j]) for j in range(LB)]
        if skipsB is None:
            P = np.linalg.pinv(U0)
            mapped = [U0 @ A @ P for A in MsA]
            PhiA = np.stack([signature(m) for m in mapped])
            G = PhiA @ np.stack(PhiB).T
            if gate_tau:
                sA = [trace_concentration(m) for m in mapped]
                sB = [trace_concentration(M) for M in MsB]
                S[..., 0], S[..., 1] = np.array(sA)[:, None], np.array(sB)[None, :]
        else:
            pinvs = [np.linalg.pinv(F) for F in frames]
            for i, A in enumerate(MsA):
                for j in range(LB):
                    m = frames[j + 1] @ A @ pinvs[j]
                    G[i, j] = signature(m, JB[j]) @ PhiB[j]
                    if gate_tau:
                        S[i, j] = trace_concentration(m, JB[j]), trace_concentration(MsB[j], JB[j])
    else:
        PhiA = np.stack([signature(A) for A in MsA])
        mapped = [np.linalg.pinv(frames[j + 1]) @ MsB[j] @ frames[j] for j in range(LB)]
        G = PhiA @ np.stack([signature(m) for m in mapped]).T
        if gate_tau:
            sA = [trace_concentration(A) for A in MsA]
            sB = [trace_concentration(m) for m in mapped]
            S[..., 0], S[..., 1] = np.array(sA)[:, None], np.array(sB)[None, :]
    if gate_tau:
        G = G * np.minimum(np.minimum(S[..., 0], S[..., 1]) / gate_tau, 1.0)
    return G


def match(G, how="hungarian"):
    """Returns (mean over matched pairs, sum / max(L_A, L_B), assignment)."""
    LA, LB = G.shape
    if how == "diagonal":
        if LA != LB:
            raise ValueError("diagonal matching needs equal depth")
        v = np.diag(G)
        return float(v.mean()), float(v.sum() / max(LA, LB)), np.arange(LA)
    r, c = linear_sum_assignment(-G)
    v = G[r, c]
    return float(v.mean()), float(v.sum() / max(LA, LB)), c


def lineage_score(MsA, MsB, XA=None, XB=None, method="orth", how="hungarian",
                  skipsA=None, skipsB=None, U0=None, rng=None, gate_tau=None):
    """One call: fit the map (unless U0 is given), build G, match. Returns a dict."""
    if U0 is None:
        if method == "weights_only":
            U0, _ = fit_map_weights_only(MsA, MsB)
        else:
            U0 = fit_map(XA, XB, method, rng=rng)
    G = similarity_matrix(MsA, MsB, U0, skipsA=skipsA, skipsB=skipsB, gate_tau=gate_tau)
    mean, frac, assign = match(G, how)
    return {"score": mean, "shared_fraction": frac, "assignment": assign, "G": G, "U0": U0}
