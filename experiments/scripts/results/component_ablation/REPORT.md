# E4 — Component Ablation — Appendix Report

**Paper:** *Training Leaves Traces*. **Reviewer:** VXDT (V4). **Pairs:** 27 (test roots [5, 6, 7]).

**Question:** Do the scorer's components — trace gating, Hungarian matching, aggregation, and centering — each contribute to discrimination? Centered and uncentered both reach AUROC 1.0 on the clean benchmark (AUROC is saturated); the margin and Gap-`Z`, and behavior under a global residual permutation, are what separate the components.

All numbers are post-hoc re-scoring of cached GPT-2 branch products (`phase1_roots.pkl` / `phase2_descendants.pkl`) — CPU-only, no retraining, no forward passes. The default corner (gated + Hungarian + mean + centered) is asserted bit-identical to `evaluation.compute_lineage_score`.

## Seeds

- Permutation seeds: `make_global_permutation(d, 9000 + 1000*s + pos_idx)`, `s = 0..4`; applied to positive suspects only, no recovery.

## Gate diagnostics

- `tau_s` (loaded) = 1.20208; recomputed = 1.20208.

- Reference-branch `s(M)` in [1.202, 4.431]; suspect `s(M)` in [1.136, 4.508].

- `min(suspect s)/tau_s = 0.9192` — <1: gate ATTENUATES (gated != ungated).

- Empirically, gated == ungated (AUROC & Gap-Z): **False**.

## Trace gating

| Variant | AUROC | Gap-Z | Gap-Z (pooled) | margin | max neg | min pos |
|---|--:|--:|--:|--:|--:|--:|
| on | 1.000 | +1387.9 | +28.5 | +0.8469 | 0.0043 | 0.8512 |
| off | 1.000 | +2269.1 | +29.1 | +0.8579 | 0.0043 | 0.8623 |

## Block alignment

| Variant | AUROC | Gap-Z | Gap-Z (pooled) | margin | max neg | min pos |
|---|--:|--:|--:|--:|--:|--:|
| hungarian | 1.000 | +1387.9 | +28.5 | +0.8469 | 0.0043 | 0.8512 |
| fixed | 1.000 | +583.4 | +28.5 | +0.8496 | 0.0017 | 0.8512 |

## Aggregation

| Variant | AUROC | Gap-Z | Gap-Z (pooled) | margin | max neg | min pos |
|---|--:|--:|--:|--:|--:|--:|
| mean | 1.000 | +1387.9 | +28.5 | +0.8469 | 0.0043 | 0.8512 |
| min | 1.000 | +2467.2 | +23.9 | +0.8199 | 0.0021 | 0.8220 |
| trimmed | 1.000 | +1139.4 | +26.7 | +0.8447 | 0.0043 | 0.8490 |

## Signature centering (clean)

| Variant | AUROC | Gap-Z | Gap-Z (pooled) | margin | max neg | min pos |
|---|--:|--:|--:|--:|--:|--:|
| centered | 1.000 | +1387.9 | +28.5 | +0.8469 | 0.0043 | 0.8512 |
| uncentered | 1.000 | +740.2 | +28.1 | +0.8256 | 0.0283 | 0.8539 |

## Signature centering under global permutation `P`

| Variant | AUROC (mean±std) | Gap-Z (mean±std) | mean pos | max neg |
|---|--:|--:|--:|--:|
| centered | 0.425 ± 0.072 | +0.9 ± 0.3 | 0.0024 | 0.0043 |
| uncentered | 0.613 ± 0.038 | +10.4 ± 0.1 | 0.0260 | 0.0283 |

*Cached-`Ms` signature-discrimination test (no recovery). E1 (`results/laundering/e1_global_perm`) certifies the permutation is exactly function-preserving on real checkpoints, so this measures the signature, not the attack's validity. Because `P·I·P^T = I`, the uncentered signature retains a spurious identity floor under `P` while the centered signature collapses — the two are no longer tied.*

## Reconciliation & sanity checks

- Default corner == `compute_lineage_score`: **True**.
- Centering (fixed+ungated+mean) reproduces `centering_ablation.json`: **N/A** (uncentered max-neg 0.0279, centered 0.0017).

## Files

- `e4_full.json` — config, seeds, tau_s, gate diagnostics, per-axis cells, reconciliation, sanity checks.
- `summary.csv` — one row per (axis, variant, seed).
- `by_cell/<axis>__<variant>.json` — per-cell scores + per-pair rows.
- `component_ablation_table.tex` — per-axis booktabs tables.
- Wall time: 1.8s (CPU).
