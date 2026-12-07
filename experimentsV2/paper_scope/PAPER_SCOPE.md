# Paper scope: depth and width extension (camera-ready)

Locations refer to `acl_latex_line_numbered.pdf` in this folder: the current camera-ready
source built with ACL line numbers on (same layout and pages as your final build).

Verified: all edits below, applied together to a copy, compile with no undefined references
or citations and no new overfull boxes. The main text then ends at p.9, right column, line 667
(about 5 lines to spare). Ethics, Limitations, and the AI statement end on p.10. The PDF grows
from 21 to 23 pages (appendix only).

C = correction (recommended regardless). M = extension in the main text. O = cut that pays
for the M edits. A = appendix.

## MVP plan (agreed scope; profile `mvp-final` in apply_scope.py)

All items below, with Appendix F taken from `appendix_F_mvp.tex` (the draft minus the toy
paragraph). Verified on a copy: the main text ends at p.9 R line 667, Ethics, Limitations, and
the AI statement end on p.10, 23 pages, no undefined references.

Order of review (one approval per batch):

1. Corrections: C1, C2 (RMSNorm rotations), then C3 to C7 (MLP width notation).
2. Appendix: A2 (Appendix F), A1 (Table 8 rows), A3 (bib entries). This batch goes first in the
   main-text sense, because the M edits reference Appendix F.
3. Scope statements: M1, M2, M5, M8.
4. Method: M3a, M3b, M3c, M4.
5. Results paragraph: M6.
6. Cuts: O1, O2, O3 (needed: without O1 the main text spills onto p.10).
7. Final build: page limits, references, overfull boxes, and a look at p.9, p.10, and Appendix F.

## C1. §4.2

**Where:** p.7, right column, lines 541-543 (`section5_experiments.tex`, line 75)

**Why:** Incorrect for RMSNorm: once the learned gains are folded into the adjacent weights, a dense residual rotation is exactly function-preserving (toy output change 3e-6). QuaRot does this to LLaMA models, and our current score falls to null on such a copy (toy 0.031).

**Before:**
```latex
Dense rotations are not function-preserving when LayerNorm or RMSNorm has learned parameters (Limitations).
```

**After:**
```latex
With RMSNorm, a dense rotation is function-preserving once the learned gains are folded into the adjacent weights~\citep{ashkboos2024quarot}, and Appendix~\ref{app:depth-width} undoes it.
```

## C2. Limitations

**Where:** p.10, right column, lines 737-740 (`section6_conclusion.tex`, line 25)

**Why:** Same correction as C1.

**Before:**
```latex
Recovery undoes residual-coordinate permutations (Appendix~\ref{app:recovery}), and dense residual rotations change the outputs of models with learned normalization.
```

**After:**
```latex
Recovery undoes residual-coordinate permutations (Appendix~\ref{app:recovery}). Dense residual rotations preserve the function once normalization gains are folded into the weights, and the embedding-fitted map of Appendix~\ref{app:depth-width} undoes them in simulation.
```

## C3. §4.1

**Where:** p.6, right column, lines 443-444 (`section5_experiments.tex`, line 7)

**Why:** In these MLPs the residual width is the input width; 48 is the MLP hidden width (Appendix A lists in_dim=16, hidden=48).

**Before:**
```latex
we train 2 root models ($L{=}16$, $d{=}48$, input$=$16)
```

**After:**
```latex
we train 2 root models ($L{=}16$, $d{=}16$, MLP width 48)
```

## C4. §4.2

**Where:** p.7, right column, lines 552-553 (`section5_experiments.tex`, line 77)

**Why:** Same notation fix as C3.

**Before:**
```latex
We take the 52-pair MLP benchmark ($L{=}16$, $d{=}48$)
```

**After:**
```latex
We take the 52-pair MLP benchmark ($L{=}16$, $d{=}16$)
```

## C5. §4.3

**Where:** p.9, left column, line 623 (`section5_experiments.tex`, line 141)

**Why:** Same notation fix (in_dim=24, hidden=64).

**Before:**
```latex
For MLPs, we train 3 root models ($L{=}24$, $d{=}64$)
```

**After:**
```latex
For MLPs, we train 3 root models ($L{=}24$, $d{=}24$, MLP width 64)
```

## C6. Appendix D.7

**Where:** p.19, right column, line 1314 (`appendix.tex`, line 468)

**Why:** Same notation fix (lineage_section6_attacks.py:204 uses depth 24, hidden 64, in_dim 24).

**Before:**
```latex
We run this attack on depth-24 MLPs ($d{=}64$).
```

**After:**
```latex
We run this attack on depth-24 MLPs ($d{=}24$, MLP width 64).
```

## C7. Limitations

**Where:** p.10, right column, line 734 (`section6_conclusion.tex`, line 23)

**Why:** Residual width of the attack and graft MLPs is at most 24.

**Before:**
```latex
use small MLPs ($d \le 64$)
```

**After:**
```latex
use small MLPs ($d \le 24$)
```

## M1. §1

**Where:** p.1, right column, lines 49-53 (`section1_intro.tex`, line 34)

**Why:** Drops the same-L-and-d restriction from the task statement. Details go to §2 and Appendix F. This edit shortens the text.

**Before:**
```latex
Given reference and suspect checkpoints with compatible residual architectures (same depth $L$ and residual width $d$), the verifier determines from weights alone whether they share weight-level ancestry.
```

**After:**
```latex
Given reference and suspect checkpoints with compatible residual architectures, the verifier determines from weights alone whether they share weight-level ancestry.
```

## M2. §2.1

**Where:** p.3, left column, lines 137-139 (`section2_background.tex`, line 5)

**Why:** States the new scope, with a pointer to Appendix F.

**Before:**
```latex
We assume white-box access and compatible residual architectures (same $L$ and $d$); cross-architecture comparisons are out of scope.
```

**After:**
```latex
We assume white-box access and compatible residual architectures, whose depth and residual width may differ (Appendix~\ref{app:depth-width}). Cross-architecture comparisons are out of scope.
```

## M3a. §3.3

**Where:** p.5, right column, lines 364-365 (`section3_theory.tex`, line 77)

**Why:** Block counts may differ.

**Before:**
```latex
Given reference $A$ and suspect $B$ with $L$ blocks each, we form the gated similarity matrix
```

**After:**
```latex
Given reference $A$ and suspect $B$ with $L_A$ and $L_B$ blocks, we form the $L_A \times L_B$ gated similarity matrix
```

## M3b. §3.3

**Where:** p.5, right column, lines 369-371 (`section3_theory.tex`, line 81)

**Why:** The assignment is rectangular when depths differ.

**Before:**
```latex
We recover the block correspondence via the Hungarian algorithm~\citep{kuhn1955hungarian}:
```

**After:**
```latex
We recover the block correspondence via the Hungarian algorithm~\citep{kuhn1955hungarian}, over one-to-one assignments $\mathcal{P}$ that are rectangular when $L_A \neq L_B$:
```

## M3c. §3.3

**Where:** p.5, right column, line 372 (Eq. 6) (`section3_theory.tex`, line 83)

**Why:** Assignment set no longer tied to L.

**Before:**
```latex
\pi^* = \arg\max_{\pi \in \mathcal{P}_L} \sum_{i} G_{i,\pi(i)}
```

**After:**
```latex
\pi^* = \arg\max_{\pi \in \mathcal{P}} \sum_{i} G_{i,\pi(i)}
```

## M4. §3.4

**Where:** p.5, right column, line 396 (Eq. 7) (`section3_theory.tex`, line 91)

**Why:** Averages the min(L_A, L_B) matched pairs. Identical to the current score when L_A = L_B.

**Before:**
```latex
\mathcal{L}(A, B) = \frac{1}{L} \sum_{\ell=1}^{L} G_{\ell,\pi^*(\ell)}
```

**After:**
```latex
\mathcal{L}(A, B) = \frac{1}{\min(L_A, L_B)} \sum_{(i,j) \in \pi^*} G_{ij}
```

## M5. §3.4

**Where:** p.6, left column, lines 426-428 (`section3_theory.tex`, line 99)

**Why:** Replaces the Incompatible rule.

**Before:**
```latex
Compatibility (same $L$ and $d$) is checked before scoring; the protocol returns \textsc{Incompatible} otherwise.
```

**After:**
```latex
Different residual widths are first mapped onto each other (Appendix~\ref{app:depth-width}).
```

## O1. §4.2

**Where:** p.8, left column, lines 569-580 (`section5_experiments.tex`, line 107)

**Why:** Cut to pay for the additions: condenses the aligned-Frobenius aside, keeping its numbers.

**Before:**
```latex
Aligned Frobenius retains AUROC$=$1.0 on GPT-2 under permutation, but this is an artifact of the block-level Hungarian assignment: with only 6 blocks (vs.\ 16 in MLP), per-block norm statistics remain distinctive enough to recover correct layer correspondence even when within-block similarity is destroyed. Even so, aligned Frobenius has a thin margin on GPT-2, with a Gap-$Z$ of $+3.9$ both before and after permutation, against $+31.0$ for our score (Table~\ref{tab:baselines}, Appendix~\ref{app:laundering-gapz}). On MLP, permutation collapses its Gap-$Z$ from $+30.2$ to $-0.1$.
```

**After:**
```latex
Aligned Frobenius keeps AUROC$=$1.0 on GPT-2 because its 6 blocks stay distinguishable by their norms. Its Gap-$Z$ is only $+3.9$ there, against $+31.0$ for our score, and on MLP permutation collapses it from $+30.2$ to $-0.1$ (Appendix~\ref{app:laundering-gapz}).
```

## O2. §4.2

**Where:** p.8, left column, lines 581-587 (`section5_experiments.tex`, line 107)

**Why:** Cut: the complexity comparison is already stated at p.7 R lines 545-548.

**Before:**
```latex
The key differentiator is computational cost. Re-Basin+scale solves $L$ Hungarian assignments per pair ($O(Ld^3)$ complexity), while our method computes branch products directly ($O(Ld^2 h)$). This yields 2$\times$ speedup on MLP (0.4ms vs 0.8ms) and 76$\times$ speedup on GPT-2 (5ms vs 388ms; see Appendix~\ref{app:latency} for detailed statistics).
```

**After:**
```latex
The key differentiator is computational cost, since Re-Basin+scale needs $L$ Hungarian assignments per pair. Our method is 2$\times$ faster on MLP (0.4 vs 0.8\,ms) and 76$\times$ faster on GPT-2 (5 vs 388\,ms, Appendix~\ref{app:latency}).
```

## O3. §4.3

**Where:** p.9, left column, lines 618-622 (`section5_experiments.tex`, line 139)

**Why:** Cut: drops a recap of §4.1.

**Before:**
```latex
Section~\ref{sec:exp-baselines} showed that all weight-space baselines achieve AUROC$=$1.0 on clean benchmarks. We evaluate robustness to common post-training transformations that modify weights while preserving model behavior.
```

**After:**
```latex
We now test post-training transformations that modify weights while preserving model behavior.
```

## M6. §4.3

**Where:** p.9, right column, after line 650 (new paragraph at the end of §4.3) (`section5_experiments.tex`, line 167)

**Why:** Real-model depth and width results in the main text. Details in Appendix F, Tables 25-26.

**Before:**
```latex
Our score tracks shared parameters, and behavioral mimicry alone does not raise it (Appendix~\ref{app:gpt2-benchmark}).
```

**After:**
```latex
Our score tracks shared parameters, and behavioral mimicry alone does not raise it (Appendix~\ref{app:gpt2-benchmark}).

Public models that change depth or width keep the signal. Against their parents, SOLAR-10.7B~\citep{kim2024solar} scores 0.847, and Minitron-4B-Depth and Minitron-4B-Width~\citep{sreenivas2024minitron} score 0.840 and 0.674, while independent models given the same changes stay below $9.3\times10^{-3}$ (Appendix~\ref{app:depth-width}).
```

## M8. Limitations

**Where:** p.10, left column, lines 705-708 (`section6_conclusion.tex`, line 19)

**Why:** States what is now supported and what is not.

**Before:**
```latex
Both checkpoints must share depth and residual width, so cross-architecture comparisons (e.g., LLaMA vs.\ GPT-2) and descendants that change depth or width are not yet supported.
```

**After:**
```latex
Cross-architecture comparisons (e.g., LLaMA vs.\ GPT-2) are out of scope. Changes of depth and width pruning are handled in Appendix~\ref{app:depth-width}, while rotate-and-slice compression needs a separately calibrated threshold.
```

## A1a. Appendix A

**Where:** p.14, Table 8, after the Mistral-7B-Instruct row (`appendix.tex`, line 33)

**Why:** Pin the new public checkpoint.

**Before:**
```latex
Mistral-7B-Instruct & \texttt{mistralai/Mistral-7B-Instruct-v0.1} & \texttt{b1e7b9fc50} \\
```

**After:**
```latex
Mistral-7B-Instruct & \texttt{mistralai/Mistral-7B-Instruct-v0.1} & \texttt{b1e7b9fc50} \\
SOLAR-10.7B & \texttt{upstage/SOLAR-10.7B-v1.0} & \texttt{5a06298f37} \\
```

## A1b. Appendix A

**Where:** p.14, Table 8, after the LLaMA-3.1-8B-Instruct row (`appendix.tex`, line 38)

**Why:** Pin the new public checkpoints.

**Before:**
```latex
LLaMA-3.1-8B-Instruct & \texttt{meta-llama/Llama-3.1-8B-Instruct} & \texttt{0e9e39f249} \\
```

**After:**
```latex
LLaMA-3.1-8B-Instruct & \texttt{meta-llama/Llama-3.1-8B-Instruct} & \texttt{0e9e39f249} \\
Minitron-4B-Depth & \texttt{nvidia/Llama-3.1-Minitron-4B-Depth-Base} & \texttt{47f17b2c73} \\
Minitron-4B-Width & \texttt{nvidia/Llama-3.1-Minitron-4B-Width-Base} & \texttt{5205ef7d36} \\
```

## A1c. Appendix A

**Where:** p.14, Table 8, after the Yi-6B row (`appendix.tex`, line 26)

**Why:** Pin the new public checkpoint.

**Before:**
```latex
Yi-6B & \texttt{01-ai/Yi-6B} & \texttt{80080be87e} \\
```

**After:**
```latex
Yi-6B & \texttt{01-ai/Yi-6B} & \texttt{80080be87e} \\
TinyLlama-1.1B & \texttt{TinyLlama/TinyLlama\_v1.1} & \texttt{ff3c701f24} \\
```

## A2. New Appendix F

**Where:** after p.21, right column, line 1380 (end of Appendix E; end of `appendix.tex`).

**Before:** (nothing)

**After:** the full section in `appendix_F_draft.tex`: Depth, Width, and Dense-changes paragraphs,
Table 25 (real depth changes), Table 26 (width changes and nulls under each map), and short
Depth results, Width results, and Controlled check paragraphs.

## A3. Bibliography (`custom.bib`)

**Where:** `paper/acl/custom.bib` (references section).

**After:** five new entries in `apply_scope.py` (BIB): kim2024solar, sreenivas2024minitron,
zhang2024tinyllama, ashkboos2024quarot, ashkboos2024slicegpt. Check the author lists against the
papers before adding, as in the citation audit.
