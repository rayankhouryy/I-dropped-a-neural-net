"""Apply the scoped paper edits (PAPER_SCOPE.md) to a COPY of the paper, to verify that they
compile and fit the page limits. Each 'before' must occur exactly once.

Usage: python3 -I experimentsV2/paper_scope/apply_scope.py /path/to/copy/paper/acl/paper/acl
Never point it at the real paper directory unless the edits have been approved.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

EDITS = {
    "section1_intro.tex": [
        ("M1",
         r"Given reference and suspect checkpoints with compatible residual architectures (same depth $L$ and residual width $d$), the verifier determines from weights alone whether they share weight-level ancestry.",
         r"Given reference and suspect checkpoints with compatible residual architectures, the verifier determines from weights alone whether they share weight-level ancestry."),
    ],
    "section2_background.tex": [
        ("M2",
         r"We assume white-box access and compatible residual architectures (same $L$ and $d$); cross-architecture comparisons are out of scope.",
         r"We assume white-box access and compatible residual architectures, whose depth and residual width may differ (Appendix~\ref{app:depth-width}). Cross-architecture comparisons are out of scope."),
    ],
    "section3_theory.tex": [
        ("H0",
         r"Individual factors $W_k$ are rectangular and do not share an input--output basis;",
         r"Individual factors $W_k$ are rectangular (for an MLP branch, $W_{\mathrm{in}} \in \mathbb{R}^{h \times d}$ and $W_{\mathrm{out}} \in \mathbb{R}^{d \times h}$, with hidden width $h$) and do not share an input--output basis;"),
        ("M3a",
         r"Given reference $A$ and suspect $B$ with $L$ blocks each, we form the gated similarity matrix",
         r"Given reference $A$ and suspect $B$ with $L_A$ and $L_B$ blocks, we form the $L_A \times L_B$ gated similarity matrix"),
        ("M3c",
         r"\pi^* = \arg\max_{\pi \in \mathcal{P}_L} \sum_{i} G_{i,\pi(i)}",
         r"\pi^* = \arg\max_{\pi \in \mathcal{P}} \sum_{(i,j) \in \pi} G_{ij}"),
        # M3b as applied (user chose the plain one-clause version, 2026-12-02).
        ("M3b",
         r"We recover the block correspondence via the Hungarian algorithm~\citep{kuhn1955hungarian}:",
         r"We match blocks one-to-one with the Hungarian algorithm~\citep{kuhn1955hungarian}, leaving the extra blocks of the deeper model unmatched when $L_A \neq L_B$:"),
        ("M4",
         r"\mathcal{L}(A, B) = \frac{1}{L} \sum_{\ell=1}^{L} G_{\ell,\pi^*(\ell)}",
         r"\mathcal{L}(A, B) = \frac{1}{\min(L_A, L_B)} \sum_{(i,j) \in \pi^*} G_{ij}"),
        # M9 (proposed 2026-12-02): the identity claim after Eq. 6 only holds at equal depth.
        ("M9",
         r"For derived checkpoints that preserve block order, $\pi^*$ should be the identity,",
         r"For derived checkpoints that keep the depth and block order of their parent, $\pi^*$ should be the identity,"),
        ("M5",
         r"Compatibility (same $L$ and $d$) is checked before scoring; the protocol returns \textsc{Incompatible} otherwise.",
         r"Different residual widths are first mapped onto each other (Appendix~\ref{app:depth-width})."),
    ],
    "section5_experiments.tex": [
        ("H1",
         r"(32 layers, $d{=}4096$, intermediate$=$11008, SwiGLU)",
         r"($L{=}32$, $d{=}4096$, $h{=}11008$, SwiGLU)"),
        ("C3",
         r"we train 2 root models ($L{=}16$, $d{=}48$, input$=$16)",
         r"we train 2 root models ($L{=}16$, $d{=}16$, $h{=}48$)"),
        ("C1",
         r"Dense rotations are not function-preserving when LayerNorm or RMSNorm has learned parameters (Limitations).",
         r"With RMSNorm, a dense rotation is function-preserving once the learned gains are folded into the adjacent weights~\citep{3737916.3741096}, and Appendix~\ref{app:depth-width} undoes it."),
        ("C4",
         r"We take the 52-pair MLP benchmark ($L{=}16$, $d{=}48$)",
         r"We take the 52-pair MLP benchmark ($L{=}16$, $d{=}16$, $h{=}48$)"),
        ("O1",
         r"Aligned Frobenius retains AUROC$=$1.0 on GPT-2 under permutation, but this is an artifact of the block-level Hungarian assignment: with only 6 blocks (vs.\ 16 in MLP), per-block norm statistics remain distinctive enough to recover correct layer correspondence even when within-block similarity is destroyed. Even so, aligned Frobenius has a thin margin on GPT-2, with a Gap-$Z$ of $+3.9$ both before and after permutation, against $+31.0$ for our score (Table~\ref{tab:baselines}, Appendix~\ref{app:laundering-gapz}). On MLP, permutation collapses its Gap-$Z$ from $+30.2$ to $-0.1$.",
         r"Aligned Frobenius keeps AUROC$=$1.0 on GPT-2 because its 6 blocks stay distinguishable by their norms. Its Gap-$Z$ is only $+3.9$ there, against $+31.0$ for our score, and on MLP, permutation collapses it from $+30.2$ to $-0.1$ (Appendix~\ref{app:laundering-gapz})."),
        ("O2",
         r"The key differentiator is computational cost. Re-Basin+scale solves $L$ Hungarian assignments per pair ($O(Ld^3)$ complexity), while our method computes branch products directly ($O(Ld^2 h)$). This yields 2$\times$ speedup on MLP (0.4ms vs 0.8ms) and 76$\times$ speedup on GPT-2 (5ms vs 388ms; see Appendix~\ref{app:latency} for detailed statistics).",
         r"The key differentiator is computational cost, since Re-Basin+scale needs $L$ Hungarian assignments per pair. Our method is 2$\times$ faster on MLP (0.4 vs 0.8\,ms) and 76$\times$ faster on GPT-2 (5 vs 388\,ms, Appendix~\ref{app:latency})."),
        ("O3",
         r"Section~\ref{sec:exp-baselines} showed that all weight-space baselines achieve AUROC$=$1.0 on clean benchmarks. We evaluate robustness to common post-training transformations that modify weights while preserving model behavior.",
         r"We now test post-training transformations that modify weights while preserving model behavior."),
        ("C5",
         r"For MLPs, we train 3 root models ($L{=}24$, $d{=}64$)",
         r"For MLPs, we train 3 root models ($L{=}24$, $d{=}24$, $h{=}64$)"),
        ("M6",
         r"Our score tracks shared parameters, and behavioral mimicry alone does not raise it (Appendix~\ref{app:gpt2-benchmark}).",
         r"Our score tracks shared parameters, and behavioral mimicry alone does not raise it (Appendix~\ref{app:gpt2-benchmark})." "\n\n"
         r"Public models that change depth or width keep the signal. Against their parents, SOLAR-10.7B~\citep{kim-etal-2024-solar} scores 0.847, and Minitron-4B-Depth and Minitron-4B-Width~\citep{sreenivas2024llmpruningdistillationpractice} score 0.840 and 0.674, while independent models given the same changes score at most $9.3\times10^{-3}$ (Appendix~\ref{app:depth-width})."),
        # M6b (proposed): the block similarities recover the documented depth recipes. SOLAR:
        # 0-23 + 8-31 (per-block argmax, depth_solar.json). Minitron paper (arXiv 2408.11796,
        # 1-based) removes layers 16-31, i.e. keeps 0-14 and 31 0-based = minitron.json.
        ("M6b_v1",
         r"retraining until the loss recovers gives 0.968. Independent models",
         r"retraining until the loss recovers gives 0.968. The block similarities also show which parent layer each block comes from, as documented for SOLAR and Minitron. Independent models"),
        ("M6b_v2",
         r"retraining until the loss recovers gives 0.968. Independent models",
         r"retraining until the loss recovers gives 0.968. In all three depth changes, the block similarities also show which parent layer each block comes from, matching the published recipes of SOLAR and Minitron. Independent models"),
        # Optional variant: adds our own random-layer cut of pythia-160m (the laundering case).
        ("M6_pythia",
         r"Our score tracks shared parameters, and behavioral mimicry alone does not raise it (Appendix~\ref{app:gpt2-benchmark}).",
         r"Our score tracks shared parameters, and behavioral mimicry alone does not raise it (Appendix~\ref{app:gpt2-benchmark})." "\n\n"
         r"Public models that change depth or width keep the signal. Against their parents, SOLAR-10.7B~\citep{kim-etal-2024-solar} scores 0.847, and Minitron-4B-Depth and Minitron-4B-Width~\citep{sreenivas2024llmpruningdistillationpractice} score 0.840 and 0.674. Keeping a random 6 of the 12 layers of \texttt{pythia-160m} and retraining until the loss recovers gives 0.968. Independent models given the same changes score at most $9.3\times10^{-3}$ (Appendix~\ref{app:depth-width})."),
    ],
    "section6_conclusion.tex": [
        ("CONC_T1",
         r"We introduced a data-free lineage detection score derived from checkpoint-specific structure in residual branch products. Across residual-MLP and GPT-2 benchmarks, the score separated fine-tuned, LoRA-merged, pruned, and quantized descendants from independently trained and distilled models, while distinguishing weight ancestry from behavioral similarity. Within-block laundering left it unchanged, and a recovery step restored detection after residual-coordinate permutations. It matched the nearest robust baseline at lower latency. Projection-pairing results across six language-model families and a public LLaMA-2 case study support the approach. The method is limited to compatible white-box residual checkpoints and does not establish ownership or direction of descent. It enables provenance auditing for open-weight language-model supply chains.",
         r"Training leaves traces in model weights. We showed that residual branch products exhibit a training-induced identity-aligned structure across diverse architectures, with evidence supporting gradient coupling as a mechanism. Beneath this shared structure lies a checkpoint-specific signature that survives post-training modifications. By isolating it, centered residual signatures (CRS) distinguish shared weight ancestry from behavioral similarity without training data, forward passes, or watermarks. They achieve perfect separation on our controlled benchmarks, survive permutation and rescaling laundering, and run 76$\times$ faster than the nearest robust baseline on GPT-2. Results on public language models, including checkpoints with modified depth and width, support their practical use. While CRS require compatible white-box residual architectures and establish neither ownership nor direction of descent, our findings reveal that model weights encode not only what a model has learned, but also evidence of where it came from. This opens a path toward provenance auditing across open-weight model supply chains."),
        ("CONC_T2",
         r"We introduced a data-free lineage detection score derived from checkpoint-specific structure in residual branch products. Across residual-MLP and GPT-2 benchmarks, the score separated fine-tuned, LoRA-merged, pruned, and quantized descendants from independently trained and distilled models, while distinguishing weight ancestry from behavioral similarity. Within-block laundering left it unchanged, and a recovery step restored detection after residual-coordinate permutations. It matched the nearest robust baseline at lower latency. Projection-pairing results across six language-model families and a public LLaMA-2 case study support the approach. The method is limited to compatible white-box residual checkpoints and does not establish ownership or direction of descent. It enables provenance auditing for open-weight language-model supply chains.",
         r"Training leaves traces in model weights. We showed that residual branch products exhibit a training-induced identity-aligned structure across diverse architectures, with evidence supporting gradient coupling as a mechanism. Beneath this shared structure lies a checkpoint-specific signature that survives post-training modifications. By isolating it, centered residual signatures (CRS) distinguish shared weight ancestry from behavioral similarity without training data, forward passes, or watermarks. They achieve perfect separation on our controlled benchmarks, survive permutation and rescaling laundering, and run 76$\times$ faster than the nearest robust baseline on GPT-2. Results on public language models, including checkpoints with modified depth and width, support their practical use. CRS require compatible white-box residual architectures and establish neither ownership nor direction of descent. Still, model weights encode not only what a model has learned, but also evidence of where it came from, which opens a path toward provenance auditing across open-weight model supply chains."),
        # CONC: the user's new Conclusion (2026-12-02), verbatim except 76x -> 76$\times$.
        ("CONC",
         r"We introduced a data-free lineage detection score derived from checkpoint-specific structure in residual branch products. Across residual-MLP and GPT-2 benchmarks, the score separated fine-tuned, LoRA-merged, pruned, and quantized descendants from independently trained and distilled models, while distinguishing weight ancestry from behavioral similarity. Within-block laundering left it unchanged, and a recovery step restored detection after residual-coordinate permutations. It matched the nearest robust baseline at lower latency. Projection-pairing results across six language-model families and a public LLaMA-2 case study support the approach. The method is limited to compatible white-box residual checkpoints and does not establish ownership or direction of descent. It enables provenance auditing for open-weight language-model supply chains.",
         r"Training leaves traces in model weights. We showed that residual branch products exhibit a training-induced identity-aligned structure across diverse architectures, with experimental evidence supporting gradient coupling as an underlying mechanism. Beneath this shared structure lies a checkpoint-specific signature that persists through substantial post-training modifications. By isolating this signature, centered residual signatures (CRS) distinguish shared weight ancestry from behavioral similarity without training data, forward passes, or proactively embedded watermarks. CRS achieves perfect separation on our controlled benchmarks, remains invariant under within-block permutations and reciprocal rescaling, and recovers lineage after residual-coordinate permutations, while being 76$\times$ faster than the nearest robust baseline on GPT-2 under within-block permutation. Validation on public language models, including checkpoints with modified depth and width, supports its practical applicability. While CRS requires compatible white-box residual architectures and establishes neither ownership nor direction of descent, our findings reveal that model weights encode not only what a model has learned, but also evidence of where it came from. This opens a path toward retrospective provenance auditing across open-weight model supply chains."),
        ("M8",
         r"Both checkpoints must share depth and residual width, so cross-architecture comparisons (e.g., LLaMA vs.\ GPT-2) and descendants that change depth or width are not yet supported.",
         r"Cross-architecture comparisons (e.g., LLaMA vs.\ GPT-2) are out of scope. Depth changes and width pruning are handled in Appendix~\ref{app:depth-width}, but rotate-and-slice compression~\citep{ICLR2024_316648eb}, which changes the residual basis block by block, remains open."),
        ("C7",
         r"use small MLPs ($d \le 64$)",
         r"use small MLPs ($d \le 24$)"),
        ("C2",
         r"Recovery undoes residual-coordinate permutations (Appendix~\ref{app:recovery}), and dense residual rotations change the outputs of models with learned normalization.",
         r"Recovery undoes residual-coordinate permutations (Appendix~\ref{app:recovery}). Dense residual rotations preserve the function once normalization gains are folded into the weights, and the embedding-fitted map of Appendix~\ref{app:depth-width} undoes them in simulation."),
    ],
    "appendix.tex": [
        ("H2a",
         r"uses depth-16 MLPs (in\_dim=16, hidden=48)",
         r"uses depth-16 MLPs ($d{=}16$, $h{=}48$)"),
        ("H2b",
         r"MLP reference models (in\_dim=24, hidden=64,",
         r"MLP reference models ($d{=}24$, $h{=}64$,"),
        ("H3",
         r"$d_{\mathrm{ff}}{=}1536$",
         r"$h{=}1536$"),
        ("H4",
         r"(32 layers, $d{=}4096$, intermediate$=$11008)",
         r"($L{=}32$, $d{=}4096$, $h{=}11008$)"),
        ("H5",
         r"$d_{\mathrm{ff}}{=}3072$",
         r"$h{=}3072$"),
        ("C6",
         r"We run this attack on depth-24 MLPs ($d{=}64$).",
         r"We run this attack on depth-24 MLPs ($d{=}24$, $h{=}64$)."),
        ("A1a",
         r"Mistral-7B-Instruct & \texttt{mistralai/Mistral-7B-Instruct-v0.1} & \texttt{b1e7b9fc50} \\",
         r"Mistral-7B-Instruct & \texttt{mistralai/Mistral-7B-Instruct-v0.1} & \texttt{b1e7b9fc50} \\" "\n"
         r"SOLAR-10.7B & \texttt{upstage/SOLAR-10.7B-v1.0} & \texttt{5a06298f37} \\"),
        ("A1b",
         r"LLaMA-3.1-8B-Instruct & \texttt{meta-llama/Llama-3.1-8B-Instruct} & \texttt{0e9e39f249} \\",
         r"LLaMA-3.1-8B-Instruct & \texttt{meta-llama/Llama-3.1-8B-Instruct} & \texttt{0e9e39f249} \\" "\n"
         r"Minitron-4B-Depth & \texttt{nvidia/Llama-3.1-Minitron-4B-Depth-Base} & \texttt{47f17b2c73} \\" "\n"
         r"Minitron-4B-Width & \texttt{nvidia/Llama-3.1-Minitron-4B-Width-Base} & \texttt{5205ef7d36} \\"),
        ("A1c",
         r"Yi-6B & \texttt{01-ai/Yi-6B} & \texttt{80080be87e} \\",
         r"Yi-6B & \texttt{01-ai/Yi-6B} & \texttt{80080be87e} \\" "\n"
         r"TinyLlama-1.1B & \texttt{TinyLlama/TinyLlama\_v1.1} & \texttt{ff3c701f24} \\"),
    ],
}

BIB = ""  # the user-supplied entries are now in custom.bib itself (2026-12-02)


M3_MVP = ("M3", r"Each term is a gated cosine similarity, so $\mathcal{L} \in [-1,1]$, and $\mathcal{L}(A,A) = 1$ exactly when every branch of $A$ passes the gate.",
          r"Each term is a gated cosine similarity, so $\mathcal{L} \in [-1,1]$, and $\mathcal{L}(A,A) = 1$ exactly when every branch of $A$ passes the gate. When the depths differ, $\pi^*$ is a rectangular assignment and the average runs over the $\min(L_A, L_B)$ matched pairs (Appendix~\ref{app:depth-width}).")

PROFILES = {
    "full": None,
    "mvp-final": {"keep": {t for edits in EDITS.values() for t, _, _ in edits}, "extra": {},
                  "appendix": "appendix_F_mvp.tex"},
    "mvp": {"keep": {"C1", "C2", "C3", "C4", "C5", "C6", "C7", "M1", "M2", "M5", "M6", "M8",
                     "O2", "O3", "A1a", "A1b", "A1c"},
            "extra": {"section3_theory.tex": [M3_MVP]}, "appendix": "appendix_F_mvp.tex"},
    "mvp+O1": {"keep": {"C1", "C2", "C3", "C4", "C5", "C6", "C7", "M1", "M2", "M5", "M6", "M8",
                        "O1", "O2", "O3", "A1a", "A1b", "A1c"},
               "extra": {"section3_theory.tex": [M3_MVP]}, "appendix": "appendix_F_mvp.tex"},
}


def selected(profile):
    prof = PROFILES[profile]
    if prof is None:
        return EDITS, "appendix_F_draft.tex"
    out = {f: [e for e in edits if e[0] in prof["keep"]] for f, edits in EDITS.items()}
    for f, extra in prof["extra"].items():
        out[f] = out.get(f, []) + extra
    return out, prof["appendix"]


def main(paper_dir, profile="full"):
    d = Path(paper_dir)
    edits_by_file, appendix_file = selected(profile)
    for fname, edits in edits_by_file.items():
        p = d / fname
        s = p.read_text()
        for tag, before, after in edits:
            n = s.count(before)
            if n == 0 and after in s:
                continue  # already applied
            if n != 1:
                raise SystemExit(f"{tag}: 'before' found {n} times in {fname}")
            s = s.replace(before, after)
        if fname == "appendix.tex":
            s = s.rstrip("\n") + "\n\n" + (HERE / appendix_file).read_text()
        p.write_text(s)
        print(f"{fname}: {len(edits)} edits applied")
    if BIB:
        bib = d.parent.parent / "custom.bib"
        bib.write_text(bib.read_text().rstrip("\n") + "\n" + BIB)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "full")
