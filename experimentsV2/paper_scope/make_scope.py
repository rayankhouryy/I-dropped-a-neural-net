"""Write PAPER_SCOPE.md from the verified edit list in apply_scope.py.
Locations (page, column, lines) refer to the line-numbered build of the current camera-ready
(acl_latex_line_numbered.pdf, same layout as the final build).
Usage: python3 -I experimentsV2/paper_scope/make_scope.py"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from apply_scope import EDITS  # noqa: E402

PAPER = HERE.parent.parent / "paper" / "acl" / "paper" / "acl"

LOC = {  # id: (where in the PDF, section, why)
    "C1": ("p.7, right column, lines 541-543", "§4.2", "Incorrect for RMSNorm: once the learned gains are folded into the adjacent weights, a dense residual rotation is exactly function-preserving (toy output change 3e-6). QuaRot does this to LLaMA models, and our current score falls to null on such a copy (toy 0.031)."),
    "C2": ("p.10, right column, lines 737-740", "Limitations", "Same correction as C1."),
    "C3": ("p.6, right column, lines 443-444", "§4.1", "In these MLPs the residual width is the input width; 48 is the MLP hidden width (Appendix A lists in_dim=16, hidden=48)."),
    "C4": ("p.7, right column, lines 552-553", "§4.2", "Same notation fix as C3."),
    "C5": ("p.9, left column, line 623", "§4.3", "Same notation fix (in_dim=24, hidden=64)."),
    "C6": ("p.19, right column, line 1314", "Appendix D.7", "Same notation fix (lineage_section6_attacks.py:204 uses depth 24, hidden 64, in_dim 24)."),
    "C7": ("p.10, right column, line 734", "Limitations", "Residual width of the attack and graft MLPs is at most 24."),
    "M1": ("p.1, right column, lines 49-53", "§1", "Drops the same-L-and-d restriction from the task statement. Details go to §2 and Appendix F. This edit shortens the text."),
    "M2": ("p.3, left column, lines 137-139", "§2.1", "States the new scope, with a pointer to Appendix F."),
    "M3a": ("p.5, right column, lines 364-365", "§3.3", "Block counts may differ."),
    "M3b": ("p.5, right column, lines 369-371", "§3.3", "The assignment is rectangular when depths differ."),
    "M3c": ("p.5, right column, line 372 (Eq. 6)", "§3.3", "Assignment set no longer tied to L."),
    "M4": ("p.5, right column, line 396 (Eq. 7)", "§3.4", "Averages the min(L_A, L_B) matched pairs. Identical to the current score when L_A = L_B."),
    "M5": ("p.6, left column, lines 426-428", "§3.4", "Replaces the Incompatible rule."),
    "O1": ("p.8, left column, lines 569-580", "§4.2", "Cut to pay for the additions: condenses the aligned-Frobenius aside, keeping its numbers."),
    "O2": ("p.8, left column, lines 581-587", "§4.2", "Cut: the complexity comparison is already stated at p.7 R lines 545-548."),
    "O3": ("p.9, left column, lines 618-622", "§4.3", "Cut: drops a recap of §4.1."),
    "M6": ("p.9, right column, after line 650 (new paragraph at the end of §4.3)", "§4.3", "Real-model depth and width results in the main text. Details in Appendix F, Tables 25-26."),
    "M8": ("p.10, left column, lines 705-708", "Limitations", "States what is now supported and what is not."),
    "A1a": ("p.14, Table 8, after the Mistral-7B-Instruct row", "Appendix A", "Pin the new public checkpoint."),
    "A1b": ("p.14, Table 8, after the LLaMA-3.1-8B-Instruct row", "Appendix A", "Pin the new public checkpoints."),
    "A1c": ("p.14, Table 8, after the Yi-6B row", "Appendix A", "Pin the new public checkpoint."),
}
ORDER = ["C1", "C2", "C3", "C4", "C5", "C6", "C7", "M1", "M2", "M3a", "M3b", "M3c", "M4", "M5",
         "O1", "O2", "O3", "M6", "M8", "A1a", "A1b", "A1c"]


def tex_line(fname, before):
    for i, line in enumerate((PAPER / fname).read_text().splitlines(), start=1):
        if before.split("\n")[0][:60] in line:
            return i
    return None


def main():
    items = {tag: (f, b, a) for f, edits in EDITS.items() for tag, b, a in edits}
    out = ["# Paper scope: depth and width extension (camera-ready)", "",
           "Locations refer to `acl_latex_line_numbered.pdf` in this folder: the current camera-ready",
           "source built with ACL line numbers on (same layout and pages as your final build).", "",
           "Verified: all edits below, applied together to a copy, compile with no undefined references",
           "or citations and no new overfull boxes. The main text then ends at p.9, right column, line 667",
           "(about 5 lines to spare). Ethics, Limitations, and the AI statement end on p.10. The PDF grows",
           "from 21 to 23 pages (appendix only).", "",
           "C = correction (recommended regardless). M = extension in the main text. O = cut that pays",
           "for the M edits. A = appendix.", "",
           "## MVP plan (agreed scope; profile `mvp-final` in apply_scope.py)", "",
           "All items below, with Appendix F taken from `appendix_F_mvp.tex` (the draft minus the toy",
           "paragraph). Verified on a copy: the main text ends at p.9 R line 667, Ethics, Limitations, and",
           "the AI statement end on p.10, 23 pages, no undefined references.", "",
           "Order of review (one approval per batch):", "",
           "1. Corrections: C1, C2 (RMSNorm rotations), then C3 to C7 (MLP width notation).",
           "2. Appendix: A2 (Appendix F), A1 (Table 8 rows), A3 (bib entries). This batch goes first in the",
           "   main-text sense, because the M edits reference Appendix F.",
           "3. Scope statements: M1, M2, M5, M8.",
           "4. Method: M3a, M3b, M3c, M4.",
           "5. Results paragraph: M6.",
           "6. Cuts: O1, O2, O3 (needed: without O1 the main text spills onto p.10).",
           "7. Final build: page limits, references, overfull boxes, and a look at p.9, p.10, and Appendix F.",
           ""]
    for tag in ORDER:
        f, b, a = items[tag]
        where, sec, why = LOC[tag]
        out += [f"## {tag}. {sec}", "",
                f"**Where:** {where} (`{f}`, line {tex_line(f, b)})", "",
                f"**Why:** {why}", "",
                "**Before:**", "```latex", b, "```", "",
                "**After:**", "```latex", a, "```", ""]
    out += ["## A2. New Appendix F", "",
            "**Where:** after p.21, right column, line 1380 (end of Appendix E; end of `appendix.tex`).", "",
            "**Before:** (nothing)", "",
            "**After:** the full section in `appendix_F_draft.tex`: Depth, Width, and Dense-changes paragraphs,",
            "Table 25 (real depth changes), Table 26 (width changes and nulls under each map), and short",
            "Depth results, Width results, and Controlled check paragraphs.", "",
            "## A3. Bibliography (`custom.bib`)", "",
            "**Where:** `paper/acl/custom.bib` (references section).", "",
            "**After:** five new entries in `apply_scope.py` (BIB): kim2024solar, sreenivas2024minitron,",
            "zhang2024tinyllama, ashkboos2024quarot, ashkboos2024slicegpt. Check the author lists against the",
            "papers before adding, as in the citation audit.", ""]
    (HERE / "PAPER_SCOPE.md").write_text("\n".join(out))
    print("wrote", HERE / "PAPER_SCOPE.md")


if __name__ == "__main__":
    main()
