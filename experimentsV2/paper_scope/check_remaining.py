"""Fit check: copy the CURRENT paper to a temp dir, apply the not-yet-applied main-text
edits from apply_scope.EDITS, build with ACL line numbers on, and report where the main
text ends. Never touches the real paper directory.

Usage: python3 -I experimentsV2/paper_scope/check_remaining.py TAG [TAG ...]
       (tags already present in the paper are skipped; pass none to build the paper as is)
"""
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from apply_scope import EDITS  # noqa: E402
from paper_lines import extract  # noqa: E402

PAPER = HERE.parent.parent / "paper" / "acl"


def main(tags):
    tmp = Path(tempfile.mkdtemp(prefix="fitcheck."))
    shutil.copytree(PAPER, tmp / "acl")
    d = tmp / "acl" / "paper" / "acl"
    for f in ("acl_latex.aux", "acl_latex.bbl", "acl_latex.fdb_latexmk", "acl_latex.fls"):
        (d / f).unlink(missing_ok=True)
    sty = d / "acl.sty"
    s = sty.read_text()
    s = s.replace(r"\DeclareOption{final}{\acl@finalcopytrue\acl@anonymizefalse\acl@linenumbersfalse",
                  r"\DeclareOption{final}{\acl@finalcopytrue\acl@anonymizefalse\acl@linenumberstrue")
    sty.write_text(s)
    for fname, edits in EDITS.items():
        p = d / fname
        s = p.read_text()
        for tag, before, after in edits:
            if tag not in tags:
                continue
            n = s.count(before)
            if n == 0 and after in s:
                print(f"{tag}: already in the paper")
                continue
            if n != 1:
                raise SystemExit(f"{tag}: 'before' found {n} times in {fname}")
            s = s.replace(before, after)
            print(f"{tag}: applied to copy")
        p.write_text(s)
    r = subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error",
                        "acl_latex.tex"], cwd=d, capture_output=True, text=True)
    log = (d / "acl_latex.log").read_text(errors="replace")
    print("build:", "ok" if r.returncode == 0 else "FAILED", "| dir:", d)
    print("errors:", len(re.findall(r"^! ", log, re.M)),
          "| undefined:", len(re.findall(r"undefined", log)))
    for m in re.findall(r"Overfull \\hbox \(([\d.]+)pt too wide\) in paragraph at lines (\d+--\d+)", log):
        print("overfull:", m)
    rows = extract(str(d / "acl_latex.pdf"))
    end = [r for r in rows if "model supply chains." in r[4]]
    eth = [r for r in rows if r[4].startswith("Ethical Considerations")]
    ai = [r for r in rows if "revised by the authors" in r[4]]
    print("pages:", max(r[0] for r in rows))
    for name, hit in (("main text ends", end), ("Ethics starts", eth), ("AI statement ends", ai)):
        print(f"{name}:", [f"p.{p} {c} line {n}" for p, c, n, _, _ in hit])


if __name__ == "__main__":
    main(set(sys.argv[1:]))
