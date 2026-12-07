"""Map each text line of a line-numbered ACL PDF to (page, column, line number).

The numbered PDF is the camera-ready source built with the ACL line-number option switched
on (same layout as the final build). lineno prints numbers in the outer margins: left-column
numbers on the left, right-column numbers on the right.

Usage: python3 -I experimentsV2/paper_lines.py NUMBERED.pdf OUT.tsv
       python3 -I experimentsV2/paper_lines.py NUMBERED.pdf OUT.tsv --find "text a" "text b"
"""
import sys

import fitz  # PyMuPDF


def extract(pdf):
    rows = []
    doc = fitz.open(pdf)
    for pno, page in enumerate(doc, start=1):
        W = page.rect.width
        nums = {"L": [], "R": []}
        lines = {}
        for x0, y0, x1, y1, w, *_ in page.get_text("words"):
            yc = round((y0 + y1) / 2, 1)
            if w.isdigit() and x1 < 0.115 * W:
                nums["L"].append((yc, int(w)))
            elif w.isdigit() and x0 > 0.885 * W:
                nums["R"].append((yc, int(w)))
            else:
                col = "L" if (x0 + x1) / 2 < W / 2 else "R"
                key = (col, round(yc / 2.0))
                lines.setdefault(key, []).append((x0, w, yc))
        for (col, _), ws in sorted(lines.items(), key=lambda kv: (kv[0][0], kv[0][1])):
            ws.sort()
            yc = sum(w[2] for w in ws) / len(ws)
            cand = [n for y, n in nums[col] if abs(y - yc) < 3.0]
            rows.append((pno, col, cand[0] if cand else None, yc, " ".join(w[1] for w in ws)))
    return rows


if __name__ == "__main__":
    pdf, out = sys.argv[1], sys.argv[2]
    rows = extract(pdf)
    with open(out, "w") as f:
        for p, c, n, y, t in rows:
            f.write(f"{p}\t{c}\t{n if n is not None else ''}\t{y:.1f}\t{t}\n")
    if "--find" in sys.argv:
        for q in sys.argv[sys.argv.index("--find") + 1:]:
            hits = [(p, c, n, t) for p, c, n, y, t in rows if q.lower() in t.lower()]
            for p, c, n, t in hits[:5]:
                print(f"p.{p} {c} line {n}: {t[:110]}")
            if not hits:
                print(f"NOT FOUND: {q}")
