"""Copy exported fingerprints (results/site_fingerprints/<tag>.json, written by
export_site_fingerprints.py) into the website's data files. Only the fields
sketch_sample, trace_conc and trace_conc_def of matching models change.

Updates, in SITE_DATA_DIR:
  catalog.json              the site's main data file
  catalog.js                the same data as window.__CRS__ (fallback for file:// viewing)
  models/<id>.json          per-model data file ({"model": ..., "edges": ...})

Usage: python3 -I experimentsV2/merge_site_fingerprints.py SITE_DATA_DIR
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent / "results" / "site_fingerprints"
SKETCH_DEF = ("CountSketch k=4096, public seed 0, first 40 coordinates of each block's centered "
              "signature, scaled by sqrt(k) (experimentsV2/export_site_fingerprints.py)")
TRACE_DEF = "|tr M| / (||M||_F sqrt(d)) per block, MLP branch product (experimentsV2/export_site_fingerprints.py)"


def apply(model: dict, fp: dict) -> None:
    if model.get("L") not in (None, fp["L"]) or model.get("d") not in (None, fp["d"]):
        raise ValueError(f"{model['id']}: shape mismatch catalog L={model.get('L')} d={model.get('d')} "
                         f"vs export L={fp['L']} d={fp['d']}")
    model["sketch_sample"] = {"rows": fp["sample"], "n_blocks": fp["L"], "n_coords": len(fp["sample"][0]),
                              "def": SKETCH_DEF}
    model["trace_conc"] = fp["trace_conc"]
    model["trace_conc_def"] = TRACE_DEF


def main() -> None:
    site = Path(sys.argv[1])
    # One <tag>.json per model (current export format). An older combined fingerprints.json,
    # if present, is read first and overridden by any per-model file.
    fps = {}
    legacy = SRC_DIR / "fingerprints.json"
    if legacy.exists():
        fps.update(json.loads(legacy.read_text()))
    for p in sorted(SRC_DIR.glob("*.json")):
        if p.name != "fingerprints.json":
            rec = json.loads(p.read_text())
            fps[rec["tag"]] = rec
    cat_path = site / "catalog.json"
    cat = json.loads(cat_path.read_text())
    done = []
    for m in cat["models"]:
        if m["id"] in fps:
            apply(m, fps[m["id"]])
            done.append(m["id"])
    missing = sorted(set(fps) - set(done))
    cat_path.write_text(json.dumps(cat, separators=(",", ":"), ensure_ascii=False))
    (site / "catalog.js").write_text("window.__CRS__=" + json.dumps(cat, separators=(",", ":"), ensure_ascii=False) + ";")
    for mid in done:
        p = site / "models" / f"{mid}.json"
        if p.exists():
            d = json.loads(p.read_text())
            apply(d["model"], fps[mid])
            p.write_text(json.dumps(d, separators=(",", ":"), ensure_ascii=False))
    print(f"updated {len(done)} models; exported but not on the site: {missing or 'none'}")


if __name__ == "__main__":
    main()
