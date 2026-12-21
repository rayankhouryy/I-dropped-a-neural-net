#!/usr/bin/env python3
"""Build the website's trimmed, self-contained data from the full catalog (read only).
Public checkpoints only; toy/synthetic (public: false) models and their edges are excluded.
Rewrites SITE_DATA_DIR/catalog.json, catalog.js and models/*.json, so run
merge_site_fingerprints.py afterwards to put the fingerprints back.

Run: python3 -I experimentsV2/derive_site_data.py FULL_CATALOG_JSON SITE_DATA_DIR
"""
import json, os, shutil, sys
if len(sys.argv) != 3:
    sys.exit(__doc__)
SRC, D = sys.argv[1], sys.argv[2]
cat = json.load(open(SRC))
MKEEP = ["id", "repo", "revision", "revision_note", "family", "role", "declared_base", "params", "L", "d", "h",
         "weights_gb_on_hub", "note", "sketch_sample", "trace_conc", "trace_conc_def", "hub_counts_root"]
EKEEP = ["a", "b", "score", "score_type", "map", "scorer", "primary", "verdict", "detected", "null_max", "n_null",
         "block_map", "note", "source", "measured_on"]
models = [{k: m[k] for k in MKEEP if k in m} for m in cat["models"] if m["public"]]
pub = {m["id"] for m in models}
edges = [{k: e[k] for k in EKEEP if k in e} for e in cat["edges"] if e["a"] in pub and e["b"] in pub]
fams = [{k: f[k] for k in ("id", "name", "arch", "root", "null_max", "null_pool_size") if k in f}
        for f in cat["families"] if f["public"]]
out = {"meta": {"built": cat["meta"]["built"], "description": "Public checkpoints and their measured CRS lineage scores, trimmed from the full catalog. Toy and synthetic benchmark models are excluded.",
                "conventions": cat["meta"]["conventions"]},
       "families": fams, "models": models, "edges": edges, "headlines": cat["headlines"],
       "hub_counts": {k: cat["hub_counts"][k] for k in ("date", "roots", "note")}}
if os.path.isdir(os.path.join(D, "models")): shutil.rmtree(os.path.join(D, "models"))
os.makedirs(os.path.join(D, "models"))
json.dump(out, open(os.path.join(D, "catalog.json"), "w"), separators=(",", ":"))
for m in models:
    es = [e for e in edges if m["id"] in (e["a"], e["b"])]
    json.dump({"model": m, "edges": es}, open(os.path.join(D, "models", m["id"] + ".json"), "w"), separators=(",", ":"))
open(os.path.join(D, "catalog.js"), "w").write("window.__CRS__=" + json.dumps(out, separators=(",", ":")) + ";\n")
print(len(models), "models", len(edges), "edges", os.path.getsize(os.path.join(D, "catalog.json")) // 1024, "KB")
