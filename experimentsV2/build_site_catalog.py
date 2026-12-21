"""Build the website's full catalog (every measured model and lineage score, toy models
included) from measured result files only. Read-only on every source. Writes one file.

Pipeline for the site's data (run from the research repo root):
  1. python3 -I experimentsV2/build_site_catalog.py [OUT]          full catalog
  2. python3 -I experimentsV2/derive_site_data.py FULL SITE_DATA   public models only
  3. python3 -I experimentsV2/merge_site_fingerprints.py SITE_DATA  add fingerprints

Expects this repo and the website repo (training-leaves-traces) side by side in one
folder, CRS_ROOT. Default OUT: experimentsV2/results/site_catalog_full.json.
"""
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(os.environ.get("CRS_ROOT", Path(__file__).resolve().parents[2]))
TLT = ROOT / "training-leaves-traces"
IDN = ROOT / "I-dropped-a-neural-net"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else IDN / "experimentsV2" / "results" / "site_catalog_full.json"

SOURCES = []


def load(p):
    p = Path(p)
    rel = str(p.relative_to(ROOT))
    if rel not in SOURCES:
        SOURCES.append(rel)
    if p.suffix == ".js":
        s = p.read_text()
        return json.loads(s[s.index("=") + 1:].strip().rstrip(";"))
    return json.loads(p.read_text())


def rel(p):
    r = str(Path(p).relative_to(ROOT))
    if r not in SOURCES:
        SOURCES.append(r)
    return r


def r6(x):
    """Round for size only (6 significant digits); never used to create values."""
    if x is None or isinstance(x, bool):
        return x
    if isinstance(x, float):
        if x == 0 or not math.isfinite(x):
            return x
        return float(f"{x:.6g}")
    return x


def rlist(xs, nd=4):
    return [round(float(v), nd) for v in xs]


# ----------------------------------------------------------------------------- inputs
INV_P = TLT / "data/inventory.json"
inv = load(INV_P)
counts = load(TLT / "data/counts.json")
sk = load(TLT / "data/sketch_results.json")
datajs = load(TLT / "site/data.js")
R = TLT / "data/results"
g_llama = load(R / "gonogo_llama.json")
g_tiny = load(R / "gonogo_llama_tinyllama.json")
g_py = load(R / "gonogo_pythia.json")
solar = load(R / "depth_solar.json")
mini = load(R / "minitron.json")
V2 = IDN / "experimentsV2/results"
tiny_blocks = load(V2 / "tinyllama_blocks.json")
cuts = {k: load(V2 / f"depth_attack_pythia_{k}.json") for k in ["keep6_seed0", "keep6_seed1", "keep3_seed0"]}
OR = IDN / "results"
t4 = load(IDN / "experiments/scripts/results/table4_onepath.json")
laund = {k: load(OR / f"laundering/{k}.json") for k in
         ["laundering_llm", "laundering_llm_llama3", "laundering_llm_mistral", "laundering_llm_qwen"]}
mlp52 = load(OR / "lineage_baselines_mlp.json")
mlp159 = load(OR / "lineage_phase1_mlp.json")
harder = load(OR / "lineage_harder_bench.json")
branch = load(OR / "lineage_phase1b_branching.json")
rn18 = load(OR / "lineage_phase2_resnet18_cifar.json")
attacks = load(OR / "lineage_section6_attacks.json")
gpt2b_p = IDN / "experiments/scripts/results/lineage_benchmark_gpt2_paper_v2/checkpoints/benchmark_results.json"
gpt2b = load(gpt2b_p)
fam_pair = {k: load(OR / f"transformer_family_pairing_{k}.json") for k in
            ["mistral_7b", "llama2_7b", "llama2_7b_chat", "llama2_13b", "qwen2_5_7b",
             "deepseek_r1_distill_llama_8b", "bert"]}
arch_tab = load(OR / "architecture_aware_master_table.json")
whisper = load(OR / "whisper_pairing.json")
gpt2pair = load(OR / "gpt2_mlp_pairing.json")
mixtral = load(OR / "rq2_moe_mixtral.json")
top3000 = load(ROOT / "website_feasibility/data/top3000.json")
recent3000 = load(ROOT / "website_feasibility/data/recent3000.json")
CSV_P = OR / "lineage_real_llm_v2.csv"
rel(CSV_P)
rel(OR / "lineage_real_llm_v2_summary.txt")
PAPER = "training-leaves-traces/paper/training-leaves-traces.pdf"
SOURCES.append(PAPER)

hub_params = {}
for lst in (top3000, recent3000):
    for m in lst:
        st = (m.get("safetensors") or {}).get("total")
        if st and m["id"] not in hub_params:
            hub_params[m["id"]] = st

# ----------------------------------------------------------------------------- models
models = {}


def add_model(mid, **kw):
    m = models.setdefault(mid, {"id": mid})
    src = kw.pop("source", None)
    for k, v in kw.items():
        if v is None and k not in ("repo", "declared_base"):
            continue
        if k not in m or m[k] is None:
            m[k] = v
    if src:
        m.setdefault("source", [])
        for s in ([src] if isinstance(src, str) else src):
            if s not in m["source"]:
                m["source"].append(s)
    return m


INV_ROLE = {  # inventory role -> catalog role (inventory only says ref/desc/sib/null)
    "pythia-160m": "base", "llama2-7b": "base", "mistral-7b": "base", "llama31-8b": "base",
    "hh-sft": "finetune", "hh-dpo": "rlhf", "chess": "finetune",
    "llama2-7b-chat": "rlhf", "codellama-7b": "continued-pretrain",
    "solar-10.7b": "depth-upscaled", "minitron-4b-depth": "pruned", "minitron-4b-width": "width-pruned",
}
for i in range(1, 6):
    INV_ROLE[f"ppo-seed{i}"] = "rlhf"
NOTES = {
    "hh-sft": "SFT on Anthropic HH (repo name).",
    "hh-dpo": "DPO on Anthropic HH (repo name).",
    "chess": "Model card names only Pythia-160M; scores highest against the deduped release (App. D.8).",
    "llama2-7b-chat": "Official SFT+RLHF chat model (NousResearch mirror of Meta weights, Table 8).",
    "llama2-7b": "NousResearch mirror of Meta's LLaMA-2-7B weights (Table 8).",
    "codellama-7b": "Continued pretraining on code (paper Sec. 4.1, Ethics).",
    "solar-10.7b": "Two overlapping copies of Mistral-7B layers 0-23 and 8-31, then continued pretraining (App. F).",
    "minitron-4b-depth": "Removes 16 of 32 Llama-3.1-8B layers, then distilled (App. F).",
    "minitron-4b-width": "Cuts residual width 4096->3072, then distilled (App. F).",
    "tinyllama-1.1b": "Independent model sharing the LLaMA-2 tokenizer and training domain (App. F).",
    "amber": "Paper Table 8 lists repo IFM/Amber; inventory and result files use LLM360/Amber (same revision 2d35937a32).",
}
for tag, v in inv.items():
    role = INV_ROLE.get(tag)
    if role is None:
        role = {"sib": "shared-init-sibling", "null": "independent"}.get(v["role"], v["role"])
    ref = v.get("ref")
    add_model(tag, repo=v["repo"], revision=v["sha"], revision_note=v["note"] if v["note"] != "ok" else None,
              role=role, declared_base=(inv[ref]["repo"] if ref else None), public=True,
              weights_gb_on_hub=v.get("weights_gb"), note=NOTES.get(tag), source=rel(INV_P))

# extra public models (not in inventory); revision = 10-char prefix from paper Table 8 when listed
EXTRA = [
    # id, repo, revision(Table 8 prefix or None), role, declared_base, note
    ("vicuna-7b", "lmsys/vicuna-7b-v1.5", "3321f76e3f", "finetune", "NousResearch/Llama-2-7b-hf", None),
    ("llama31-8b-instruct", "meta-llama/Llama-3.1-8B-Instruct", "0e9e39f249", "finetune", "meta-llama/Llama-3.1-8B", "Instruction-tuned (Table 6)."),
    ("mistral-7b-instruct-v0.1", "mistralai/Mistral-7B-Instruct-v0.1", "b1e7b9fc50", "finetune", "mistralai/Mistral-7B-v0.1", "Instruction-tuned (Table 6)."),
    ("qwen2.5-1.5b", "Qwen/Qwen2.5-1.5B", "8faed761d4", "base", None, None),
    ("qwen2.5-1.5b-instruct", "Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e", "finetune", "Qwen/Qwen2.5-1.5B", "Instruction-tuned (Table 6)."),
    ("qwen2.5-7b", "Qwen/Qwen2.5-7B", "d149729398", "base", None, "Trace-concentration / pairing only (Table 2); no lineage edge measured."),
    ("deepseek-r1-distill-llama-8b", "deepseek-ai/DeepSeek-R1-Distill-Llama-8B", "6a6f4aa419", "finetune", "meta-llama/Llama-3.1-8B",
     "Trained on R1 outputs starting from Llama-3.1-8B weights (arch string in transformer_family_pairing_deepseek_r1_distill_llama_8b.json). Measured only against LLaMA-2-7B (unrelated), never against Llama-3.1-8B."),
    ("qwen1.5-7b", "Qwen/Qwen1.5-7B", None, "independent", None, "Used as an independent null in an earlier run (lineage_real_llm_v2.csv); not in the paper. Revision not recorded."),
    ("llama2-13b", "NousResearch/Llama-2-13b-hf", None, "base", None, "Pairing only; no lineage edge measured. Not in Table 8."),
    ("mixtral-8x7b", "mistralai/Mixtral-8x7B-v0.1", None, "base", None, "MoE pairing study only (rq2_moe_mixtral.json); no lineage edge; not in the paper."),
    ("gpt2", "openai-community/gpt2", "607a30d783", "base", None, "Pairing only (Table 2, App. C.4)."),
    ("gpt2-medium", "openai-community/gpt2-medium", "6dcaa7a952", "base", None, "Pairing only."),
    ("gpt2-large", "openai-community/gpt2-large", "32b71b1258", "base", None, "Pairing only."),
    ("gpt2-xl", "openai-community/gpt2-xl", "15ea56dee5", "base", None, "Pairing only."),
    ("bert-base-uncased", "google-bert/bert-base-uncased", "86b5e09344", "base", None, "Pairing only (Table 2)."),
    ("whisper-tiny", "openai/whisper-tiny", "169d4a4341", "base", None, "Pairing only (Table 24)."),
    ("whisper-base", "openai/whisper-base", "e37978b90c", "base", None, "Pairing only (Table 24)."),
    ("whisper-small", "openai/whisper-small", "973afd2496", "base", None, "Pairing only (Table 24)."),
]
for mid, repo, revp, role, db, note in EXTRA:
    add_model(mid, repo=repo, revision=revp, revision_note=("10-char prefix from paper Table 8" if revp else None),
              role=role, declared_base=db, public=True, note=note, source=PAPER if revp else None)
# torchvision (public, but not on the HF Hub)
for mid, w, note in [("vit-b-16", "IMAGENET1K_V1", "torchvision vit_b_16"),
                     ("resnet50", "IMAGENET1K_V2", "torchvision resnet50"),
                     ("resnet101", "IMAGENET1K_V2", "torchvision resnet101"),
                     ("resnet152", "IMAGENET1K_V2", "torchvision resnet152"),
                     ("convnext-tiny", None, "torchvision convnext_tiny; not in the paper")]:
    add_model(mid, repo=None, revision=w, role="base", declared_base=None, public=True,
              note=note + "; public via torchvision, not the HF Hub. Pairing only.", source=PAPER if w else None)

HUB_ROOT_LINK = {
    "llama2-7b": "meta-llama/Llama-2-7b-hf", "mistral-7b": "mistralai/Mistral-7B-v0.1",
    "llama31-8b": "meta-llama/Llama-3.1-8B", "llama31-8b-instruct": "meta-llama/Llama-3.1-8B-Instruct",
    "qwen2.5-1.5b-instruct": "Qwen/Qwen2.5-1.5B-Instruct", "pythia-160m": "EleutherAI/pythia-160m",
    "gpt2": "openai-community/gpt2",
}
for mid, root in HUB_ROOT_LINK.items():
    models[mid]["hub_counts_root"] = root

# ---- architecture (only from sources) ----
def set_arch(mid, L=None, d=None, h=None, src=None):
    m = models[mid]
    for k, v in (("L", L), ("d", d), ("h", h)):
        if v is not None and k not in m:
            m[k] = v
    if src:
        m.setdefault("source", [])
        if src not in m["source"]:
            m["source"].append(src)


SKP = rel(TLT / "data/sketch_results.json")
for tag, v in sk["meta"].items():
    set_arch(tag, L=v["L"], d=v["d"], src=SKP)
for tag, v in g_llama.items():
    set_arch(tag, L=v["LB"], d=v["dB"], src=rel(R / "gonogo_llama.json"))
for tag, v in g_tiny.items():
    set_arch(tag, L=v["LB"], d=v["dB"], src=rel(R / "gonogo_llama_tinyllama.json"))
# paper App. B.4: all 7 LLaMA-2 nulls share L=32, d=4096, h=11008; paper Sec 4.1 same for llama2-7b
for tag in ["llama2-7b", "openllama-7b", "openllama-7b-v2", "amber", "baichuan-7b", "baichuan2-7b", "internlm-7b", "yi-6b"]:
    set_arch(tag, L=32, d=4096, h=11008, src=PAPER)
# paper App. D.8: Pythia-160M GPT-NeoX L=12, d=768, h=3072 (every pythia-160m variant shares the architecture)
for tag, v in inv.items():
    if tag.startswith("pythia-160m") or v.get("ref", "") and str(v.get("ref")).startswith("pythia-160m"):
        set_arch(tag, L=12, d=768, h=3072, src=PAPER)
FP_ID = {"mistral_7b": "mistral-7b", "llama2_7b": "llama2-7b", "llama2_7b_chat": "llama2-7b-chat",
         "llama2_13b": "llama2-13b", "qwen2_5_7b": "qwen2.5-7b",
         "deepseek_r1_distill_llama_8b": "deepseek-r1-distill-llama-8b", "bert": "bert-base-uncased"}
for k, d in fam_pair.items():
    set_arch(FP_ID[k], L=d.get("n_layers"), d=d.get("d_model"), h=d.get("d_ff"),
             src=rel(OR / f"transformer_family_pairing_{k}.json"))
set_arch("solar-10.7b", L=len(solar["solar-10.7b"]["un"]["best_value_per_suspect_block"]), src=rel(R / "depth_solar.json"))
set_arch("minitron-4b-width", d=3072, src=PAPER)  # App. F: width 4096 -> 3072
set_arch("llama31-8b", d=4096, src=PAPER)
set_arch("qwen2.5-1.5b", L=laund["laundering_llm_qwen"]["n_layers"], src=rel(OR / "laundering/laundering_llm_qwen.json"))
set_arch("qwen2.5-1.5b-instruct", L=laund["laundering_llm_qwen"]["n_layers"], src=rel(OR / "laundering/laundering_llm_qwen.json"))
c = mixtral["config"]
set_arch("mixtral-8x7b", L=c["n_layers"], d=c["d_model"], h=c["d_ff"], src=rel(OR / "rq2_moe_mixtral.json"))
models["mixtral-8x7b"]["n_experts"] = c["n_experts"]
for p in gpt2pair["pretrained"]:
    set_arch(p["model"], L=p["n_layers"], d=p["d_model"], src=rel(OR / "gpt2_mlp_pairing.json"))
for k, v in whisper.items():
    enc, dec = v["trained"]["encoder"], v["trained"]["decoder"]
    mid = k.lower()
    set_arch(mid, L=enc["n_layers"] + dec["n_layers"], d=enc["d_model"], h=enc["d_ff"], src=rel(OR / "whisper_pairing.json"))
    models[mid]["L_note"] = f"encoder {enc['n_layers']} + decoder {dec['n_layers']} blocks"
for mid in models:
    rp = models[mid].get("repo")
    if rp in hub_params and models[mid].get("public"):
        models[mid]["params"] = hub_params[rp]
        models[mid]["params_source"] = "website_feasibility/data/top3000.json or recent3000.json (Hub safetensors.total)"

# ---- fingerprint data for cards ----
for tag, arr in datajs["trace"].items():
    models[tag]["trace_conc"] = arr
    models[tag]["trace_conc_def"] = "|tr M| / (||M||_F sqrt(d)) per block, MLP branch product (site/data.js:trace)"
    models[tag]["source"].append("training-leaves-traces/site/data.js:trace")
for tag, rows in datajs["barcodes"].items():
    models[tag]["sketch_sample"] = {
        "rows": rows, "n_blocks": len(rows), "n_coords": len(rows[0]),
        "def": "CountSketch k=4096, public seed 0, first 40 coordinates of each block's centered signature, "
               "divided by one shared std over the three barcoded models (site/data.js:barcodes)"}
    models[tag]["source"].append("training-leaves-traces/site/data.js:barcodes")


def pairing_summary(t):
    out = {}
    for path, v in t.items():
        if path.startswith("_") or not isinstance(v, dict) or "pair_acc" not in v:
            continue
        out[path] = {k: r6(v[k]) for k in ("n", "pair_acc", "auc") if v.get(k) is not None}
    return out


for k, d in fam_pair.items():
    mid = FP_ID[k]
    src = rel(OR / f"transformer_family_pairing_{k}.json")
    models[mid]["pairing"] = pairing_summary(d["trained"])
    models[mid]["pairing_source"] = src + ":trained (Table 2 / Table 15)"
    mlp_path = "mlp_down_up" if "mlp_down_up" in d["trained"] else "mlp_W2W1"
    tr = d["trained"][mlp_path].get("trace", {})
    if "traces" in tr:
        models[mid]["trace_raw"] = rlist(tr["traces"], 3)
        models[mid]["trace_raw_def"] = f"raw tr(M) per block, {mlp_path} branch product ({src}:trained.{mlp_path}.trace.traces)"
    if "random_aggregate" in d:
        ra = d["random_aggregate"].get(mlp_path, {})
        if "mean_pair_acc" in ra:
            models[mid]["random_init_pair_acc"] = r6(ra["mean_pair_acc"])
for p in gpt2pair["pretrained"]:
    m = models[p["model"]]
    m["pairing"] = {"mlp_W2W1": {"n": p["diag_dominance"]["total_pairs"], "pair_acc": p["diag_dominance"]["pair_acc"]}}
    m["pairing_source"] = rel(OR / "gpt2_mlp_pairing.json") + ":pretrained (Table 2, Fig. 5)"
    m["trace_raw"] = rlist(p["trace_analysis"]["traces"], 3)
    m["trace_raw_def"] = "raw tr(W2 W1) per block (gpt2_mlp_pairing.json:pretrained[].trace_analysis.traces)"
for k, v in whisper.items():
    mid = k.lower()
    models[mid]["pairing"] = {f"{side}_{p}": {"n": v["trained"][side]["n_layers"], "pair_acc": v["trained"][side][p]["pair_acc"],
                                               "auc": r6(v["trained"][side][p]["auc"])}
                              for side in ("encoder", "decoder") for p in ("mlp", "vo", "qk")}
    models[mid]["pairing_source"] = rel(OR / "whisper_pairing.json") + " (Table 24)"
AT = {"vit_b_16": "vit-b-16", "resnet50/layer3": "resnet50", "resnet101/layer3": "resnet101",
      "resnet152/layer3": "resnet152", "resnet152/layer2": "resnet152"}
for r in arch_tab:
    mid = AT.get(r["model"])
    if r["model"].startswith("convnext_tiny/") and "random" not in r["model"]:
        mid = "convnext-tiny"
    if not mid:
        continue
    key = (r["model"].split("/")[1] + "_" if "/" in r["model"] else "") + r["product"].replace(" ", "")
    models[mid].setdefault("pairing", {})[key] = {k: r6(r[k]) for k in ("n", "pair_acc", "auc") if r.get(k) is not None}
    models[mid]["pairing_source"] = rel(OR / "architecture_aware_master_table.json") + " (Table 24, App. C.2)"
lp = mixtral["trained"]["layer_pairing"]
models["mixtral-8x7b"]["pairing"] = {"layer_pairing": {"n": lp["n"], "pair_acc": lp["pair_acc"], "auc": r6(lp["auc"])}}
models["mixtral-8x7b"]["trace_s_mean_over_experts"] = rlist([x["mean_s"] for x in mixtral["trained"]["layer_aggregate"]], 3)
models["mixtral-8x7b"]["trace_s_def"] = "per layer mean over 8 experts of s(M)=|tr M|/||M||_F (rq2_moe_mixtral.json:trained.layer_aggregate[].mean_s)"
models["mixtral-8x7b"]["pairing_source"] = rel(OR / "rq2_moe_mixtral.json")

# ----------------------------------------------------------------------------- edges
edges = []
EKEY = {}


def add_edge(a, b, score, score_type="exact", map_="identity", scorer=None, verdict=None, source=None,
             dedup=True, **kw):
    key = (frozenset((a, b)), score_type, map_, scorer, kw.get("k"))
    if dedup and key in EKEY:
        e = EKEY[key]
        e.setdefault("also_measured", []).append({"score": r6(score), "source": source,
                                                  **{k: v for k, v in kw.items() if k in ("note",)}})
        return e
    e = {"a": a, "b": b, "score": r6(score), "score_type": score_type, "map": map_}
    if scorer:
        e["scorer"] = scorer
    e["verdict"] = verdict
    for k, v in kw.items():
        if v is not None:
            e[k] = v
    e["source"] = source
    edges.append(e)
    EKEY[key] = e
    return e


UNG = "ungated-diagonal"   # paper's public-checkpoint score (App. D.8, Table 4)
UNG_H = "ungated-hungarian"  # depth changes (App. F)
GATED = "gated-hungarian"  # Eq. 5-7 default used on the controlled benchmarks
MAPS = {"none": "identity", "perm": "coordinate-assignment", "orth": "dense-procrustes", "ls": "least-squares",
        "random": "random-map"}

# ---- LLaMA-2 go/no-go (Table 4 / Table 26) ----
GL = rel(R / "gonogo_llama.json")
llama_nulls = [t for t, v in g_llama.items() if v["role"] == "null"]
pool = {est: [g_llama[t][f"{est}|un|diagonal"] for t in llama_nulls] for est in ("none", "perm", "orth")}
for tag, v in g_llama.items():
    verdict = "related" if v["role"] == "desc" else "unrelated"
    for est in ("none", "perm", "orth"):
        variants = {k: r6(x) for k, x in v.items() if k.startswith(est + "|") and not k.endswith("seconds")}
        frac = v.get(f"{est}|un|hungarian_identity_frac")
        e = add_edge("llama2-7b", tag, v[f"{est}|un|diagonal"], map_=MAPS[est], scorer=UNG, verdict=verdict,
                     null_max=r6(max(pool[est])), n_null=len(pool[est]),
                     null_pool="7 independent LLaMA-2-shape models vs llama2-7b, same map",
                     blocks_in_place=(f"{round(frac * v['LB'])}/{v['LB']}" if frac is not None else None),
                     blocks_in_place_def="blocks whose Hungarian match is the identity (un|hungarian_identity_frac x L)",
                     variants=variants, primary=(est == "none"),
                     source=f"{GL}:{tag}[{est}|un|diagonal]" + (" (Table 4)" if est == "none" else "") +
                            (" (Table 26)" if est != "none" or True else ""))
# fix source labels precisely
for e in edges:
    if e["source"].startswith(GL):
        tbl = "Table 4; Table 26 Identity" if e["map"] == "identity" else (
            "Table 26 Assign." if e["map"] == "coordinate-assignment" else "Table 26 Dense")
        e["source"] = e["source"].split(" (")[0] + f" ({tbl})"
# table4_onepath: Vicuna (only source) + per-block min/max for the rest
T4 = rel(IDN / "experiments/scripts/results/table4_onepath.json")
t4tag = {"amber-7b": "amber"}
for i, r in enumerate(t4["rows"]):
    tag = t4tag.get(r["tag"], r["tag"])
    add_model(tag, repo=r["repo"], source=T4)
    e = add_edge("llama2-7b", tag, r["L"], map_="identity", scorer=UNG,
                 verdict="related" if r["group"] == "descendant" else "unrelated",
                 null_max=r6(max(pool["none"])), n_null=7,
                 null_pool="7 independent LLaMA-2-shape models vs llama2-7b (gonogo_llama.json)",
                 block_min=r6(r["min_block"]), block_max=r6(r["max_block"]), primary=True,
                 source=f"{T4}:rows[{i}] (Table 4)")
    if e["source"] != f"{T4}:rows[{i}] (Table 4)":
        e["block_min"], e["block_max"] = r6(r["min_block"]), r6(r["max_block"])
        e["also_measured"][-1]["block_min"] = r6(r["min_block"])
        e["also_measured"][-1]["block_max"] = r6(r["max_block"])
set_arch("vicuna-7b", src=T4)

# ---- earlier real-LLM run (not in paper) ----
import csv
rows = list(csv.DictReader(open(CSV_P)))
CSVR = rel(CSV_P)
csv_tag = {"llama2-7b-chat": "llama2-7b-chat", "mistral-7b-v0.1": "mistral-7b", "yi-6b": "yi-6b",
           "deepseek-r1-distill-llama-8b": "deepseek-r1-distill-llama-8b", "qwen1.5-7b": "qwen1.5-7b",
           "base+quant-int8": "llama2-7b~int8", "base+prune-30": "llama2-7b~prune30", "base+noise-1pct": "llama2-7b~noise1pct"}
SYN_ROLE = {"base+quant-int8": "quantized", "base+prune-30": "pruned", "base+noise-1pct": "weight-noise"}
csv_null = [float(r["L"]) for r in rows if r["kind"] == "independent"]
for i, r in enumerate(rows):
    tag = csv_tag[r["model_b"]]
    if r["model_b"] in SYN_ROLE:
        add_model(tag, repo=None, role=SYN_ROLE[r["model_b"]], declared_base="NousResearch/Llama-2-7b-hf", public=False,
                  family="llama2", L=32, d=4096,
                  note=f"Local synthetic transform of LLaMA-2-7B ({r['model_b']}) from an earlier run; not in the paper.",
                  source=CSVR)
    add_edge("llama2-7b", tag, float(r["L"]), map_="identity", scorer=UNG,
             verdict="related" if r["kind"] == "descendant" else "unrelated",
             null_max=r6(max(csv_null)), n_null=len(csv_null),
             null_pool="4 independents of this run (DeepSeek-R1-Distill-Llama-8B, Mistral-7B, Qwen1.5-7B, Yi-6B)",
             block_min=r6(float(r["min_block"])), block_max=r6(float(r["max_block"])),
             note="Earlier run, not reported in the paper.", primary=True, source=f"{CSVR}:row {i + 2}")

# ---- Table 6: laundering on public derivatives (score measured on the hidden-unit-permuted suspect) ----
LREPO = {"NousResearch/Llama-2-7b-chat-hf": "llama2-7b-chat", "openlm-research/open_llama_7b": "openllama-7b",
         "meta-llama/Llama-3.1-8B-Instruct": "llama31-8b-instruct", "mistralai/Mistral-7B-v0.1": "mistral-7b",
         "mistralai/Mistral-7B-Instruct-v0.1": "mistral-7b-instruct-v0.1", "Qwen/Qwen2.5-1.5B-Instruct": "qwen2.5-1.5b-instruct"}
LREF = {"NousResearch/Llama-2-7b-hf": "llama2-7b", "meta-llama/Llama-3.1-8B": "llama31-8b",
        "mistralai/Mistral-7B-v0.1": "mistral-7b", "Qwen/Qwen2.5-1.5B": "qwen2.5-1.5b"}
for fk, d in laund.items():
    src = rel(OR / f"laundering/{fk}.json")
    a = LREF[d["config"]["ref_base"]]
    by = defaultdict(dict)
    for i, p in enumerate(d["pairs"]):
        by[p["repo"]][p["variant"]] = (i, p)
    for repo, vv in by.items():
        i, p = vv["P"]
        b = LREPO[repo]
        add_edge(a, b, p["ours_L"], map_="identity", scorer=f"CRS as in laundering_llm (gate {d['gate_threshold']}, block order)",
                 verdict="related" if p["expected"] == "DESCENDANT" else "unrelated",
                 measured_on="suspect with MLP hidden units permuted (P); CRS is invariant to P (Table 6: change < 1e-7)",
                 variants={f"{var}|ours_L": r6(q["ours_L"]) for var, (j, q) in vv.items()} |
                          {f"{var}|weight_cosine_raw": r6(q["weight_cosine_raw"]) for var, (j, q) in vv.items()},
                 primary=True, source=f"{src}:pairs[{i}] (Table 6)")

# ---- Depth: SOLAR (Table 25) ----
DS = rel(R / "depth_solar.json")
sv = solar["solar-10.7b"]["un"]
solar_nulls = {k: v["un"]["score"] for k, v in solar.items() if k != "solar-10.7b"}
add_edge("mistral-7b", "solar-10.7b", sv["score"], map_="hungarian", scorer=UNG_H, verdict="related",
         null_max=r6(max(solar_nulls.values())), n_null=len(solar_nulls),
         null_pool="LLaMA-2-7B, Amber, OpenLLaMA-7B-v2 each stacked like SOLAR (48 layers) vs mistral-7b",
         blocks_in_place="48/48", blocks_in_place_def="Table 25 'Layers': each SOLAR layer matches the Mistral layer it was copied from",
         per_block=sv["best_value_per_suspect_block"], block_map=sv["best_ref_block_per_suspect_block"],
         block_map_def="block_map[i] = Mistral-7B block best matched by SOLAR block i",
         shared_fraction=r6(sv["shared_fraction"]),
         variants={"gain-folded score": r6(solar["solar-10.7b"]["fo"]["score"])}, primary=True,
         source=f"{DS}:solar-10.7b.un.score (Table 25)")
for k, s in solar_nulls.items():
    sid = f"{k}~solar-stack"
    add_model(sid, repo=None, role="depth-upscaled", declared_base=inv[k]["repo"], public=False, L=48,
              family=None, note=f"Synthetic null: {k} stacked like SOLAR (layers 0-23 + 8-31). Not a released model.", source=DS)
    add_edge("mistral-7b", sid, s, map_="hungarian", scorer=UNG_H, verdict="unrelated",
             null_max=r6(max(solar_nulls.values())), n_null=len(solar_nulls), null_pool="same 3 stacked nulls",
             per_block=solar[k]["un"]["best_value_per_suspect_block"], block_map=solar[k]["un"]["best_ref_block_per_suspect_block"],
             primary=True, source=f"{DS}:{k}.un.score (Table 25 Null max)")

# ---- Depth & width: Minitron (Table 25, Table 26) ----
MN = rel(R / "minitron.json")
md = mini["depth"]
add_edge("llama31-8b", "minitron-4b-depth", md["score"], map_="hungarian", scorer=UNG_H, verdict="related",
         null_max=r6(max(md["nulls"])), n_null=len(md["nulls"]), null_scores=[r6(x) for x in md["nulls"]],
         null_pool="Mistral-7B and LLaMA-2-7B cut to 16 random layers (App. F); individual null models not identified in source",
         per_block=md["best_value_per_kept_layer"], block_map=md["assigned_original_layers"],
         block_map_def="block_map[i] = Llama-3.1-8B layer matched to Minitron block i (paper: layers 0-14 and 31)",
         shared_fraction=r6(md["shared_fraction"]),
         G=datajs["minitron_G"], G_def="exact 32x16 gated-similarity matrix, rows = Llama-3.1-8B blocks, cols = Minitron blocks (site/data.js:minitron_G)",
         primary=True, source=f"{MN}:depth.score (Table 25)")
mw = mini["width"]
wn = mini["width_nulls"]
for est in ("perm", "orth"):
    add_edge("llama31-8b", "minitron-4b-width", mw[f"{est}|un|diagonal"], map_=MAPS[est], scorer=UNG, verdict="related",
             null_max=r6(max(v[f"{est}|un|diagonal"] for v in wn.values())), n_null=len(wn),
             null_pool="Mistral-7B and LLaMA-2-7B cut to the 3072 largest-embedding-norm coordinates, same map",
             perm_monotone_fraction=r6(mw["perm_monotone_fraction"]) if est == "perm" else None,
             variants={k: r6(x) for k, x in mw.items() if k.startswith(est + "|")}, primary=(est == "perm"),
             source=f"{MN}:width[{est}|un|diagonal] (Table 26 {'Assign.' if est == 'perm' else 'Dense'}; Sec. 4.3)")
for k, v in wn.items():
    sid = f"{k}~cut3072"
    add_model(sid, repo=None, role="width-pruned", declared_base=inv[k]["repo"], public=False, d=3072,
              note=f"Synthetic null: {k} cut to 3072 residual coordinates (largest embedding norms). Not a released model.", source=MN)
    for est in ("perm", "orth"):
        add_edge("llama31-8b", sid, v[f"{est}|un|diagonal"], map_=MAPS[est], scorer=UNG, verdict="unrelated",
                 null_max=r6(max(x[f"{est}|un|diagonal"] for x in wn.values())), n_null=len(wn), null_pool="same 2 cut nulls",
                 variants={kk: r6(x) for kk, x in v.items() if kk.startswith(est + "|")}, primary=(est == "perm"),
                 source=f"{MN}:width_nulls.{k}[{est}|un|diagonal] (Table 26)")

# ---- TinyLlama vs LLaMA-2 (Table 26 dagger) ----
TB = rel(V2 / "tinyllama_blocks.json")
TT = rel(R / "gonogo_llama_tinyllama.json")
tv = g_tiny["tinyllama-1.1b"]
for est in ("perm", "orth"):
    pairs = tiny_blocks[est]["pairs"]
    add_edge("llama2-7b", "tinyllama-1.1b", tv[f"{est}|un|hungarian"], map_=MAPS[est] + "+hungarian", scorer=UNG_H,
             verdict="unrelated", per_block=[round(p["score"], 4) for p in pairs],
             block_map=[p["llama2_block"] for p in pairs],
             block_map_def="block_map[i] = LLaMA-2-7B block matched to TinyLlama block i",
             variants={k: r6(x) for k, x in tv.items() if k.startswith(est + "|")}, primary=(est == "perm"),
             note="TinyLlama shares LLaMA-2's tokenizer and domain; under the dense map its first block alone scores 0.073 (App. F).",
             source=f"{TT}:tinyllama-1.1b[{est}|un|hungarian]; per-block {TB}:{est}.pairs (Table 26)")

# ---- Pythia (App. D.8, Tables 22, 23, 26) ----
GP = rel(R / "gonogo_pythia.json")
KIND_V = {"null": "unrelated", "null-deduped": "unrelated", "sib": "shared-init", "desc": "related",
          "rot-desc": "related", "cut-desc": "related", "cut-null": "unrelated"}
py_pool = defaultdict(list)  # (A, kind-group, key) -> scores
for x in g_py:
    if x["kind"] in ("null", "null-deduped"):
        for k, val in x.items():
            if "|" in k:
                py_pool[(x["A"], "plain", k)].append(val)
    if x["kind"] == "cut-null":
        for k, val in x.items():
            if "|" in k:
                py_pool[(x["A"], "cut", k)].append(val)
# 45-pair pool among the 10 independent models
for x in g_py:
    if x["kind"] == "null":
        for k, val in x.items():
            if "|" in k:
                py_pool[("ALL45", "plain", k)].append(val)
for x in g_py:
    b = x["B"]
    if "~" in b:
        base_tag, tr = b.split("~")
        if b not in models:
            role = "residual-rotated" if tr == "rot" else "width-pruned"
            add_model(b, repo=None, role=role, declared_base=inv[base_tag]["repo"], public=False, L=12,
                      d=(576 if tr.startswith("cut") else 768),
                      note=("Simulated control: residual basis of %s rotated by a random orthogonal matrix." % base_tag
                            if tr == "rot" else
                            "Simulated control: residual width of %s cut 768->576 (576 highest-energy embedding coordinates, then permuted)." % base_tag),
                      source=GP)
    grp = "cut" if x["kind"].startswith("cut") else "plain"
    ests = [e for e in ("none", "perm", "orth") if f"{e}|un|diagonal" in x]
    A = x["A"]
    for est in ests:
        key = f"{est}|un|diagonal"
        if x["kind"] == "null" and A == "pythia-160m":
            pl, desc = py_pool[(A, grp, key)], "9 re-seeded models vs pythia-160m"
        elif x["kind"] == "null":
            pl, desc = py_pool[("ALL45", grp, key)], "all 45 pairs among pythia-160m and seed1-9"
        else:
            pl = py_pool[(A, grp, key)]
            desc = (f"9 re-seeded models vs {A}" if grp == "plain" else f"9 re-seeded models cut to width 576 vs {A}")
        if x["kind"] == "rot-desc":
            primary = est == "orth"
        elif grp == "cut":
            primary = est == "perm"
        else:
            primary = est == "none"
        col = {"none": "Identity", "perm": "Assign.", "orth": "Dense"}[est]
        if x["kind"] == "rot-desc":
            tbl = f"Table 26 {col} (chess, rotated)" if x["B"] == "chess~rot" else "not in paper (rotated control)"
        elif grp == "cut":
            tbl = "not in paper (width-cut control)"
        elif est == "none":
            tbl = {"null": "Table 11, Table 23, Table 26 Identity", "null-deduped": "Table 23 Null max (deduped)",
                   "sib": "Table 22", "desc": "Table 23"}[x["kind"]]
        elif x["kind"] == "null":
            tbl = f"Table 26 {col} (45 pairs)"
        else:
            tbl = "not in paper (map variant)"
        add_edge(A, b, x[key], map_=MAPS[est], scorer=UNG, verdict=KIND_V[x["kind"]],
                 null_max=r6(max(pl)) if pl else None, n_null=len(pl) if pl else None, null_pool=desc if pl else None,
                 variants={k: r6(v) for k, v in x.items() if k.startswith(est + "|")}, primary=primary,
                 source=f"{GP}:[{g_py.index(x)}][{key}] ({tbl})")

# ---- Pythia depth cuts we trained (Table 25) ----
for k, d in cuts.items():
    src = rel(V2 / f"depth_attack_pythia_{k}.json")
    n = len(d["keep"])
    sid = f"pythia-160m~{k}"
    add_model(sid, repo=None, role="pruned", declared_base="EleutherAI/pythia-160m", public=False, L=n, d=768, h=3072,
              family="pythia-160m",
              note=f"Authors' own cut: keep layers {d['keep']} of pythia-160m, retrain {d['steps']} steps on TinyStories. "
                   f"Val loss full {d['val_loss']['full']:.2f} -> cut {d['val_loss']['cut']:.2f} -> retrained {d['val_loss']['retrained']:.2f}.",
              source=src)
    add_edge("pythia-160m", sid, d["descendant"]["score"], map_="hungarian", scorer=UNG_H, verdict="related",
             null_max=r6(d["null_max"]), n_null=len(d["nulls"]), null_scores=[r6(v) for v in d["nulls"]],
             null_pool="9 re-seeded Pythia models with the same layers kept (App. F)",
             blocks_in_place=f"{d['descendant']['recovered_correctly']}/{n}",
             blocks_in_place_def="kept layers recovered correctly from weights",
             block_map=d["descendant"]["recovered_layers"], shared_fraction=r6(d["descendant"]["shared_fraction"]),
             primary=True, source=f"{src}:descendant.score (Table 25)")

# ---- sketch rows: exact (dedup) + sketch edges ----
for i, r in enumerate(sk["rows"]):
    verdict = {"pos": "related", "sib": "shared-init", "null": "unrelated"}[r["label"]]
    mp = "identity" if r["how"] == "diagonal" else "hungarian"
    scorer = UNG if r["how"] == "diagonal" else UNG_H
    a, b = r["A"], r["B"]
    add_edge(a, b, r["exact"], map_=mp, scorer=scorer, verdict=verdict, primary=True,
             source=f"{SKP}:rows[{i}].exact (sketch_test.py recomputation; outside paper unless matched elsewhere)")
    add_edge(a, b, r["sketch"]["4096"][0], score_type="sketch", map_=mp, scorer=scorer, verdict=verdict, k=4096,
             sketch_seed=0, sketch_by_k={kk: [r6(v) for v in vals] for kk, vals in r["sketch"].items()},
             sketch_def="CountSketch R^{d^2}->R^k of each centered signature; same matching rule; 3 public seeds per k",
             exact_ref=r6(r["exact"]), primary=False, source=f"{SKP}:rows[{i}].sketch['4096'][0] (outside the paper)")
# set null_max on sketch-derived exact edges lacking it, using the pythia pools where they apply
for e in edges:
    if e.get("null_max") is None and e["source"].startswith(SKP):
        a = e["a"]
        if a in ("pythia-160m", "pythia-160m-deduped") and e["map"] == "identity":
            pl = py_pool[(a, "plain", "none|un|diagonal")]
            e["null_max"], e["n_null"], e["null_pool"] = r6(max(pl)), len(pl), f"9 re-seeded models vs {a} (gonogo_pythia.json)"
        elif (a.startswith("pythia") or a in ("hh-sft", "hh-dpo", "chess") or a.startswith("ppo")) and e["map"] == "identity" and e["score_type"] == "exact":
            pl = py_pool[("ALL45", "plain", "none|un|diagonal")]
            e["null_max"], e["n_null"], e["null_pool"] = r6(max(pl)), len(pl), "all 45 pairs among pythia-160m and seed1-9 (gonogo_pythia.json)"

# per-reference pythia null pools (paper's tau = max_j L(A, U_j)) for every non-cut pythia edge
PY_IND = {"pythia-160m"} | {f"pythia-160m-seed{i}" for i in range(1, 10)}
py_edges = [e for e in edges if e["score_type"] == "exact" and e.get("scorer") == UNG and
            (e["source"].startswith(GP) or e["source"].startswith(SKP)) and "~cut" not in e["b"]
            and (e["a"].startswith("pythia") or e["a"] in ("hh-sft", "hh-dpo", "chess") or e["a"].startswith("ppo"))]
for e in py_edges:
    a = e["a"]
    pl = [x["score"] for x in py_edges if x["map"] == e["map"] and x["verdict"] == "unrelated" and "~" not in x["b"]
          and ((x["a"] == a and x["b"] in PY_IND - {a}) or (x["b"] == a and x["a"] in PY_IND - {a}))]
    if pl:
        e["null_max"], e["n_null"] = max(pl), len(pl)
        e["null_pool"] = f"the independent Pythia models (pythia-160m, seed1-9, excluding {a}) scored against {a}, same map"

# paper-only value: chess fine-tune vs pythia-160m (not in any result file)
pl0 = py_pool[("pythia-160m", "plain", "none|un|diagonal")]
add_edge("pythia-160m", "chess", 0.101, map_="identity", scorer=UNG, verdict="related", null_max=r6(max(pl0)), n_null=len(pl0),
         null_pool="9 re-seeded models vs pythia-160m (gonogo_pythia.json)", primary=True,
         note="Value as printed in the paper (3 significant digits); no result file holds it. Chess shares initial weights with pythia-160m via the deduped release.",
         source=f"{PAPER} App. D.8 text ('0.101 against pythia-160m')")

# ---- controlled toy benchmarks ----
TOY_ROLE = {"fine_tune": "finetune", "fine_tune_new_target": "finetune", "noise": "weight-noise", "prune": "pruned",
            "quantize": "quantized", "quant": "quantized", "diff_seed_same_task": "independent", "distilled": "distilled",
            "finetune_same": "finetune", "finetune_diff": "finetune", "independent_same_task": "independent",
            "independent_diff_task": "independent", "random_init": "independent", "distilled_student": "distilled",
            "continued_pretraining": "continued-pretrain", "lora_merge": "adapter-merged", "pruned": "pruned",
            "quantized": "quantized", "independent": "independent", "independent_same_arch": "independent",
            "other_reference": "base"}
toy_edges_by_bench = defaultdict(list)


def toy_model(mid, family, role, base=None, note=None, src=None, **arch):
    add_model(mid, repo=None, role=role, declared_base=base, public=False, family=family, note=note, source=src, **arch)


def toy_edge(bench, a, b, score, verdict, src, **kw):
    e = add_edge(a, b, score, map_=kw.pop("map_", "hungarian"), scorer=kw.pop("scorer", GATED), verdict=verdict,
                 source=src, primary=True, **kw)
    toy_edges_by_bench[bench].append(e)


# MLP-52 (Table 3 MLP, Table 5 'none')
S52 = rel(OR / "lineage_baselines_mlp.json")
cnt = defaultdict(int)
for r in range(2):
    toy_model(f"mlp52-ref{r}", "toy-mlp52", "base", note="Toy residual MLP root (L=16, d=16, h=48), 120 epochs synthetic regression.", src=S52, L=16, d=16, h=48)
for i, p in enumerate(mlp52["pairs"]):
    j = cnt[(p["ref"], p["kind"])]
    cnt[(p["ref"], p["kind"])] += 1
    sid = f"mlp52-ref{p['ref']}-{p['kind']}-{j}"
    toy_model(sid, "toy-mlp52", TOY_ROLE[p["kind"]], base=(f"mlp52-ref{p['ref']}" if p["label"] == 1 or p["kind"] == "distilled" else None),
              note=f"kind={p['kind']}" + ("; teacher=mlp52-ref%d (fresh weights)" % p["ref"] if p["kind"] == "distilled" else "") +
                   "; suspect identity not recorded in source (one node per pair)", src=S52, L=16, d=16, h=48)
    toy_edge("mlp52", f"mlp52-ref{p['ref']}", sid, p["scores"]["diagonal_dominance"], "related" if p["label"] == 1 else "unrelated",
             f"{S52}:pairs[{i}].scores.diagonal_dominance (Table 3 MLP)",
             baselines={k: r6(v) for k, v in p["scores"].items() if k != "diagonal_dominance"})

# MLP-159 (Fig. 1c, Table 10)
S159 = rel(OR / "lineage_phase1_mlp.json")
for i, p in enumerate(mlp159["pairs"]):
    a, b = "mlp159-" + p["reference"], "mlp159-" + p["suspect"]
    toy_model(a, "toy-mlp159", "base", note="Toy residual MLP root (L=24, d=24, h=64), 200 epochs.", src=S159, L=24, d=24, h=64)
    toy_model(b, "toy-mlp159", TOY_ROLE[p["attack_type"]], base=(a if p["label"] == "descendant" else None),
              note=f"attack_type={p['attack_type']}", src=S159, L=24, d=24, h=64)
    toy_edge("mlp159", a, b, p["lineage"], "related" if p["label"] == "descendant" else "unrelated",
             f"{S159}:pairs[{i}].lineage (Table 10, Fig. 1c)",
             baselines={k: r6(p[k]) for k in ("diag_only", "raw_cos", "frob_dist", "z_lineage") if k in p})

# Harder regime: grafts and merges (Table 20)
SH = rel(OR / "lineage_harder_bench.json")
for r in range(2):
    toy_model(f"harder40-ref{r}", "toy-mlp-harder40", "base", note="Toy residual MLP root (L=16, d=16, h=48).", src=SH, L=16, d=16, h=48)
for i, p in enumerate(harder["pairs"]):
    a = f"harder40-ref{p['ref']}"
    sid = f"harder40-ref{p['ref']}-donor{p['donor']}-{p['regime']}-{p['param']}"
    toy_model(sid, "toy-mlp-harder40", "merge" if p["regime"] == "merge" else "graft", base=a if p["fraction"] > 0 else None,
              note=(f"layer graft: {p['param']}/16 blocks from {a} into independent donor {p['donor']}; blocks {p['blocks_from_ref']}"
                    if p["regime"] == "graft" else f"linear merge w={p['param']}*ref + (1-w)*donor {p['donor']}"),
              src=SH, L=16, d=16, h=48)
    toy_edge("harder40", a, sid, p["scores"]["diagonal_dominance"], "related" if p["label"] == 1 else "unrelated",
             f"{SH}:pairs[{i}].scores.diagonal_dominance (Table 20)", fraction=p["fraction"],
             label_rule="related if K>=8 of 16 grafted blocks or merge w>=0.5 (App. D.3)",
             baselines={k: r6(v) for k, v in p["scores"].items() if k != "diagonal_dominance"})

# Branching tree (not in paper)
SB = rel(OR / "lineage_phase1b_branching.json")
ids = branch["all_ids"]
for n in ids:
    info = branch["checkpoints"][n]
    par = info.get("parent")
    role = "base" if n == "C1" else ("finetune" if par else "independent")
    toy_model("branch-" + n, "toy-mlp-branching", role, base=("branch-" + par if par else None),
              note=f"task {info.get('task')}" + (f"; tree role {branch['tree'][n]['role']}" if n in branch["tree"] else ""),
              src=SB, L=24, d=24, h=64)
for i in range(len(ids)):
    for j in range(i + 1, len(ids)):
        a, b = ids[i], ids[j]
        rel_ = "related" if a.startswith("C") and b.startswith("C") else "unrelated"
        toy_edge("branching", "branch-" + a, "branch-" + b, branch["lineage_matrix"][i][j], rel_,
                 f"{SB}:lineage_matrix[{i}][{j}] (not in paper)")

# GPT-2-Small-Lite (Table 7 test split; Fig. 6 all splits)
SG = rel(gpt2b_p)
for r in gpt2b["roots"]:
    toy_model(f"gpt2lite-root_{r['root_idx']}", "toy-gpt2-lite", "base",
              note=f"~30M-param GPT-2 root trained on TinyStories; split={r['split']}; val ppl {r['final_val_ppl']:.2f}", src=SG, L=6, d=384, h=1536)
for dsc in gpt2b["descendants"] + gpt2b["distilled_students"]:
    base = f"gpt2lite-root_{dsc.get('teacher_root_idx', dsc['root_idx'])}"
    toy_model("gpt2lite-" + dsc["id"], "toy-gpt2-lite", TOY_ROLE[dsc["type"]], base=None if dsc["type"] == "distilled_student" else base,
              note=f"type={dsc['type']}" + (f"; distilled from {base} into fresh weights" if dsc["type"] == "distilled_student" else ""),
              src=SG, L=6, d=384, h=1536)
for i, p in enumerate(gpt2b["pairs"]):
    a = "gpt2lite-" + p["reference"]
    b = "gpt2lite-" + p["suspect"]
    tbl = "Table 7" if p["split"] == "test" else "Fig. 6 (non-test split)"
    toy_edge("gpt2lite", a, b, p["lineage"], "related" if p["label"] == "descendant" else "unrelated",
             f"{SG}:pairs[{i}].lineage ({tbl})", split=p["split"],
             distill_top1_agreement=r6(p["quality_metrics"]["top1_agreement"]) if "quality_metrics" in p else None)

# ResNet-18 CIFAR-10 (App. D.4)
SR = rel(OR / "lineage_phase2_resnet18_cifar.json")
for x in rn18["records"]:
    if x["kind"] == "self":
        continue
    a = f"resnet18c-ref_{x['ref']}"
    b = "resnet18c-" + x["suspect"]
    toy_model(a, "toy-resnet18-cifar", "base", note="CIFAR-10 ResNet-18 reference", src=SR)
    toy_model(b, "toy-resnet18-cifar", TOY_ROLE[x["kind"]], base=a if x["label"] == "descendant" else None,
              note=f"kind={x['kind']}", src=SR)
    toy_edge("resnet18c", a, b, x["score"], "related" if x["label"] == "descendant" else "unrelated",
             f"{SR}:records[{rn18['records'].index(x)}].score (App. D.4)", per_block=rlist(x["per_block"], 4))

# Suppression attack (Table 21)
SA = rel(OR / "lineage_section6_attacks.json")
toy_model("attack-ref", "toy-mlp-attack", "base", note="Depth-24 MLP reference (d=24, h=64) for the gradient suppression attack.", src=SA, L=24, d=24, h=64)
for i, r in enumerate(attacks["exp3_gradient_attack"]["runs"]):
    sid = f"attack-lambda{r['lambda_utility']:g}"
    toy_model(sid, "toy-mlp-attack", "adversarial-perturbation", base="attack-ref",
              note=f"reference + learned perturbation minimizing lineage (utility weight lambda={r['lambda_utility']:g}); eval loss {r['eval_y_loss']:.3g} vs reference {attacks['reference_eval_loss']:.3g}",
              src=SA, L=24, d=24, h=64)
    toy_edge("attack", "attack-ref", sid, r["final_lineage"], "related", f"{SA}:exp3_gradient_attack.runs[{i}].final_lineage (Table 21)",
             null_max=0.098, n_null=84, null_pool="Table 10 / Table 21 null range 0.062-0.098 (same configuration)",
             utility_drift=r6(r["utility_drift"]))

# toy null pools: per reference node, max over the benchmark's unrelated edges touching that node
for bench, es in toy_edges_by_bench.items():
    if bench == "attack":
        continue
    pool_by = defaultdict(list)
    for e in es:
        is_pure_null = e["verdict"] == "unrelated" and (bench != "harder40" or e.get("fraction", 0) == 0)
        if is_pure_null:
            pool_by[e["a"]].append(e["score"])
            if bench == "branching":
                pool_by[e["b"]].append(e["score"])
    for e in es:
        pl = pool_by.get(e["a"])
        if pl:
            e["null_max"], e["n_null"] = max(pl), len(pl)
            e["null_pool"] = (f"max over this benchmark's non-descendant pairs with reference {e['a']} (computed here from the source pairs)"
                              if bench != "harder40" else f"pure-donor pairs (K=0 / w=0) for {e['a']} (computed here)")

# one primary exact edge per pair: prefer result files reported in the paper > sketch recomputation > Table 6 laundering > earlier csv
def prio(e):
    src = e["source"]
    if "laundering/" in src:
        return 2
    if src.startswith(CSVR):
        return 3
    if src.startswith(SKP):
        return 1
    return 0
by_pair = defaultdict(list)
for e in edges:
    if e.get("primary") and e["score_type"] == "exact":
        by_pair[frozenset((e["a"], e["b"]))].append(e)
for es in by_pair.values():
    if len(es) > 1:
        es.sort(key=prio)
        for e in es[1:]:
            e["primary"] = False

# ---- detected flag ----
for e in edges:
    if e.get("null_max") is not None:
        e["detected"] = bool(e["score"] > e["null_max"])

# ----------------------------------------------------------------------------- families
FAM = {}


def fam(fid, name, members, arch=None, L=None, d=None, h=None, null_pool_size=None, null_max=None, null_pools=None,
        root=None, public=True, source=None, note=None):
    f = {"id": fid, "name": name, "arch": arch}
    for k, v in (("L", L), ("d", d), ("h", h), ("null_pool_size", null_pool_size), ("null_max", null_max)):
        if v is not None:
            f[k] = v
    if root:
        f["root"] = root
    if null_pools:
        f["null_pools"] = null_pools
    f["public"] = public
    if note:
        f["note"] = note
    f["source"] = source
    FAM[fid] = f
    for m in members:
        if m in models:
            models[m]["family"] = fid


pn = py_pool[("pythia-160m", "plain", "none|un|diagonal")]
pnd = py_pool[("pythia-160m-deduped", "plain", "none|un|diagonal")]
fam("llama2", "LLaMA-2 7B", ["llama2-7b", "llama2-7b-chat", "codellama-7b", "vicuna-7b", "llama2-7b~int8", "llama2-7b~prune30", "llama2-7b~noise1pct"],
    arch="decoder-only, SwiGLU MLP, RMSNorm", L=32, d=4096, h=11008, root="llama2-7b",
    null_pool_size=len(pool["none"]), null_max=r6(max(pool["none"])),
    null_pools=[{"map": "identity", "n": 7, "max": r6(max(pool["none"]))},
                {"map": "coordinate-assignment", "n": 7, "max": r6(max(pool["perm"]))},
                {"map": "dense-procrustes", "n": 7, "max": r6(max(pool["orth"]))}],
    source=f"{GL} (Table 4, Table 26); arch from paper Sec. 4.1")
fam("llama2-13b", "LLaMA-2 13B", ["llama2-13b"], arch=fam_pair["llama2_13b"]["arch"], L=40, d=5120, h=13824, root="llama2-13b",
    source=rel(OR / "transformer_family_pairing_llama2_13b.json"), note="Pairing only; no lineage edges.")
fam("llama3.1", "Llama-3.1 8B", ["llama31-8b", "llama31-8b-instruct", "minitron-4b-depth", "minitron-4b-width", "deepseek-r1-distill-llama-8b"],
    arch="decoder-only, SwiGLU MLP, GQA, RMSNorm", L=32, d=4096, root="llama31-8b",
    null_pool_size=len(md["nulls"]), null_max=r6(max(md["nulls"])),
    null_pools=[{"map": "hungarian (depth)", "n": len(md["nulls"]), "max": r6(max(md["nulls"])), "source": f"{MN}:depth.nulls"},
                {"map": "coordinate-assignment (width)", "n": 2, "max": r6(max(v["perm|un|diagonal"] for v in wn.values())), "source": f"{MN}:width_nulls"},
                {"map": "dense-procrustes (width)", "n": 2, "max": r6(max(v["orth|un|diagonal"] for v in wn.values())), "source": f"{MN}:width_nulls"}],
    source=f"{MN}; {SKP}", note="L/d of llama31-8b from sketch_results.json meta; h not recorded in a source file.")
fam("mistral", "Mistral 7B", ["mistral-7b", "mistral-7b-instruct-v0.1", "solar-10.7b"],
    arch=fam_pair["mistral_7b"]["arch"], L=32, d=4096, h=14336, root="mistral-7b",
    null_pool_size=len(solar_nulls), null_max=r6(max(solar_nulls.values())),
    null_pools=[{"map": "hungarian (depth, SOLAR-style stacks)", "n": len(solar_nulls), "max": r6(max(solar_nulls.values())), "source": DS}],
    source=f"{rel(OR / 'transformer_family_pairing_mistral_7b.json')}; {DS}")
fam("mixtral", "Mixtral 8x7B (MoE)", ["mixtral-8x7b"], arch="MoE, 8 experts", L=32, d=4096, h=14336, root="mixtral-8x7b",
    source=rel(OR / "rq2_moe_mixtral.json"), note="Pairing only; no lineage edges; not in paper.")
fam("qwen2.5", "Qwen2.5", ["qwen2.5-1.5b", "qwen2.5-1.5b-instruct", "qwen2.5-7b"], arch=fam_pair["qwen2_5_7b"]["arch"],
    root="qwen2.5-1.5b", source=f"{rel(OR / 'laundering/laundering_llm_qwen.json')}; {rel(OR / 'transformer_family_pairing_qwen2_5_7b.json')}",
    note="Mixed sizes: Qwen2.5-1.5B (L=28) has one measured edge; Qwen2.5-7B (L=28, d=3584, h=18944) is pairing only. No null pool measured.")
fam("pythia-160m", "Pythia-160M (GPT-NeoX)", [t for t in inv if t.startswith("pythia-160m") and "seed" not in t.replace("data-seed", "").replace("weight-seed", "")] +
    ["hh-sft", "hh-dpo", "chess"] + [f"ppo-seed{i}" for i in range(1, 6)] + [f"pythia-160m~{k}" for k in cuts] +
    [m for m in models if "~rot" in m or ("~cut576" in m and not m.startswith("pythia-160m-seed"))],
    arch="GPT-NeoX, GELU MLP, LayerNorm", L=12, d=768, h=3072, root="pythia-160m",
    null_pool_size=len(pn), null_max=r6(max(pn)),
    null_pools=[{"base": "pythia-160m", "map": "identity", "n": len(pn), "max": r6(max(pn))},
                {"base": "pythia-160m-deduped", "map": "identity", "n": len(pnd), "max": r6(max(pnd))},
                {"base": "all 45 independent pairs", "map": "identity", "n": 45, "max": r6(max(py_pool[("ALL45", "plain", "none|un|diagonal")]))},
                {"base": "all 45 independent pairs", "map": "coordinate-assignment", "n": 45, "max": r6(max(py_pool[("ALL45", "plain", "perm|un|diagonal")]))},
                {"base": "all 45 independent pairs", "map": "dense-procrustes", "n": 45, "max": r6(max(py_pool[("ALL45", "plain", "orth|un|diagonal")]))}],
    source=f"{GP} (Tables 22, 23, 26); arch from paper App. D.8")
for i in range(1, 10):
    fam(f"pythia-160m-seed{i}", f"Pythia-160M re-seed {i}", [f"pythia-160m-seed{i}", f"pythia-160m-seed{i}~cut576"],
        arch="GPT-NeoX, GELU MLP, LayerNorm", L=12, d=768, h=3072, root=f"pythia-160m-seed{i}", source=GP,
        note="Independent re-training of pythia-160m (new init and data order); member of the Pythia null pool.")
for tag, name in [("openllama-7b", "OpenLLaMA 7B"), ("openllama-7b-v2", "OpenLLaMA 7B v2"), ("amber", "LLM360 Amber"),
                  ("baichuan-7b", "Baichuan 7B"), ("baichuan2-7b", "Baichuan2 7B"), ("internlm-7b", "InternLM 7B"), ("yi-6b", "Yi 6B")]:
    fam(tag, name, [tag] + [m for m in models if m.startswith(tag + "~")], arch="LLaMA-2-shape clone (L=32, d=4096, h=11008, SwiGLU)",
        L=32, d=4096, h=11008, root=tag, source=f"{GL}; paper App. B.4", note="Independently trained; member of the LLaMA-2 null pool.")
fam("tinyllama", "TinyLlama", ["tinyllama-1.1b"], arch="LLaMA-style, smaller", L=22, d=2048, root="tinyllama-1.1b", source=TT,
    note="Independent; scored against LLaMA-2-7B with residual map + block matching.")
fam("qwen1.5", "Qwen1.5 7B", ["qwen1.5-7b"], root="qwen1.5-7b", source=CSVR, note="Independent null in an earlier run only.")
fam("gpt2", "GPT-2 (OpenAI)", ["gpt2", "gpt2-medium", "gpt2-large", "gpt2-xl"], arch="GPT-2, GELU MLP, LayerNorm", L=12, d=768, root="gpt2",
    source=rel(OR / "gpt2_mlp_pairing.json"), note="Pairing only; no lineage edges measured between public GPT-2 checkpoints.")
fam("bert", "BERT", ["bert-base-uncased"], arch=fam_pair["bert"]["arch"], L=12, root="bert-base-uncased",
    source=rel(OR / "transformer_family_pairing_bert.json"), note="Pairing only.")
fam("whisper", "Whisper", ["whisper-tiny", "whisper-base", "whisper-small"], arch="encoder-decoder speech transformer", root="whisper-tiny",
    source=rel(OR / "whisper_pairing.json"), note="Pairing only.")
fam("vision", "Vision (torchvision)", ["vit-b-16", "resnet50", "resnet101", "resnet152", "convnext-tiny"], arch="ViT / bottleneck ResNet / ConvNeXt",
    source=rel(OR / "architecture_aware_master_table.json"), note="Pairing only.")


def toy_fam(fid, name, arch, L, d, h, bench, src, note):
    es = [e for e in toy_edges_by_bench[bench] if e["verdict"] == "unrelated" and (bench != "harder40" or e.get("fraction", 0) == 0)]
    fam(fid, name, [], arch=arch, L=L, d=d, h=h, null_pool_size=len(es) if es else None,
        null_max=max(e["score"] for e in es) if es else None, public=False, source=src, note=note)


toy_fam("toy-mlp52", "Toy residual MLP, 52-pair benchmark", "residual MLP (synthetic regression)", 16, 16, 48, "mlp52", S52,
        "Authors' toy models (Table 3 MLP). null_pool_size/null_max = all non-descendant pairs (computed here).")
toy_fam("toy-mlp159", "Toy residual MLP, 159-pair benchmark", "residual MLP (synthetic regression)", 24, 24, 64, "mlp159", S159,
        "Authors' toy models (Fig. 1c, Table 10; paper max null 0.098).")
toy_fam("toy-mlp-harder40", "Toy MLP grafts and merges", "residual MLP", 16, 16, 48, "harder40", SH, "Authors' toy models (Table 20). Null pool = pure-donor pairs.")
toy_fam("toy-mlp-branching", "Toy MLP branching tree", "residual MLP", 24, 24, 64, "branching", SB, "Authors' toy models; not in the paper.")
toy_fam("toy-gpt2-lite", "GPT-2-Small-Lite benchmark", "GPT-2 (6 layers, 6 heads), TinyStories", 6, 384, 1536, "gpt2lite", SG,
        "Authors' ~30M-param models (Table 7, Fig. 6).")
toy_fam("toy-resnet18-cifar", "CIFAR-10 ResNet-18", "ResNet-18", None, None, None, "resnet18c", SR, "Authors' models (App. D.4); per_block has 5 scored blocks.")
fam("toy-mlp-attack", "Toy MLP suppression attack", [], arch="residual MLP", L=24, d=24, h=64, null_pool_size=84, null_max=0.098, public=False,
    source=f"{SA}; paper Table 10/21", note="Null range 0.062-0.098 from paper Table 10/21 (84 nulls).")
for m in models.values():
    if "family" not in m or m["family"] is None:
        m["family"] = None
# synthetic stacks / cuts of independent models belong to the independent model's family
for mid, m in models.items():
    if m.get("family") is None and "~" in mid:
        base = mid.split("~")[0]
        if base in models and models[base].get("family"):
            m["family"] = models[base]["family"]

# ----------------------------------------------------------------------------- hub counts
roots = {}
for repo, v in counts["roots"].items():
    rv = {k: x for k, x in v.items() if x is not None}
    for k in ("finetune", "quantized", "adapter", "merge"):
        x = counts.get("extra2", {}).get(f"{repo} {k}")
        if x is not None and k not in rv:
            rv[k] = x
    measured = [mid for mid, m in models.items() if m.get("hub_counts_root") == repo]
    if measured:
        rv["measured_as"] = measured
    roots[repo] = rv
hub_counts = {"date": counts["date"], "roots": roots,
              "totals": counts.get("totals"), "totals_date": counts.get("totals_date"),
              "hub_wide": {k: v for k, v in counts.get("extra2", {}).items() if not any(k.startswith(r) for r in counts["roots"])},
              "note": "Counts of Hub models declaring base_model relation (finetune/adapter/quantized/merge) per root. "
                      "gpt-oss-20b and DeepSeek-V3 finetune/quantized come from counts.json:extra2; their adapter/merge were not recorded.",
              "source": "training-leaves-traces/data/counts.json"}

# ----------------------------------------------------------------------------- headlines
P = PAPER
headlines = [
    {"claim": "CRS AUROC on the 52-pair MLP and 45-pair GPT-2 benchmarks", "value": "1.00 / 1.00 (Gap-Z +51.6 / +31.0)", "source": f"{P} Table 3"},
    {"claim": "Speed vs nearest robust baseline (Re-Basin+scale) on GPT-2", "value": "76x faster (5 vs 388 ms)", "source": f"{P} Table 5, App. D.2"},
    {"claim": "LLaMA-2-7B descendants: chat / Vicuna / CodeLlama", "value": "0.995 / 0.996 / 0.337", "source": f"{P} Table 4"},
    {"claim": "Seven independent LLaMA-2-shape models vs LLaMA-2-7B", "value": "|L| < 6e-5 (max 5.1e-5)", "source": f"{P} Table 4, Table 26"},
    {"claim": "Pythia-160M SFT / DPO / PPO descendants", "value": "0.9999 / 0.9998 / 0.9983-0.9984", "source": f"{P} Table 23"},
    {"claim": "Pythia chess fine-tune vs deduped / vs pythia-160m", "value": "0.333 / 0.101", "source": f"{P} App. D.8"},
    {"claim": "Pythia null max (seed1-9) vs pythia-160m / deduped", "value": "9.0e-4 / 1.2e-3", "source": f"{P} Table 23"},
    {"claim": "Pythia same-init siblings vs pythia-160m", "value": "0.07-0.25", "source": f"{P} Table 22"},
    {"claim": "SOLAR-10.7B vs Mistral-7B (depth upscaled 32->48)", "value": "0.847, 48/48 layers traced", "source": f"{P} Table 25"},
    {"claim": "Minitron-4B-Depth / -Width vs Llama-3.1-8B", "value": "0.840 / 0.674", "source": f"{P} Table 25, Table 26"},
    {"claim": "Independent models given the same depth/width change", "value": "<= 9.3e-3", "source": f"{P} Sec. 4.3, App. F"},
    {"claim": "Pythia keep-6 / keep-3 layer cuts (authors' own, retrained)", "value": "0.968 / 0.912", "source": f"{P} Table 25"},
    {"claim": "GPT-2 benchmark weakest descendant vs strongest non-descendant", "value": "0.851 (70% pruned) vs 0.004", "source": f"{P} Table 7"},
    {"claim": "Distilled students: behaviour up, lineage not", "value": "+1.4 pts top-1 agreement, L ~ 0.002", "source": f"{P} Sec. 4.3, App. D.5"},
    {"claim": "MLP 85% sparsity: weakest descendant vs max null", "value": "0.45 vs 0.098", "source": f"{P} Sec. 4.3, Table 10"},
    {"claim": "Trace concentration alone as a lineage score", "value": "AUROC 0.417", "source": f"{P} Sec. 3.4, App. D.6"},
    {"claim": "Projection pairing accuracy across 6 LM families (canonical MLP path)", "value": "100% (random init <= 4%)", "source": f"{P} Table 2"},
    {"claim": "Centering removes spurious similarity between independent GPT-2 models", "value": "0.028 -> 0.0015 (19x)", "source": f"{P} Sec. 3.3, App. C.5"},
    {"claim": "Weight cosine signal lost under hidden-unit permutation (public derivatives)", "value": "> 93%; CRS changes < 1e-7", "source": f"{P} Table 6"},
    {"claim": "Hugging Face models (all / text-generation), 13 Dec 2026", "value": f"{counts['totals']['all models']:,} / {counts['totals']['text-generation']:,}",
     "source": "training-leaves-traces/data/counts.json:totals"},
    {"claim": "CountSketch k=4096 (256 KB per 32-block model) keeps every verdict", "value": "7B: weakest related 0.834, strongest unrelated 0.036; Pythia: 0.325 vs 0.014",
     "source": "training-leaves-traces/data/sketch_results.json:summary (outside the paper)"},
]

# ----------------------------------------------------------------------------- finalize
# role vocabulary check
BASE_ROLES = {"base", "finetune", "rlhf", "adapter-merged", "quantized", "merge", "continued-pretrain", "pruned",
              "depth-upscaled", "width-pruned", "distilled", "independent", "shared-init-sibling"}
EXT_ROLES = {"weight-noise", "graft", "residual-rotated", "adversarial-perturbation"}
bad = {m["role"] for m in models.values()} - BASE_ROLES - EXT_ROLES
assert not bad, bad
ids = set(models)
for e in edges:
    assert e["a"] in ids and e["b"] in ids, (e["a"], e["b"])
    assert e["verdict"] in ("related", "shared-init", "unrelated"), e

model_list = []
ORDER = ["id", "repo", "revision", "revision_note", "family", "role", "declared_base", "public", "params", "params_source",
         "L", "d", "h", "L_note", "n_experts", "weights_gb_on_hub", "hub_counts_root", "note", "pairing", "pairing_source",
         "random_init_pair_acc", "trace_conc", "trace_conc_def", "trace_raw", "trace_raw_def", "trace_s_mean_over_experts",
         "trace_s_def", "sketch_sample", "source"]
for mid, m in models.items():
    m["n_edges"] = sum(1 for e in edges if mid in (e["a"], e["b"]))
    model_list.append({k: m[k] for k in ORDER + ["n_edges"] if k in m and m[k] is not None or k in ("repo", "declared_base") and k in m})

EORDER = ["a", "b", "score", "score_type", "map", "scorer", "primary", "verdict", "detected", "null_max", "n_null", "null_pool",
          "null_scores", "blocks_in_place", "blocks_in_place_def", "shared_fraction", "fraction", "label_rule", "split",
          "measured_on", "k", "sketch_seed", "exact_ref", "sketch_by_k", "sketch_def", "block_min", "block_max", "per_block",
          "block_map", "block_map_def", "G", "G_def", "perm_monotone_fraction", "utility_drift", "distill_top1_agreement",
          "note", "variants", "baselines", "also_measured", "source"]
edge_list = []
for e in edges:
    extra = set(e) - set(EORDER)
    assert not extra, extra
    edge_list.append({k: e[k] for k in EORDER if k in e and e[k] is not None})

catalog = {
    "meta": {
        "built": "2026-12-20",
        "description": "Every model and lineage score measured for 'Training Leaves Traces' (CRS). Only measured values; "
                       "each edge's source names file:key and, where matched, the paper table.",
        "sources": SOURCES,
        "conventions": {
            "edge.a / edge.b": "a = reference (base) model, b = suspect. Scores are symmetric (App. B.2).",
            "edge.verdict": "ground-truth relationship from the source labels: related (weight descendant), shared-init (same initial weights, different training; Pythia siblings), unrelated (independent init, incl. distilled students).",
            "edge.detected": "score > null_max (the paper's protocol, Eq. 8). Missing when no null pool applies. A related edge with detected=false is a real miss (e.g. rotated controls under the identity map).",
            "edge.primary": "true for the exact score the paper reports for that pair (one per pair); other maps of the same pair and all sketch edges have primary=false.",
            "edge.score_type": "exact = full branch products; sketch = CountSketch fingerprint, k=4096, seed 0 (all k and 3 seeds in sketch_by_k). Sketch results are outside the paper.",
            "edge.map": "identity (no residual map, block i vs block i), hungarian (block matching for different depths), coordinate-assignment (Table 26 'Assign.', estimator 'perm'), dense-procrustes (Table 26 'Dense', estimator 'orth'); '+hungarian' when both apply.",
            "edge.scorer": "ungated-diagonal = paper's public-checkpoint score (App. D.8 / Table 4); ungated-hungarian = same with block matching (App. F); gated-hungarian = Eq. 5-7 default on the controlled benchmarks.",
            "edge.variants": "raw keys from the source for other estimators/products: un = unfolded products (paper), fo = norm gains folded in; diagonal vs hungarian matching.",
            "edge.null_max": "largest score of an independent model against the same reference under the same map. For toy benchmarks it is computed here as the max over that source's non-descendant pairs sharing the reference (documented in null_pool).",
            "edge.also_measured": "the same pair/map/scorer measured in another file; values agree to <=1e-4 unless noted.",
            "model.role": "relationship to declared_base. Extended beyond the requested list with: weight-noise, graft, residual-rotated, adversarial-perturbation (toy/synthetic only).",
            "model.public": "true if the checkpoint is downloadable (HF Hub or torchvision). false = authors' toy/synthetic/simulated models.",
            "model.revision": "full Hub commit from data/inventory.json; 10-char prefix from paper Table 8 for models outside the inventory; torchvision weight name for vision models.",
            "model.params": "Hub safetensors parameter total from the feasibility pass snapshot (top3000/recent3000); missing where that snapshot lacked the repo.",
            "model.trace_conc / sketch_sample": "copied from site/data.js (only Mistral-7B, SOLAR-10.7B; barcodes also LLaMA-2-7B). trace_raw is raw tr(M), a different quantity.",
            "toy node ids": "mlp52-* and harder40-* suspects are not individually identified in the source; one node per pair.",
        },
        "downsampling": "None needed. Per-block arrays are stored in full (largest: 48 blocks; Minitron G is 32x16). Floats rounded to 6 significant digits (per_block arrays to 4 decimals as in the sources).",
        "excluded": [
            "experimentsV2 toy_v2_* (anonymous width/depth toy; distributions only, no model identities; not in paper)",
            "laundering by_cell / laundering_full / rotation reports (AUROC summaries of the MLP-52 bank, which is included via lineage_baselines_mlp.json)",
            "lineage_section6_attacks exp1/exp2 (invariance checks: rotated/permuted reference scores ~1.0)",
            "older backups (*tau05_backup*) and superseded runs (lineage_real_llm.csv v1)",
            "case_studies/* (parent-retrieval PoCs on separate toy banks)",
        ],
    },
    "families": list(FAM.values()),
    "models": model_list,
    "edges": edge_list,
    "hub_counts": hub_counts,
    "headlines": headlines,
}
OUT.parent.mkdir(exist_ok=True)
OUT.write_text(json.dumps(catalog, separators=(",", ":"), ensure_ascii=False))
print("wrote", OUT, OUT.stat().st_size / 1024, "KB")
print("models", len(model_list), "edges", len(edge_list), "families", len(FAM))
