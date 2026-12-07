"""Real-model version of: "an attacker keeps a random half of the layers, retrains until the
model works again; do we catch it?"

pythia-160m (12 layers, pinned revision): keep a random K of the 12 layers (original order),
retrain on TinyStories (local cache) until the validation loss recovers, then score against
pythia-160m with the paper's centered signatures, identity residual map (width unchanged),
and rectangular Hungarian block matching (12 x K). Nulls: pythia-160m-seed1..9 with a random
K of their 12 layers kept. Reports validation loss (full / cut / retrained), the lineage score
(mean over matched blocks), the shared fraction (sum / 12), and whether the matching recovers
which original layers survived.

Usage: python3 -I experimentsV2/depth_attack_pythia.py [--keep 6] [--steps 300] [--seed 0]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lineage_map as lm  # noqa: E402
from fetch_weights import DL, INV, load  # noqa: E402

TS = Path.home() / ".cache/huggingface/datasets/roneneldan___tiny_stories/default/0.0.0/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
SEQ, BATCH = 256, 8


def token_blocks(tok, arrow, n_blocks, seed):
    from datasets import Dataset
    ds = Dataset.from_file(str(arrow))
    idx = np.random.default_rng(seed).permutation(len(ds))
    ids, out = [], []
    for i in idx:
        ids += tok(ds[int(i)]["text"])["input_ids"] + [tok.eos_token_id]
        while len(ids) >= SEQ:
            out.append(ids[:SEQ])
            ids = ids[SEQ:]
            if len(out) == n_blocks:
                return torch.tensor(out)
    return torch.tensor(out)


@torch.no_grad()
def eval_loss(model, val):
    model.eval()
    losses = [model(input_ids=val[i:i + 16], labels=val[i:i + 16], use_cache=False).loss.item()
              for i in range(0, len(val), 16)]
    return float(np.mean(losses))


def products(model):
    Ms = []
    for layer in model.gpt_neox.layers:
        w_in = layer.mlp.dense_h_to_4h.weight.detach().double()
        w_out = layer.mlp.dense_4h_to_h.weight.detach().double()
        Ms.append((w_out @ w_in).numpy())
    return Ms


def score(MsA, MsB):
    G = lm.similarity_matrix(MsA, MsB, np.eye(MsA[0].shape[0]))
    r, c = linear_sum_assignment(-G)
    order = np.argsort(c)
    return float(G[r, c].mean()), float(G[r, c].sum() / len(MsA)), r[order].tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", type=int, default=6)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=2e-4)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(8)
    t0 = time.time()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    info = INV["pythia-160m"]
    cache = DL / "hf_pythia"
    tok = AutoTokenizer.from_pretrained(info["repo"], revision=info["sha"], cache_dir=cache)
    model = AutoModelForCausalLM.from_pretrained(info["repo"], revision=info["sha"], cache_dir=cache,
                                                 dtype=torch.float32)
    val = token_blocks(tok, TS / "tiny_stories-validation.arrow", 96, seed=1)
    train = token_blocks(tok, TS / "tiny_stories-train-00000-of-00004.arrow", args.steps * BATCH, seed=2)
    loss_full = eval_loss(model, val)

    L = len(model.gpt_neox.layers)
    keep = sorted(np.random.default_rng(args.seed).choice(L, args.keep, replace=False).tolist())
    model.gpt_neox.layers = nn.ModuleList([model.gpt_neox.layers[i] for i in keep])
    model.config.num_hidden_layers = args.keep
    for j, layer in enumerate(model.gpt_neox.layers):
        if hasattr(layer.attention, "layer_idx"):
            layer.attention.layer_idx = j
    loss_cut = eval_loss(model, val)
    print(f"kept layers {keep}; val loss full {loss_full:.3f} -> cut {loss_cut:.3f} "
          f"({time.time() - t0:.0f}s)", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 20) * 0.5 * (1 + np.cos(np.pi * s / args.steps)))
    curve = []
    for s in range(args.steps):
        model.train()
        x = train[s * BATCH:(s + 1) * BATCH]
        loss = model(input_ids=x, labels=x, use_cache=False).loss
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if (s + 1) % 50 == 0 or s == 0:
            curve.append((s + 1, float(loss.item())))
            print(f"  step {s + 1}/{args.steps} train loss {loss.item():.3f} ({time.time() - t0:.0f}s)", flush=True)
    loss_healed = eval_loss(model, val)

    ref = load("pythia-160m")
    MsA = list(ref["Ms"].astype(np.float64))
    MsB = products(model)
    s_mean, s_frac, recovered = score(MsA, MsB)
    rng = np.random.default_rng(100 + args.seed)
    nulls = []
    for k in range(1, 10):
        Ms = load(f"pythia-160m-seed{k}")["Ms"].astype(np.float64)
        sub = sorted(rng.choice(L, args.keep, replace=False).tolist())
        nulls.append(score(MsA, [Ms[i] for i in sub])[0])
    out = {"keep": keep, "steps": args.steps, "lr": args.lr,
           "val_loss": {"full": loss_full, "cut": loss_cut, "retrained": loss_healed},
           "train_curve": curve,
           "descendant": {"score": s_mean, "shared_fraction": s_frac, "recovered_layers": recovered,
                          "recovered_correctly": int(sum(a == b for a, b in zip(recovered, keep)))},
           "nulls": nulls, "null_max": max(nulls), "seconds": round(time.time() - t0)}
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / f"depth_attack_pythia_keep{args.keep}_seed{args.seed}.json").write_text(json.dumps(out, indent=1))
    print(f"\nval loss: full {loss_full:.3f} | cut {loss_cut:.3f} | retrained {loss_healed:.3f}")
    print(f"descendant score {s_mean:.4f} (shared fraction {s_frac:.3f}); null max {max(nulls):.2e} "
          f"(n=9); margin {s_mean / max(nulls):.0f}x")
    print(f"kept layers {keep}; recovered {recovered} -> {out['descendant']['recovered_correctly']}/{args.keep} correct")


if __name__ == "__main__":
    main()
