"""Checkpoints for the null go/no-go, pinned to the revisions in the paper's
Table 15 (first 10 characters of the commit hash). TinyLlama is not in the
paper; it is pinned when first resolved.

Roles:
  ref    reference model
  null   independently trained (null pool)
  sib    same initial weights as the reference (Pythia siblings)
  desc   weight descendant of the reference
"""

PPO = "lm-human-preference-details/train_policy_accelerate_tf_adam_pythia-160m__descriptiveness_offline_5k.json__seed{}"

PYTHIA = [
    # tag, repo, short revision, role, reference tag
    ("pythia-160m", "EleutherAI/pythia-160m", "50f5173d93", "ref", None),
    ("pythia-160m-deduped", "EleutherAI/pythia-160m-deduped", "582159a2df", "sib", "pythia-160m"),
    ("pythia-160m-v0", "EleutherAI/pythia-160m-v0", "3ef0c8cc72", "sib", "pythia-160m"),
    ("pythia-160m-deduped-v0", "EleutherAI/pythia-160m-deduped-v0", "26b9eeef10", "sib", "pythia-160m"),
    ("pythia-160m-alldropout", "EleutherAI/pythia-160m-alldropout", "e1f9953413", "sib", "pythia-160m"),
    ("pythia-160m-attndropout", "EleutherAI/pythia-160m-attndropout", "470601514d", "sib", "pythia-160m"),
    ("pythia-160m-hiddendropout", "EleutherAI/pythia-160m-hiddendropout", "47ffaf06fd", "sib", "pythia-160m"),
    ("pythia-160m-data-seed1", "EleutherAI/pythia-160m-data-seed1", "dfa32dc674", "sib", "pythia-160m"),
    ("pythia-160m-data-seed2", "EleutherAI/pythia-160m-data-seed2", "3b725b0a0f", "sib", "pythia-160m"),
    ("pythia-160m-data-seed3", "EleutherAI/pythia-160m-data-seed3", "c8baaae0f5", "sib", "pythia-160m"),
    ("pythia-160m-weight-seed1", "EleutherAI/pythia-160m-weight-seed1", "fe3e1d29ca", "sib", "pythia-160m"),
    ("pythia-160m-weight-seed2", "EleutherAI/pythia-160m-weight-seed2", "e93e68ff08", "sib", "pythia-160m"),
    ("pythia-160m-weight-seed3", "EleutherAI/pythia-160m-weight-seed3", "0e6423cce7", "sib", "pythia-160m"),
    ("hh-sft", "lomahony/eleuther-pythia160m-hh-sft", "6b539cf307", "desc", "pythia-160m"),
    ("hh-dpo", "lomahony/eleuther-pythia160m-hh-dpo", "4452d9dc18", "desc", "pythia-160m"),
    ("chess", "BlueSunflower/Pythia-160M-chess", "181c4b736c", "desc", "pythia-160m-deduped"),
    ("ppo-seed1", PPO.format(1), "47cabcdc5a", "desc", "pythia-160m"),
    ("ppo-seed2", PPO.format(2), "4c63ef84c1", "desc", "pythia-160m"),
    ("ppo-seed3", PPO.format(3), "5a7c1d6539", "desc", "pythia-160m"),
    ("ppo-seed4", PPO.format(4), "5749b0109d", "desc", "pythia-160m"),
    ("ppo-seed5", PPO.format(5), "6e7d8a52c1", "desc", "pythia-160m"),
] + [
    (f"pythia-160m-seed{k}", f"EleutherAI/pythia-160m-seed{k}", rev, "null", None)
    for k, rev in enumerate(["5ed55222b3", "6e9b9f6270", "a74886a25b", "c7a7ebcc54",
                             "7682ee9da4", "78e11a97c6", "11b513c3f6", "2149b1efc1",
                             "08020a8fab"], start=1)
]

LLAMA = [
    ("llama2-7b", "NousResearch/Llama-2-7b-hf", "8efe6c9b93", "ref", None),
    ("llama2-7b-chat", "NousResearch/Llama-2-7b-chat-hf", "351844e75e", "desc", "llama2-7b"),
    ("codellama-7b", "codellama/CodeLlama-7b-hf", "6c284d1468", "desc", "llama2-7b"),
    ("amber", "LLM360/Amber", "2d35937a32", "null", None),
    ("tinyllama-1.1b", "TinyLlama/TinyLlama_v1.1", None, "null", None),
    ("openllama-7b", "openlm-research/open_llama_7b", "6fb184ff23", "null", None),
    ("openllama-7b-v2", "openlm-research/open_llama_7b_v2", "e5961def23", "null", None),
    ("baichuan-7b", "baichuan-inc/Baichuan-7B", "5d86e56a58", "null", None),
    ("baichuan2-7b", "baichuan-inc/Baichuan2-7B-Base", "f9d4d8dd2f", "null", None),
    ("internlm-7b", "internlm/internlm-7b", "96e127d08d", "null", None),
    ("yi-6b", "01-ai/Yi-6B", "80080be87e", "null", None),
]

# Real depth change: SOLAR-10.7B is Mistral-7B depth up-scaled (layers 0-23 + 8-31 -> 48)
# and then continued-pretrained.
DEPTH = [
    ("mistral-7b", "mistralai/Mistral-7B-v0.1", "27d67f1b5f", "ref", None),
    ("solar-10.7b", "upstage/SOLAR-10.7B-v1.0", None, "desc", "mistral-7b"),
    # Llama-3.1-8B pruned by NVIDIA: Depth removes 16 of 32 layers, Width cuts the residual
    # width 4096 -> 3072 (and MLP/heads); both then distilled from the 8B model.
    ("llama31-8b", "meta-llama/Llama-3.1-8B", "d04e592bb4", "ref", None),
    ("minitron-4b-depth", "nvidia/Llama-3.1-Minitron-4B-Depth-Base", None, "desc", "llama31-8b"),
    ("minitron-4b-width", "nvidia/Llama-3.1-Minitron-4B-Width-Base", None, "desc", "llama31-8b"),
]

ALL = {t: (repo, rev, role, ref) for t, repo, rev, role, ref in PYTHIA + LLAMA + DEPTH}
