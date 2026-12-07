"""Resolve pinned revisions and list weight/tokenizer files with sizes.
Writes results/inventory.json. Metadata only; downloads no weights."""
import json
import sys
from pathlib import Path

from huggingface_hub import HfApi

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from manifest import ALL  # noqa: E402

api = HfApi()
out = {}
for tag, (repo, short, role, ref) in ALL.items():
    try:
        sha = None
        if short:
            for c in api.list_repo_commits(repo):
                if c.commit_id.startswith(short):
                    sha = c.commit_id
                    break
        if sha is None:
            sha = api.model_info(repo).sha
            note = "pinned-to-current" if not short else "PREFIX-NOT-FOUND-using-current"
        else:
            note = "ok"
        info = api.model_info(repo, revision=sha, files_metadata=True)
        files = {s.rfilename: s.size for s in info.siblings}
        weights = {f: s for f, s in files.items()
                   if f.endswith((".safetensors", ".bin", ".pt")) and "optimizer" not in f}
        out[tag] = {"repo": repo, "sha": sha, "note": note, "role": role, "ref": ref,
                    "weights": weights,
                    "tokenizer": [f for f in files if f.startswith("tokenizer")],
                    "weights_gb": round(sum(v or 0 for v in weights.values()) / 1e9, 2)}
        fmt = sorted({f.rsplit(".", 1)[-1] for f in weights})
        print(f"{tag:26s} {note:30s} {out[tag]['weights_gb']:7.2f} GB  {fmt}  tok={out[tag]['tokenizer']}",
              flush=True)
    except Exception as e:  # keep going; report at the end
        out[tag] = {"repo": repo, "error": repr(e)}
        print(f"{tag:26s} ERROR {e!r}", flush=True)

(HERE / "results").mkdir(exist_ok=True)
(HERE / "results" / "inventory.json").write_text(json.dumps(out, indent=2))
