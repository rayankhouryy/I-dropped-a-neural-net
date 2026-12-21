"""Fetch only what the lineage score needs from a public checkpoint, then discard the rest.

Per model it keeps: MLP branch products M_l = W_out W_in (float32 for d <= 1024, float16
above), the pre-MLP norm gains, the input token embedding (float16), the vocabulary
(id -> token string), and a meta.json. Everything is pinned to the revision in
results/inventory.json (the paper's Table 15 hashes).

safetensors repos: HTTP range requests fetch just the needed tensors (no full download).
.bin repos in torch's zip format: also range requests (central directory, then data.pkl
read by a restricted unpickler that only resolves tensor-rebuild stubs, then only the
needed storages). Legacy non-zip .bin: one shard at a time is downloaded into a fresh
directory, loaded with torch.load(weights_only=True), and deleted after extraction.

Cache:     ~/lineage_v2_cache/<tag>/
Downloads: ~/lineage_v2_dl/<tag>/   (removed after each model)

Usage: python3 -I experimentsV2/fetch_weights.py TAG [TAG ...]   (or 'pythia' for all Pythia)
"""
from __future__ import annotations

import collections
import io
import json
import pickle
import shutil
import struct
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
import torch
from huggingface_hub import hf_hub_download

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from manifest import PYTHIA  # noqa: E402

import os  # noqa: E402

# Override with LINEAGE_CACHE / LINEAGE_DL to put the cache on a larger volume (e.g. SageMaker).
CACHE = Path(os.environ.get("LINEAGE_CACHE", Path.home() / "lineage_v2_cache"))
DL = Path(os.environ.get("LINEAGE_DL", Path.home() / "lineage_v2_dl"))
# Parallel layer fetches. 3 suits a laptop; raise it (e.g. 8) on a cloud box with more bandwidth.
WORKERS = int(os.environ.get("LINEAGE_FETCH_WORKERS", "3"))
# Branch products run on CUDA when available (float32, TF32 off so results match the CPU path).
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cuda.matmul.allow_tf32 = False
INV = json.loads((HERE / "results" / "inventory.json").read_text())
DTYPES = {"F16": torch.float16, "BF16": torch.bfloat16, "F32": torch.float32}
SESSION = requests.Session()


def _auth():
    """Bearer header from the standard HF credential store (needed for gated repos)."""
    from huggingface_hub import get_token
    tok = get_token()
    return {"Authorization": f"Bearer {tok}"} if tok else {}


def _get(url, a, b, tries=5):
    for t in range(tries):
        try:
            r = SESSION.get(url, headers={"Range": f"bytes={a}-{b}", **_auth()}, timeout=300)
            r.raise_for_status()
            if len(r.content) != b - a + 1:
                raise IOError(f"short read {len(r.content)} != {b - a + 1}")
            return r.content
        except Exception:
            if t == tries - 1:
                raise
            time.sleep(2 * (t + 1))


class RemoteSafetensors:
    def __init__(self, repo, sha, fname):
        self.url = f"https://huggingface.co/{repo}/resolve/{sha}/{fname}"
        n = struct.unpack("<Q", _get(self.url, 0, 7))[0]
        self.header = json.loads(_get(self.url, 8, 7 + n))
        self.base = 8 + n

    def keys(self):
        return [k for k in self.header if k != "__metadata__"]

    def get(self, key):
        h = self.header[key]
        a, b = h["data_offsets"]
        raw = bytearray(_get(self.url, self.base + a, self.base + b - 1))
        return torch.frombuffer(raw, dtype=DTYPES[h["dtype"]]).reshape(h["shape"])


def _family_keys(keys):
    if any(".mlp.dense_h_to_4h.weight" in k for k in keys):
        fam = {"norm": "ln", "w_in": "mlp.dense_h_to_4h.weight", "w_out": "mlp.dense_4h_to_h.weight",
               "gamma": "post_attention_layernorm.weight", "embed": "embed_in.weight"}
    elif any(".mlp.up_proj.weight" in k for k in keys):
        fam = {"norm": "rms", "w_in": "mlp.up_proj.weight", "w_out": "mlp.down_proj.weight",
               "gamma": "post_attention_layernorm.weight", "embed": "embed_tokens.weight"}
    else:
        raise ValueError("unknown family")
    return fam


def _layer_key(keys, i, suffix):
    hits = [k for k in keys if k.endswith(f"layers.{i}.{suffix}")]
    if len(hits) != 1:
        raise KeyError(f"layer {i} {suffix}: {hits}")
    return hits[0]


def _embed_key(keys, suffix):
    hits = [k for k in keys if k.endswith(suffix)]
    if len(hits) != 1:
        raise KeyError(f"{suffix}: {hits}")
    return hits[0]


def _n_layers(keys, fam):
    import re
    idx = [int(m.group(1)) for k in keys for m in [re.search(r"layers\.(\d+)\." + re.escape(fam["w_in"]) + "$", k)] if m]
    return max(idx) + 1


# ----------------------------------------------------------------- vocab
def _varint(buf, i):
    shift = result = 0
    while True:
        b = buf[i]
        i += 1
        result |= (b & 0x7F) << shift
        if not b & 0x80:
            return result, i
        shift += 7


def _skip(buf, i, wt):
    if wt == 0:
        return _varint(buf, i)[1]
    if wt == 1:
        return i + 8
    if wt == 2:
        n, i = _varint(buf, i)
        return i + n
    if wt == 5:
        return i + 4
    raise ValueError(f"wire type {wt}")


def sentencepiece_pieces(path):
    """Piece strings from a SentencePiece ModelProto (field 1 = repeated pieces)."""
    buf = Path(path).read_bytes()
    i, pieces = 0, []
    while i < len(buf):
        key, i = _varint(buf, i)
        field, wt = key >> 3, key & 7
        if field == 1 and wt == 2:
            n, i = _varint(buf, i)
            chunk, i = buf[i:i + n], i + n
            j, piece = 0, None
            while j < len(chunk):
                k2, j = _varint(chunk, j)
                if k2 >> 3 == 1 and k2 & 7 == 2:
                    m, j = _varint(chunk, j)
                    piece = chunk[j:j + m].decode("utf-8", "replace")
                    j += m
                else:
                    j = _skip(chunk, j, k2 & 7)
            pieces.append(piece)
        else:
            i = _skip(buf, i, wt)
    return pieces


def vocab_of(repo, sha, tok_files, dl):
    if "tokenizer.json" in tok_files:
        p = hf_hub_download(repo, "tokenizer.json", revision=sha, local_dir=dl)
        tok = json.loads(Path(p).read_text())
        voc = tok["model"]["vocab"]
        pairs = list(voc.items()) if isinstance(voc, dict) else [(t, i) for i, (t, _) in enumerate(voc)]
        pairs += [(a["content"], a["id"]) for a in tok.get("added_tokens", [])]
        out = [None] * (max(i for _, i in pairs) + 1)
        for t, i in pairs:
            out[i] = t
        return out, "tokenizer.json"
    p = hf_hub_download(repo, "tokenizer.model", revision=sha, local_dir=dl)
    return sentencepiece_pieces(p), "tokenizer.model"


# ----------------------------------------------------------------- .bin over range requests
_DT = {"HalfStorage": torch.float16, "BFloat16Storage": torch.bfloat16, "FloatStorage": torch.float32,
       "DoubleStorage": torch.float64, "BoolStorage": torch.bool, "ByteStorage": torch.uint8,
       "CharStorage": torch.int8, "ShortStorage": torch.int16, "IntStorage": torch.int32,
       "LongStorage": torch.int64}


class _StorageType:
    def __init__(self, name):
        self.name = name


def _rebuild_stub(storage, offset, size, stride, *args):
    return {"storage": storage, "offset": offset, "size": tuple(size), "stride": tuple(stride)}


class _IndexUnpickler(pickle.Unpickler):
    """Reads the tensor index (data.pkl) of a torch zip checkpoint. Only the handful of
    globals a state dict uses are resolved, and to local stubs; anything else raises,
    so no code from the file can run."""

    def find_class(self, module, name):
        if (module, name) == ("collections", "OrderedDict"):
            return collections.OrderedDict
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return _rebuild_stub
        if (module, name) in (("torch._utils", "_rebuild_parameter"),
                              ("torch._utils", "_rebuild_parameter_with_state")):
            return lambda data, *a: data
        if (module, name) == ("torch._tensor", "_rebuild_from_type_v2"):
            # wrapper for Parameter/Tensor subclasses: (func, new_type, args, state)
            return lambda func, new_type, args, state: func(*args)
        if (module, name) in (("torch", "Tensor"), ("torch.nn.parameter", "Parameter")):
            return _StorageType(name)  # inert marker, only passed as new_type above
        if (module, name) == ("torch", "Size"):
            return tuple
        if module == "torch" and name in _DT:
            return _StorageType(name)
        raise pickle.UnpicklingError(f"blocked global {module}.{name}")

    def persistent_load(self, pid):
        _, stype, key, _, numel = pid
        return {"dtype": _DT[stype.name], "key": key, "numel": numel}


class _RangeFile(io.RawIOBase):
    def __init__(self, url, size):
        self.url, self.size, self.pos = url, size, 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        b[:n] = _get(self.url, self.pos, self.pos + n - 1)
        self.pos += n
        return n


class RemoteTorchZip:
    """A torch zip checkpoint (.bin) read with HTTP range requests: central directory and
    data.pkl first, then only the storages of the tensors we ask for."""

    def __init__(self, repo, sha, fname, size):
        self.url = f"https://huggingface.co/{repo}/resolve/{sha}/{fname}"
        zf = zipfile.ZipFile(io.BufferedReader(_RangeFile(self.url, size), buffer_size=1 << 16))
        self.members = {i.filename: i for i in zf.infolist()}
        pkl = next(n for n in self.members if n.endswith("data.pkl"))
        self.prefix = pkl[: -len("data.pkl")]
        self.index = _IndexUnpickler(io.BytesIO(zf.read(pkl))).load()

    def keys(self):
        return list(self.index)

    def get(self, key):
        t = self.index[key]
        info = self.members[f"{self.prefix}data/{t['storage']['key']}"]
        if info.compress_type != zipfile.ZIP_STORED:
            raise IOError("compressed member")
        h = _get(self.url, info.header_offset, info.header_offset + 29)
        n, m = struct.unpack("<HH", h[26:30])
        a = info.header_offset + 30 + n + m
        # Fetch only the span this tensor occupies: some checkpoints (e.g. Baichuan-7B) keep
        # every tensor as a view into one shared multi-GB storage.
        dtype = t["storage"]["dtype"]
        es = torch.empty((), dtype=dtype).element_size()
        last = t["offset"] + sum((s - 1) * st for s, st in zip(t["size"], t["stride"]) if s > 0)
        lo, hi = t["offset"] * es, (last + 1) * es - 1
        raw = bytearray(_get(self.url, a + lo, a + hi))
        flat = torch.frombuffer(raw, dtype=dtype)
        return torch.as_strided(flat, t["size"], t["stride"], 0).clone()


def is_zip(repo, sha, fname):
    return _get(f"https://huggingface.co/{repo}/resolve/{sha}/{fname}", 0, 3) == b"PK\x03\x04"


# ----------------------------------------------------------------- extraction
def _products(get, keys, fam, L, d_hint=None):
    """Per-layer products, fetched and multiplied a few layers at a time (low peak memory)."""
    def job(i):
        w_in = get(_layer_key(keys, i, fam["w_in"])).to(DEVICE, torch.float32)
        w_out = get(_layer_key(keys, i, fam["w_out"])).to(DEVICE, torch.float32)
        M = w_out @ w_in
        M = M.to(torch.float16) if M.shape[0] > 1024 else M
        g = get(_layer_key(keys, i, fam["gamma"])).to(torch.float32)
        return M.cpu().numpy(), g.numpy(), int(w_in.shape[0])
    with ThreadPoolExecutor(WORKERS) as ex:
        res = list(ex.map(job, range(L)))
    return [r[0] for r in res], [r[1] for r in res], res[0][2]


CACHE_FILES = ("meta.json", "products.npy", "gammas.npy", "embed.npy", "vocab.json")


def fetch(tag, force=False):
    out = CACHE / tag
    if not force and all((out / f).exists() for f in CACHE_FILES):
        return out
    info = INV[tag]
    repo, sha = info["repo"], info["sha"]
    dl = DL / tag
    if dl.exists():
        shutil.rmtree(dl)
    dl.mkdir(parents=True)
    t0 = time.time()
    st = sorted(f for f in info["weights"] if f.endswith(".safetensors"))
    bins = sorted(f for f in info["weights"] if f.endswith(".bin"))
    try:
        remote = None
        if st:
            remote = [RemoteSafetensors(repo, sha, f) for f in st]
            fmt = "safetensors (range requests)"
        elif all(is_zip(repo, sha, f) for f in bins):
            remote = [RemoteTorchZip(repo, sha, f, info["weights"][f]) for f in bins]
            fmt = ".bin zip (range requests)"
        if remote is not None:
            where = {k: f for f in remote for k in f.keys()}
            keys = list(where)
            fam = _family_keys(keys)
            L = _n_layers(keys, fam)

            def get(k):
                return where[k].get(k)
        else:
            tensors = {}
            for f in bins:
                p = hf_hub_download(repo, f, revision=sha, local_dir=dl)
                try:
                    sd = torch.load(p, map_location="cpu", weights_only=True, mmap=True)
                except RuntimeError:
                    sd = torch.load(p, map_location="cpu", weights_only=True)
                for k, v in sd.items():
                    if k.endswith(("mlp.up_proj.weight", "mlp.down_proj.weight",
                                   "post_attention_layernorm.weight", "embed_tokens.weight",
                                   "embed_in.weight", "dense_h_to_4h.weight", "dense_4h_to_h.weight")):
                        tensors[k] = v.clone()
                del sd
                Path(p).unlink()
            keys = list(tensors)
            fam = _family_keys(keys)
            L = _n_layers(keys, fam)
            get = tensors.__getitem__
            fmt = ".bin (full download)"
        embed = get(_embed_key(keys, fam["embed"])).to(torch.float16).numpy()
        Ms, gammas, ff = _products(get, keys, fam, L)
        vocab, vsrc = vocab_of(repo, sha, info["tokenizer"], dl)
    finally:
        shutil.rmtree(dl, ignore_errors=True)
    d = Ms[0].shape[0]
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "products.npy", np.stack(Ms).astype(np.float32 if d <= 1024 else np.float16))
    np.save(out / "gammas.npy", np.stack(gammas).astype(np.float32))
    np.save(out / "embed.npy", embed)
    (out / "vocab.json").write_text(json.dumps(vocab))
    meta = {"tag": tag, "repo": repo, "sha": sha, "role": info["role"], "ref": info["ref"],
            "norm": fam["norm"], "L": L, "d": d, "ff": ff,
            "vocab_rows": int(embed.shape[0]), "vocab_source": vsrc, "format": fmt,
            "seconds": round(time.time() - t0, 1)}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[fetch] {tag:26s} L={L} d={d} V={embed.shape[0]} {fmt} {meta['seconds']}s", flush=True)
    return out


def load(tag):
    p = CACHE / tag
    meta = json.loads((p / "meta.json").read_text())
    return {"meta": meta, "Ms": np.load(p / "products.npy"), "gammas": np.load(p / "gammas.npy"),
            "embed": np.load(p / "embed.npy"), "vocab": json.loads((p / "vocab.json").read_text())}


def drop(tag):
    shutil.rmtree(CACHE / tag, ignore_errors=True)


if __name__ == "__main__":
    tags = sys.argv[1:]
    if tags == ["pythia"]:
        tags = [t for t, *_ in PYTHIA]
    for t in tags:
        try:
            fetch(t)
        except Exception as e:
            print(f"[fetch] {t} FAILED: {e!r}", flush=True)
