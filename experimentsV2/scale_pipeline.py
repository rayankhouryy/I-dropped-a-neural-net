"""Scale the site's model set past the size of the local disk, with S3 as the store of record for
the branch-product cache (~/lineage_v2_cache). The disk only ever holds the resident set (the
null pool and the small Pythia models) plus at most two chunks of other models.

Commands
  status                         local cache, S3 cache, disk free, pending pairs
  push   [TAG ... | --all]       upload local cache dirs to S3; SHA256SUMS is written last, so its
                                 presence marks a complete copy. Skips tags already identical.
  verify [TAG ... | --all]       check S3 copies against the local files (sizes and SHA-256)
  evict  [TAG ... | --non-resident] --yes
                                 delete local cache dirs, only those whose S3 copy verifies
  pull   TAG ...                 download from S3 into the local cache and check SHA-256
  add    [TAG ... | --new] [--keep]
                                 per model: fetch -> export site fingerprint -> push -> evict
  score  [--chunk-gb N] [--max-pairs N] [--dry-run]
                                 score every same-architecture pair not yet scored, chunk by
                                 chunk, appending one JSON line per pair to results/site_pairs_v2.jsonl
                                 (resumable: pairs already in the file or in site_all_pairs.json are skipped)
  review                         pairs where CRS and Hugging Face's declared bases disagree,
                                 -> results/review_v2.json (nothing goes on the site from this list)
  finalize                       results/site_all_pairs.json := previous edges + the JSONL edges
                                 (previous file kept as site_all_pairs.prev.json), for
                                 `site_all_pairs.py merge SITE_DATA`

Safety: never deletes anything in S3; evict deletes a local copy only after the S3 copy verifies
byte for byte (size + SHA-256) and only with --yes. Uploads are server-side encrypted, no ACLs.

Env: LINEAGE_CACHE (default ~/lineage_v2_cache); CRS_RESULTS (default experimentsV2/results)
     CRS_STORE_DIR  use a local directory instead of S3 (tests only)
     CRS_S3   s3://bucket/prefix (default s3://sagemaker-<region>-<account>/crs-lineage/cache)
Usage: python3 -I experimentsV2/scale_pipeline.py COMMAND ...
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
# GPU memory: an 8 GB byte budget for cached signatures (with ~7.5 GB of pinned pool products and
# the gram temporaries this peaks near 19 GB on a 22 GB L4), and an allocator that does not fragment.
os.environ.setdefault("SITE_PHI_GB", "8")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
CACHE = Path(os.environ.get("LINEAGE_CACHE", Path.home() / "lineage_v2_cache"))
INV = json.loads((HERE / "results" / "inventory.json").read_text())
RESULTS = Path(os.environ.get("CRS_RESULTS", HERE / "results"))
OLD = RESULTS / "site_all_pairs.json"
JSONL = RESULTS / "site_pairs_v2.jsonl"
FILES = ("meta.json", "products.npy", "gammas.npy", "embed.npy", "vocab.json")
GB = 1e9


# ----------------------------------------------------------------- S3 store
class Store:
    def __init__(self):
        import boto3
        from boto3.s3.transfer import TransferConfig
        self.sess = boto3.session.Session()
        self.s3 = self.sess.client("s3")
        url = os.environ.get("CRS_S3")
        if url:
            b, _, p = url.removeprefix("s3://").partition("/")
        else:
            acct = self.sess.client("sts").get_caller_identity()["Account"]
            b, p = f"sagemaker-{self.sess.region_name}-{acct}", "crs-lineage/cache"
        self.bucket, self.prefix = b, p.rstrip("/")
        self.xfer = TransferConfig(multipart_threshold=64 << 20, multipart_chunksize=64 << 20, max_concurrency=16)

    def key(self, tag, rel):
        return f"{self.prefix}/{tag}/{rel}"

    def manifest(self, tag):
        """{relpath: (sha256, size)} from S3, or None if the copy is not complete."""
        from botocore.exceptions import ClientError
        try:
            body = self.s3.get_object(Bucket=self.bucket, Key=self.key(tag, "SHA256SUMS"))["Body"].read().decode()
        except ClientError:
            return None
        out = {}
        for line in body.splitlines():
            h, size, rel = line.split("  ", 2)
            out[rel] = (h, int(size))
        return out

    def tags(self):
        pag = self.s3.get_paginator("list_objects_v2")
        out = set()
        for page in pag.paginate(Bucket=self.bucket, Prefix=self.prefix + "/"):
            for o in page.get("Contents", []):
                rel = o["Key"][len(self.prefix) + 1:]
                if rel.endswith("/SHA256SUMS"):
                    out.add(rel.split("/")[0])
        return out

    def meta(self, tag):
        return json.loads(self.s3.get_object(Bucket=self.bucket, Key=self.key(tag, "meta.json"))["Body"].read())

    def upload(self, tag, local: dict):
        for rel in local:
            self.s3.upload_file(str(CACHE / tag / rel), self.bucket, self.key(tag, rel), Config=self.xfer,
                                ExtraArgs={"ServerSideEncryption": "AES256", "ChecksumAlgorithm": "SHA256"})
        body = "".join(f"{h}  {size}  {rel}\n" for rel, (h, size) in sorted(local.items()))
        self.s3.put_object(Bucket=self.bucket, Key=self.key(tag, "SHA256SUMS"), Body=body.encode(),
                           ServerSideEncryption="AES256")

    def remote_size(self, tag, rel):
        return self.s3.head_object(Bucket=self.bucket, Key=self.key(tag, rel))["ContentLength"]

    def download(self, tag):
        man = self.manifest(tag)
        if man is None:
            raise RuntimeError(f"{tag}: no complete copy in S3")
        tmp = CACHE / f".{tag}.partial"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        for rel, (h, size) in man.items():
            dst = tmp / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            self.s3.download_file(self.bucket, self.key(tag, rel), str(dst), Config=self.xfer)
            if dst.stat().st_size != size or sha256(dst) != h:
                shutil.rmtree(tmp, ignore_errors=True)
                raise RuntimeError(f"{tag}/{rel}: checksum mismatch after download")
        shutil.rmtree(CACHE / tag, ignore_errors=True)
        tmp.rename(CACHE / tag)


class DirStore(Store):
    """Same interface on a local directory (CRS_STORE_DIR), for testing without AWS."""
    def __init__(self, root):
        self.root = Path(root)
        self.bucket, self.prefix = "local", str(self.root)

    def manifest(self, tag):
        p = self.root / tag / "SHA256SUMS"
        if not p.exists():
            return None
        return {rel: (h, int(size)) for h, size, rel in (l.split("  ", 2) for l in p.read_text().splitlines())}

    def tags(self):
        return {p.parent.name for p in self.root.glob("*/SHA256SUMS")} if self.root.exists() else set()

    def meta(self, tag):
        return json.loads((self.root / tag / "meta.json").read_text())

    def remote_size(self, tag, rel):
        return (self.root / tag / rel).stat().st_size

    def upload(self, tag, local: dict):
        for rel in local:
            dst = self.root / tag / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(CACHE / tag / rel, dst)
        (self.root / tag / "SHA256SUMS").write_text("".join(f"{h}  {size}  {rel}\n" for rel, (h, size) in sorted(local.items())))

    def download(self, tag):
        man = self.manifest(tag)
        tmp = CACHE / f".{tag}.partial"
        shutil.rmtree(tmp, ignore_errors=True)
        for rel, (h, size) in man.items():
            dst = tmp / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(self.root / tag / rel, dst)
            if dst.stat().st_size != size or sha256(dst) != h:
                raise RuntimeError(f"{tag}/{rel}: checksum mismatch")
        shutil.rmtree(CACHE / tag, ignore_errors=True)
        tmp.rename(CACHE / tag)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def local_files(tag) -> dict:
    d = CACHE / tag
    return {str(f.relative_to(d)): (sha256(f), f.stat().st_size) for f in sorted(d.rglob("*")) if f.is_file()}


def is_local(tag):
    return all((CACHE / tag / f).exists() for f in FILES)


def free_gb():
    CACHE.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(CACHE).free / GB


def resident(tags_norm: dict) -> set:
    """Always-local models: the rms null pool and every Pythia-class model (small). CRS_RESIDENT_TAGS
    (comma-separated) overrides this, for tests."""
    if os.environ.get("CRS_RESIDENT_TAGS"):
        keep = set(os.environ["CRS_RESIDENT_TAGS"].split(","))
        return {t for t in tags_norm if t in keep}
    import site_all_pairs as sap
    return {t for t in tags_norm if t in sap.POOL["rms"] or tags_norm[t] == "ln"}


# ----------------------------------------------------------------- commands
def cmd_push(st, tags):
    for t in tags:
        if not is_local(t):
            print(f"[push] {t}: not in local cache, skipped")
            continue
        loc = local_files(t)
        if st.manifest(t) == loc:
            print(f"[push] {t}: already in S3, identical")
            continue
        t0 = time.time()
        st.upload(t, loc)
        n = sum(s for _, s in loc.values())
        print(f"[push] {t}: {n / GB:.2f} GB in {time.time() - t0:.0f}s", flush=True)


def verified(st, t) -> bool:
    man = st.manifest(t)
    if man is None or not is_local(t):
        return False
    if man != local_files(t):
        return False
    for rel, (_, size) in man.items():
        if st.remote_size(t, rel) != size:
            return False
    return True


def cmd_verify(st, tags):
    bad = [t for t in tags if not verified(st, t)]
    for t in tags:
        print(f"[verify] {t}: {'ok' if t not in bad else 'NOT VERIFIED'}")
    return not bad


def evict(st, t, force_ok=False):
    if not (force_ok or verified(st, t)):
        print(f"[evict] {t}: S3 copy does not verify, kept")
        return False
    try:
        import site_all_pairs as sap
        sap.forget(t)
    except Exception:
        pass
    gc.collect()
    shutil.rmtree(CACHE / t)
    print(f"[evict] {t}: local copy removed (kept in S3)", flush=True)
    return True


def cmd_add(st, tags, keep):
    for t in tags:
        if t in st.tags():
            print(f"[add] {t}: already in S3")
            continue
        if free_gb() < 10:
            sys.exit(f"[add] only {free_gb():.1f} GB free; evict something first")
        import fetch_weights
        try:
            fetch_weights.fetch(t)
        except Exception as e:
            print(f"[add] {t}: fetch FAILED {e!r}", flush=True)
            continue
        r = subprocess.run([sys.executable, "-I", str(HERE / "export_site_fingerprints.py"), t])
        if r.returncode:
            print(f"[add] {t}: fingerprint export FAILED (cache kept locally)", flush=True)
            continue
        cmd_push(st, [t])
        if not keep and not verified(st, t):
            print(f"[add] {t}: S3 copy does not verify; local copy kept", flush=True)
        elif not keep:
            meta = json.loads((CACHE / t / "meta.json").read_text())
            if not resident({t: meta["norm"]}):
                evict(st, t, force_ok=True)


def universe(st):
    """{tag: meta} for every inventory tag with a complete copy locally or in S3."""
    remote = st.tags()
    out = {}
    for t in INV:
        if is_local(t):
            out[t] = json.loads((CACHE / t / "meta.json").read_text())
        elif t in remote:
            out[t] = st.meta(t)
            out[t]["_remote_only"] = True
    return out


def size_gb(st, t):
    if is_local(t):
        return sum(f.stat().st_size for f in (CACHE / t).rglob("*") if f.is_file()) / GB
    return sum(s for _, s in (st.manifest(t) or {}).values()) / GB


def done_pairs():
    done = set()
    if OLD.exists():
        done |= {tuple(sorted((e["a"], e["b"]))) for e in json.loads(OLD.read_text())["edges"]}
    if JSONL.exists():
        for line in JSONL.read_text().splitlines():
            if line.strip():
                e = json.loads(line)
                done.add(tuple(sorted((e["a"], e["b"]))))
    return done


def plan(st, chunk_gb):
    U = universe(st)
    norm = {t: m["norm"] for t, m in U.items()}
    done = done_pairs()
    tags = sorted(U)
    pending = [(a, b) for i, a in enumerate(tags) for b in tags[i + 1:] if norm[a] == norm[b] and (a, b) not in done]
    R = resident(norm)
    involved = sorted({t for p in pending for t in p} - R)
    n_pend = {t: 0 for t in involved}
    for a, b in pending:
        for t in (a, b):
            if t in n_pend:
                n_pend[t] += 1
    sizes = {t: size_gb(st, t) for t in involved}
    # Chunks: models with many pending pairs (the new ones) first, so chunk i is mostly paired with
    # chunks after it and old-only chunk pairs (nothing pending) are never loaded together.
    order = sorted(involved, key=lambda t: (-n_pend[t], t))
    chunks, cur, cur_gb = [], [], 0.0
    for t in order:
        if cur and cur_gb + sizes[t] > chunk_gb:
            chunks.append(cur)
            cur, cur_gb = [], 0.0
        cur.append(t)
        cur_gb += sizes[t]
    if cur:
        chunks.append(cur)
    return U, norm, R, pending, chunks, sizes


def cmd_status(st, chunk_gb):
    U, norm, R, pending, chunks, sizes = plan(st, chunk_gb)
    loc = [t for t in U if is_local(t)]
    print(f"[status] disk free {free_gb():.1f} GB; cache local {len(loc)} models, S3 {len(st.tags())} models; "
          f"inventory {len(INV)} tags, {len(INV) - len(U)} not fetched yet")
    print(f"[status] resident (always local): {len(R)} models, {sum(size_gb(st, t) for t in R):.1f} GB")
    print(f"[status] pending pairs: {len(pending)}; chunks of <= {chunk_gb} GB: {[round(sum(sizes[t] for t in c), 1) for c in chunks]}")
    missing = [t for t in INV if t not in U]
    if missing:
        print(f"[status] not fetched: {' '.join(missing)}")


def ensure_local(st, tags):
    for t in tags:
        if not is_local(t):
            t0 = time.time()
            st.download(t)
            print(f"[pull] {t}: {size_gb(st, t):.2f} GB in {time.time() - t0:.0f}s", flush=True)


def cmd_score(st, chunk_gb, max_pairs, dry):
    U, norm, R, pending, chunks, sizes = plan(st, chunk_gb)
    pend = set(pending)
    cidx = {t: i for i, c in enumerate(chunks) for t in c}
    # Which chunk pairs have work, in schedule order: (i, i) with residents, then (i, j > i).
    work = {}
    for a, b in pending:
        ia, ib = cidx.get(a), cidx.get(b)
        if ia is None and ib is None:
            k = ("R",)
        elif ia is None or ib is None or ia == ib:
            k = (ia if ia is not None else ib,) * 2
        else:
            k = (min(ia, ib), max(ia, ib))
        work.setdefault(k, []).append((a, b))
    loads = len({k[0] for k in work if k != ("R",)}) + sum(1 for k in work if k != ("R",) and k[0] != k[1])
    print(f"[score] {len(pending)} pending pairs; {len(chunks)} chunks; about {loads} chunk loads from S3")
    for k in sorted(work, key=lambda k: (k != ("R",), k)):
        print(f"         {('residents' if k == ('R',) else 'chunk %d x chunk %d' % k):22s} {len(work[k])} pairs")
    if dry or not pending:
        return
    need_gb = max((sum(sizes[t] for t in set(chunks[i]) | set(chunks[j])) for i, j in
                   [k for k in work if k != ("R",)]), default=0)
    # A stopped run can leave a chunk on disk: evict every non-resident local copy that the first
    # chunk with work does not need (each verified in S3 first), so the two-chunk budget holds.
    first = next((chunks[k[0]] for k in sorted(work, key=lambda k: (k != ("R",), k)) if k != ("R",)), [])
    for t in sorted(U):
        if t not in R and t not in first and is_local(t):
            evict(st, t)
    ensure_local(st, sorted(R))
    if need_gb > free_gb() - 3:
        sys.exit(f"[score] need {need_gb:.1f} GB for two chunks, {free_gb():.1f} GB free: lower --chunk-gb")

    import torch
    import site_all_pairs as sap
    for p in sap.POOL["rms"]:
        if p in U:
            sap.pin_raw(p)
    if torch.cuda.is_available():
        print(f"[score] pool products pinned on GPU: {torch.cuda.memory_allocated() / GB:.1f} GB", flush=True)

    def gpu_peak():
        return f"{torch.cuda.max_memory_allocated() / GB:.1f}G" if torch.cuda.is_available() else "-"

    t0, n_done, per = time.time(), 0, {}
    out = open(JSONL, "a")

    def run(pairs):
        nonlocal n_done
        # Same A first, then partner shape: keeps A's signature and the memoised nulls hot.
        pairs = sorted(pairs, key=lambda p: (p[0], U[p[1]]["d"], U[p[1]]["L"], p[1]))
        for a, b in pairs:
            if max_pairs and n_done >= max_pairs:
                return False
            A, B = sap.model(a), sap.model(b)
            pool = [sap.model(p) for p in sap.POOL[A.norm] if p in U and p not in (a, b)]
            t1 = time.time()
            e = sap.score_edge(A, B, pool)
            dt = time.time() - t1
            e["built"] = time.strftime("%Y-%m-%d")
            out.write(json.dumps(e) + "\n")
            out.flush()
            n_done += 1
            per.setdefault(e["map"].split(" ")[0], []).append(dt)
            print(f"[{n_done}/{len(pending)}] {a:26s} {b:26s} {e['score']:+.4f} tau {e['null_max']}  {e['verdict']}  "
                  f"{e['map']}  {dt:.1f}s  total {time.time() - t0:.0f}s  gpu-peak {gpu_peak()}", flush=True)
        return True

    def drop(tags):
        for t in tags:
            if t not in R and is_local(t):
                evict(st, t)

    ok = run(work.get(("R",), []))
    for i, ci in enumerate(chunks):
        if not ok:
            break
        if not any(k[0] == i for k in work if k != ("R",)):
            continue
        ensure_local(st, ci)
        ok = run(work.get((i, i), []))
        for j in range(i + 1, len(chunks)):
            if not ok or (i, j) not in work:
                continue
            ensure_local(st, chunks[j])
            ok = run(work[(i, j)])
            drop(chunks[j])
        drop(ci)
    out.close()
    el = time.time() - t0
    print(f"[score] {n_done} pairs in {el:.0f}s")
    for k, v in per.items():
        print(f"         {k:10s} {len(v)} pairs, mean {sum(v) / len(v):.1f}s")
    if max_pairs and n_done:
        left = len(pending) - n_done
        mean = el / n_done
        print(f"[score] calibration: {mean:.1f}s per pair overall -> about {left * mean / 3600:.1f} h for the remaining {left} "
              f"(the first pairs pay for one-off null computations, so this is an upper estimate)")


def ancestors(t):
    out, seen = [], set()
    while t in INV and INV[t].get("ref") and INV[t]["ref"] not in seen:
        t = INV[t]["ref"]
        seen.add(t)
        out.append(t)
    return out


def cmd_review():
    import site_all_pairs as sap
    edges = json.loads(OLD.read_text())["edges"] if OLD.exists() else []
    if JSONL.exists():
        edges += [json.loads(l) for l in JSONL.read_text().splitlines() if l.strip()]
    rows = []
    for e in edges:
        v = sap.site_verdict(e)
        a, b = e["a"], e["b"]
        aa, ab = ancestors(a), ancestors(b)
        declared = b in aa or a in ab or bool(set(aa + [a]) & set(ab + [b]))
        if v in ("related", "inconclusive") and not declared:
            kind = "CRS related, nothing declared on Hugging Face"
        elif v == "unrelated" and declared:
            kind = "declared on Hugging Face, CRS not related"
        else:
            continue
        rows.append({"kind": kind, "a": a, "b": b, "score": e["score"], "tau": e["null_max"], "verdict": v,
                     "map": e["map"], "repo_a": INV.get(a, {}).get("repo"), "repo_b": INV.get(b, {}).get("repo")})
    rows.sort(key=lambda r: (r["kind"], -r["score"]))
    (RESULTS / "review_v2.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        print(f"{r['kind']:48s} {r['a']:26s} {r['b']:26s} {r['score']:+.4f} tau {r['tau']} {r['verdict']}")
    print(f"[review] {len(rows)} pairs -> {RESULTS / 'review_v2.json'}")


def cmd_finalize():
    old = json.loads(OLD.read_text()) if OLD.exists() else {"edges": []}
    new = [json.loads(l) for l in JSONL.read_text().splitlines() if l.strip()] if JSONL.exists() else []
    have = {tuple(sorted((e["a"], e["b"]))) for e in old["edges"]}
    add = [e for e in new if tuple(sorted((e["a"], e["b"]))) not in have]
    if OLD.exists():
        shutil.copy2(OLD, RESULTS / "site_all_pairs.prev.json")
    OLD.write_text(json.dumps({"built": time.strftime("%Y-%m-%d"), "edges": old["edges"] + add}, indent=0))
    print(f"[finalize] {len(old['edges'])} previous + {len(add)} new edges -> {OLD}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["status", "push", "verify", "evict", "pull", "add", "score", "review", "finalize"])
    ap.add_argument("tags", nargs="*")
    ap.add_argument("--all", action="store_true", help="push/verify: every local tag")
    ap.add_argument("--new", action="store_true", help="add: every inventory tag not yet in S3")
    ap.add_argument("--non-resident", action="store_true", help="evict: every local tag outside the resident set")
    ap.add_argument("--yes", action="store_true", help="evict: actually delete")
    ap.add_argument("--keep", action="store_true", help="add: keep the local copy")
    ap.add_argument("--chunk-gb", type=float, default=15.0)
    ap.add_argument("--max-pairs", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.command in ("review", "finalize"):
        return cmd_review() if a.command == "review" else cmd_finalize()
    st = DirStore(os.environ["CRS_STORE_DIR"]) if os.environ.get("CRS_STORE_DIR") else Store()
    print(f"[s3] s3://{st.bucket}/{st.prefix}/")
    local = sorted(t for t in (p.name for p in CACHE.iterdir()) if is_local(t)) if CACHE.exists() else []
    if a.command == "status":
        cmd_status(st, a.chunk_gb)
    elif a.command == "push":
        cmd_push(st, local if a.all else a.tags)
    elif a.command == "verify":
        sys.exit(0 if cmd_verify(st, local if a.all else a.tags) else 1)
    elif a.command == "evict":
        if a.non_resident:
            norm = {t: json.loads((CACHE / t / "meta.json").read_text())["norm"] for t in local}
            tags = [t for t in local if t not in resident(norm)]
        else:
            tags = a.tags
        if not a.yes:
            print(f"[evict] would remove {len(tags)} local copies (after verifying each in S3): {' '.join(tags)}\n"
                  f"        re-run with --yes to do it")
            return
        for t in tags:
            evict(st, t)
        print(f"[evict] disk free now {free_gb():.1f} GB")
    elif a.command == "pull":
        ensure_local(st, a.tags)
    elif a.command == "add":
        tags = [t for t in INV if t not in st.tags() and not is_local(t)] if a.new else a.tags
        cmd_add(st, tags, a.keep)
    elif a.command == "score":
        cmd_score(st, a.chunk_gb, a.max_pairs, a.dry_run)


if __name__ == "__main__":
    main()
