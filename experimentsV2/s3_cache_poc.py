"""POC: can the CRS cache live in S3, so the 100 GB SageMaker volume only holds a working set?

What it does (nothing destructive):
  1. Disk: free space on $HOME and the size of every model in the local cache.
  2. AWS: caller identity, the account's default SageMaker bucket (sagemaker-<region>-<account>),
     and that bucket's Block Public Access and default encryption. It never creates a bucket and
     stops if public access is not fully blocked.
  3. Round trip: uploads the cache of a few models to s3://<bucket>/crs-lineage/cache/<tag>/
     (server-side encrypted, no ACLs), downloads them into a fresh temp directory, checks SHA-256,
     reports throughput, and removes only that temp directory. The uploaded copies stay in S3 as
     the start of the real cache. Nothing in S3 is ever deleted by this script.
  4. Hugging Face: reads 1 GB of a public safetensors shard with a range request (discarded) to
     measure fetch throughput.

Usage (on the SageMaker box, from the repo root):
  python3 -I experimentsV2/s3_cache_poc.py                       # default bucket, pythia-160m + llama2-7b
  python3 -I experimentsV2/s3_cache_poc.py --bucket NAME --tags pythia-160m llama2-7b
Env: LINEAGE_CACHE (default ~/lineage_v2_cache)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import boto3
from boto3.s3.transfer import TransferConfig
from botocore.exceptions import ClientError

CACHE = Path(os.environ.get("LINEAGE_CACHE", Path.home() / "lineage_v2_cache"))
PREFIX = "crs-lineage/cache"
XFER = TransferConfig(multipart_threshold=64 << 20, multipart_chunksize=64 << 20, max_concurrency=16)
HF_PROBE = "allenai/Olmo-3-1025-7B"


def gb(n: float) -> str:
    return f"{n / 1e9:.2f} GB"


def dir_size(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def disk_report() -> dict:
    du = shutil.disk_usage(Path.home())
    print(f"[disk] $HOME volume: total {gb(du.total)}, used {gb(du.used)}, free {gb(du.free)}")
    models = {}
    if CACHE.exists():
        for d in sorted(p for p in CACHE.iterdir() if p.is_dir()):
            models[d.name] = dir_size(d)
        print(f"[disk] cache {CACHE}: {len(models)} models, {gb(sum(models.values()))}")
        for tag, n in sorted(models.items(), key=lambda kv: -kv[1])[:8]:
            print(f"         {tag:34s} {gb(n)}")
    else:
        print(f"[disk] no cache at {CACHE}")
    return {"total": du.total, "used": du.used, "free": du.free, "cache_models": len(models), "cache_bytes": sum(models.values())}


def bucket_check(sess, bucket_arg):
    ident = sess.client("sts").get_caller_identity()
    region = sess.region_name or os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION")
    print(f"[aws] account {ident['Account']}, region {region}, caller {ident['Arn']}")
    bucket = bucket_arg or f"sagemaker-{region}-{ident['Account']}"
    s3 = sess.client("s3")
    try:
        s3.head_bucket(Bucket=bucket)
    except ClientError as e:
        sys.exit(f"[aws] bucket {bucket} not reachable ({e.response['Error'].get('Code')}). Not creating one; "
                 "pass --bucket with an existing private bucket you may write to.")
    # Block Public Access must be fully on, at bucket level or account level.
    blocked = None
    try:
        cfg = s3.get_public_access_block(Bucket=bucket)["PublicAccessBlockConfiguration"]
        blocked = all(cfg.values())
        print(f"[aws] bucket {bucket}: Block Public Access {cfg}")
    except ClientError as e:
        code = e.response["Error"].get("Code")
        print(f"[aws] bucket-level Block Public Access: {code}")
        if code == "NoSuchPublicAccessBlockConfiguration":
            try:
                acfg = sess.client("s3control").get_public_access_block(AccountId=ident["Account"])["PublicAccessBlockConfiguration"]
                blocked = all(acfg.values())
                print(f"[aws] account-level Block Public Access {acfg}")
            except ClientError as e2:
                print(f"[aws] account-level Block Public Access: {e2.response['Error'].get('Code')}")
    if blocked is not True:
        sys.exit("[aws] could not confirm that public access to the bucket is fully blocked; stopping before any upload.")
    try:
        enc = s3.get_bucket_encryption(Bucket=bucket)["ServerSideEncryptionConfiguration"]["Rules"]
        print(f"[aws] default encryption {[r['ApplyServerSideEncryptionByDefault']['SSEAlgorithm'] for r in enc]}")
    except ClientError as e:
        print(f"[aws] default encryption: {e.response['Error'].get('Code')} (uploads set AES256 explicitly)")
    return s3, bucket


def round_trip(s3, bucket, tags) -> list:
    out = []
    for tag in tags:
        src = CACHE / tag
        if not src.is_dir():
            print(f"[s3] skip {tag}: not in local cache")
            continue
        files = sorted(f for f in src.rglob("*") if f.is_file())
        size = sum(f.stat().st_size for f in files)
        t0 = time.time()
        for f in files:
            s3.upload_file(str(f), bucket, f"{PREFIX}/{tag}/{f.relative_to(src)}", Config=XFER,
                           ExtraArgs={"ServerSideEncryption": "AES256"})
        up = time.time() - t0
        tmp = Path(tempfile.mkdtemp(prefix=f"crs_poc_{tag}_"))
        try:
            t0 = time.time()
            for f in files:
                dst = tmp / f.relative_to(src)
                dst.parent.mkdir(parents=True, exist_ok=True)
                s3.download_file(bucket, f"{PREFIX}/{tag}/{f.relative_to(src)}", str(dst), Config=XFER)
            down = time.time() - t0
            ok = all(sha256(f) == sha256(tmp / f.relative_to(src)) for f in files)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        r = {"tag": tag, "bytes": size, "up_s": round(up, 1), "down_s": round(down, 1),
             "up_MBps": round(size / 1e6 / max(up, 1e-3)), "down_MBps": round(size / 1e6 / max(down, 1e-3)), "sha256_match": ok}
        print(f"[s3] {tag}: {gb(size)} up {r['up_s']}s ({r['up_MBps']} MB/s), down {r['down_s']}s ({r['down_MBps']} MB/s), checksums {'match' if ok else 'DIFFER'}")
        out.append(r)
    return out


def hf_probe() -> dict:
    ua = {"User-Agent": "crs-poc/0.1"}
    idx = json.load(urllib.request.urlopen(urllib.request.Request(
        f"https://huggingface.co/{HF_PROBE}/resolve/main/model.safetensors.index.json", headers=ua), timeout=60))
    shard = sorted(set(idx["weight_map"].values()))[0]
    want = 1 << 30
    req = urllib.request.Request(f"https://huggingface.co/{HF_PROBE}/resolve/main/{shard}", headers={**ua, "Range": f"bytes=0-{want - 1}"})
    t0, got = time.time(), 0
    with urllib.request.urlopen(req, timeout=120) as r:
        for b in iter(lambda: r.read(1 << 22), b""):
            got += len(b)
    dt = time.time() - t0
    print(f"[hf] {HF_PROBE}/{shard}: {gb(got)} in {dt:.1f}s ({got / 1e6 / dt:.0f} MB/s), single stream")
    return {"bytes": got, "s": round(dt, 1), "MBps": round(got / 1e6 / dt)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bucket")
    ap.add_argument("--tags", nargs="*", default=["pythia-160m", "llama2-7b"])
    ap.add_argument("--skip-hf", action="store_true")
    a = ap.parse_args()
    rep = {"disk": disk_report()}
    s3, bucket = bucket_check(boto3.session.Session(), a.bucket)
    rep["bucket"] = bucket
    rep["round_trip"] = round_trip(s3, bucket, a.tags)
    if not a.skip_hf:
        rep["hf"] = hf_probe()
    print("\nSUMMARY " + json.dumps(rep))


if __name__ == "__main__":
    main()
