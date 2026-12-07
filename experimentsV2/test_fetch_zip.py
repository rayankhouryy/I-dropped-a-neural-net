"""Check that reading a .bin checkpoint over range requests (RemoteTorchZip) gives exactly
the tensors that the full download + torch.load(weights_only=True) gave.
Uses a Pythia model already cached from a full download.
Usage: python3 -I experimentsV2/test_fetch_zip.py [TAG]"""
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fetch_weights as fw  # noqa: E402

tag = sys.argv[1] if len(sys.argv) > 1 else "pythia-160m-seed4"
old = fw.load(tag)
assert "full download" in old["meta"]["format"], old["meta"]["format"]
with tempfile.TemporaryDirectory() as tmp:
    fw.CACHE = Path(tmp)
    fw.fetch(tag)
    new = fw.load(tag)
print("format:", new["meta"]["format"])
ok = True
for k in ("Ms", "gammas", "embed"):
    same = np.array_equal(old[k], new[k])
    ok &= same
    print(f"{k:7s} identical: {same}  max|diff| = {np.abs(old[k].astype(np.float64) - new[k]).max():.1e}")
print("vocab identical:", old["vocab"] == new["vocab"])
sys.exit(0 if ok else 1)
