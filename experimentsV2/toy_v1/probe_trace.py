"""Probe: which cheap toy setting gives trace concentration? (scratch)"""
import pickle, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "experiments" / "scripts"))
import lineage_detection as ldet
from lineage_phase1_mlp import Block
torch.set_num_threads(4)

def load_cifar(n=10000):
    d = pickle.load(open(Path(__file__).resolve().parent.parent.parent / "experiments" / "data/cifar-10-batches-py/data_batch_1", "rb"), encoding="bytes")
    X = torch.tensor(d[b"data"][:n], dtype=torch.float32) / 255.0
    X = (X - X.mean(0)) / (X.std(0) + 1e-6)
    return X, torch.tensor(d[b"labels"][:n])

class Net(nn.Module):
    def __init__(s, n_in, d, h, L, k):
        super().__init__(); s.emb = nn.Linear(n_in, d, bias=False)
        s.blocks = nn.ModuleList([Block(d, h) for _ in range(L)]); s.last = nn.Linear(d, k)
    def forward(s, u):
        x = s.emb(u)
        for b in s.blocks: x = b(x)
        return s.last(x)

def svals(m):
    W = [(b.inp.weight.detach().double().numpy(), b.out.weight.detach().double().numpy()) for b in m.blocks]
    L = len(W)
    ok = np.mean([ldet.diag_score(Wo @ Wi) for Wi, Wo in W])
    mis = np.mean([ldet.diag_score(W[(i + 1) % L][1] @ W[i][0]) for i in range(L)])
    S = np.array([[ldet.diag_score(W[j][1] @ W[i][0]) for j in range(L)] for i in range(L)])
    from scipy.optimize import linear_sum_assignment
    r, c = linear_sum_assignment(-S); acc = np.mean(c == np.arange(L))
    return ok, mis, acc

X, y = load_cifar()
for d, h, L, ep, lr in [(32, 64, 12, 30, 1e-3), (32, 128, 12, 60, 1e-3)]:
    torch.manual_seed(0); m = Net(X.shape[1], d, h, L, 10)
    s0 = svals(m)
    opt = torch.optim.Adam(m.parameters(), lr=lr); t = time.time()
    for e in range(ep):
        perm = torch.randperm(len(X))
        for i in range(0, len(X), 256):
            idx = perm[i:i+256]; loss = F.cross_entropy(m(X[idx]), y[idx])
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if e + 1 in (10, ep // 2, ep):
            ok, mis, acc = svals(m)
            print(f"d={d} h={h} L={L} ep={e+1}: s trained {ok:.2f} | mispaired {mis:.2f} | pair acc {acc:.2f} | loss {loss.item():.2f} | init s {s0[0]:.2f} ({time.time()-t:.0f}s)", flush=True)
