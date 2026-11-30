"""Train the NN cold-tail corrector on the emulator's reconstruction residuals.

Data: fields_{sc}.npz (member-mean reconstructed fields, from reconstruct.py)
      minus the real fields (cache/{sc}_{v}.npy) on hist + ssp126 + ssp585.
Samples: only days cold relative to the training seasonal climatology
      (x < mu0 - 1*sd0 in any of the 3 temperature vars), which is exactly
      where the corrector will be applied at inference.
Model: MLP 11->256x3->3 (nn_corrector.Net), MSE loss, Adam + cosine decay.
Saves corrector_net.pt (net + feature z-score stats) and mu0.npz
(365, C, 3) seasonal mean/std used by the inference hook.
"""
import os, sys, time
import numpy as np
import torch
import torch.nn as nn

ROOT = "/workspace/groups/grp15/nb-research/analog_out/climx_source"
os.environ["CLIMX_ROOT"] = ROOT
os.environ["CLIMX_LITE"] = "/workspace/groups/grp15/climx-emulator/data/lite"
sys.path.insert(0, ROOT + "/v3")
sys.path.insert(0, ROOT)
import emu  # noqa: E402
from nn_corrector import Net, make_features, T3, NFEAT  # noqa: E402

SCEN = ["hist", "ssp126", "ssp585"]
N_PER_YEAR = 60000
EPOCHS = 12
BATCH = 16384
DEV = "cuda"

C = len(emu.LAND)
LAT = np.linspace(-90, 90, 192)[emu.LAND // 288] / 90.0
LON = np.linspace(0, 358.75, 288)[emu.LAND % 288] / 180.0 - 1.0

# seasonal climatology from the training cland monthly stats (averaged over years)
MONTH = np.repeat(np.arange(12), [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
mstats = {}
for v, k in zip(T3, range(3)):
    m = np.concatenate([np.load(f"{ROOT}/cland/{s}_{v}_stats.npz")["mean"] for s in SCEN])
    s = np.concatenate([np.load(f"{ROOT}/cland/{s}_{v}_stats.npz")["std"] for s in SCEN])
    mstats[v] = (m.mean(0), s.mean(0))          # (12, C) each
MU0 = np.stack([emu.month_to_day(mstats[v][0]) for v in T3], -1)   # (365, C, 3)
SD0 = np.stack([emu.month_to_day(mstats[v][1]) for v in T3], -1)
np.savez(f"{ROOT}/mu0.npz", mean=MU0, std=SD0)

FC = emu.forc_components(["ssp126", "ssp585"])

# ---- build samples per scenario-year ---------------------------------------
Xs, Ys = [], []
for sc in SCEN:
    f = np.load(f"{ROOT}/fields/fields_{sc}.npz")
    ny = f["tas"].shape[0]
    Gt = emu.smooth_g(sc, 3.0)[:ny]
    aer = FC[sc][:, 1][:ny]
    for y in range(ny):
        x3 = np.stack([f[v][y] for v in T3], -1)                 # (365, C, 3)
        cold = ((x3 - MU0) / np.maximum(SD0, 1e-3) < -1.0).any(-1)  # (365, C)
        d, c = np.where(cold)
        if len(d) == 0:
            continue
        pick = np.random.default_rng(1000 + y).choice(len(d), size=min(N_PER_YEAR, len(d)), replace=False)
        d, c = d[pick], c[pick]
        xsel = x3[d, c]                                          # (M, 3)
        feat = make_features(xsel, d, LAT[c], LON[c], Gt[y], aer[y], None)
        real = np.stack([np.load(f"{ROOT}/cache/{sc}_{v}.npy", mmap_mode="r")[y * 365:(y + 1) * 365][:, emu.LAND][d, :][:, c] for v in T3], -1)
        # reconstructed values are K; real cache values are K for temps
        target = real - xsel                                     # (M, 3)
        Xs.append(feat.astype("f4"))
        Ys.append(target.astype("f4"))
        del x3, feat, real
    print(f"{sc} done ({len(Xs)} years)", flush=True)

X = np.concatenate(Xs)
Y = np.concatenate(Ys)
print("samples:", X.shape, Y.shape, flush=True)

fmean = X.mean(0, keepdims=True)
fstd = X.std(0, keepdims=True) + 1e-8
X = ((X - fmean) / fstd).astype("f4")

# ---- training --------------------------------------------------------------
net = Net().to(DEV)
opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS * ((len(X) + BATCH - 1) // BATCH))
lossf = nn.MSELoss()
t0 = time.time()
for ep in range(EPOCHS):
    perm = np.random.default_rng(ep).permutation(len(X))
    tot = 0.0
    for b0 in range(0, len(X), BATCH):
        i = perm[b0:b0 + BATCH]
        xb = torch.from_numpy(X[i]).to(DEV)
        yb = torch.from_numpy(Y[i]).to(DEV)
        out = net(xb)
        loss = lossf(out, yb)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        tot += loss.item() * len(i)
    rmse = np.sqrt(tot / len(X))
    print(f"epoch {ep}: train rmse {rmse:.4f} K  ({time.time() - t0:.0f}s)", flush=True)

torch.save({"net": net.state_dict(), "fmean": fmean[0], "fstd": fstd[0]}, f"{ROOT}/corrector_net.pt")
print("saved corrector_net.pt + mu0.npz", flush=True)
