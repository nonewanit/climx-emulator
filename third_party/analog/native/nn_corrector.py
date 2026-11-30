"""NN cold-tail field corrector for the analog emulator (our add-on).

Model: small MLP 11 -> 256 x3 -> 3 (SiLU). Inputs (per sample):
  sin/cos(doy), sin/cos(2*doy), lat_norm, lon_norm, Gt_norm, aer_norm,
  x_tas, x_tasmax, x_tasmin   (reconstructed field values, z-scored)
Outputs: delta for (tas, tasmax, tasmin) in K.

Applied only where the reconstructed day is cold relative to the fixed
training-seasonal climatology (x < mu0 - 1*sd0 in any of the 3 vars),
preserving the v9 pipeline everywhere else (TXx/WSDI/precip untouched).

Shared by train_corrector.py and validate_corrected.py.
"""
import numpy as np
import torch
import torch.nn as nn

DEV = "cuda"
NFEAT = 11
T3 = ["tas", "tasmax", "tasmin"]


class Net(nn.Module):
    def __init__(self, hid=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(NFEAT, hid), nn.SiLU(),
            nn.Linear(hid, hid), nn.SiLU(),
            nn.Linear(hid, hid), nn.SiLU(),
            nn.Linear(hid, 3),
        )

    def forward(self, x):
        return self.mlp(x)


def make_features(x3, doy, lat, lon, Gt, aer, stats):
    """x3: (..., 3) field values; doy/lat/lon/Gt/aer broadcastable; stats: dict of (mean, std) per input col."""
    f = [
        np.sin(2 * np.pi * doy / 365), np.cos(2 * np.pi * doy / 365),
        np.sin(4 * np.pi * doy / 365), np.cos(4 * np.pi * doy / 365),
        lat, lon, np.full_like(doy, Gt), np.full_like(doy, aer),
        x3[..., 0], x3[..., 1], x3[..., 2],
    ]
    out = np.stack([np.broadcast_to(a, x3.shape[:-1]) for a in f], -1)  # (..., 11)
    if stats is None:
        return out
    return (out - stats["fmean"]) / stats["fstd"]


def make_corrector(net_path, mu0_path):
    """mu0_path: npz with (365, C, 3) f4 seasonal mean/std from training years.
    Returns callable(fld, Gt_i, aer_i, n) -> fld for the emu.run hook."""
    net = Net().to(DEV)
    ck = torch.load(net_path, map_location=DEV, weights_only=False)
    net.load_state_dict(ck["net"])
    net.eval()
    stats = {k: torch.tensor(ck[k], device=DEV) for k in ("fmean", "fstd")}
    mu0 = dict(np.load(mu0_path))                       # (365, C, 3) f4 each
    mu = torch.tensor(mu0["mean"], device=DEV)          # (365, C, 3)
    sd = torch.tensor(mu0["std"], device=DEV).clamp(min=1e-3)

    import os
    ROOT = os.environ["CLIMX_ROOT"]
    LAND = np.load(f"{ROOT}/landmask.npy").reshape(-1) >= 0
    cells = np.where(LAND)[0]
    lat = torch.tensor(np.linspace(-90, 90, 192)[cells // 288] / 90.0, device=DEV)
    lon = torch.tensor(np.linspace(0, 358.75, 288)[cells % 288] / 180.0 - 1.0, device=DEV)

    @torch.no_grad()
    def corrector(fld, Gt_i, aer_i, n):
        B, D, C = fld["tas"].shape
        x = torch.stack([fld["tas"][:, :n], fld["tasmax"][:, :n], fld["tasmin"][:, :n]], -1)
        cold = ((x - mu[:n]) / sd[:n] < -1.0).any(-1)          # (B, n, C)
        if not cold.any():
            return fld
        idx = cold.nonzero(as_tuple=False)                      # (M, 3) b, d, c
        xsel = x[cold]                                          # (M, 3)
        doy = idx[:, 1].float()
        f = [
            torch.sin(2 * np.pi * doy / 365), torch.cos(2 * np.pi * doy / 365),
            torch.sin(4 * np.pi * doy / 365), torch.cos(4 * np.pi * doy / 365),
            lat[idx[:, 2]], lon[idx[:, 2]],
            torch.full_like(doy, Gt_i), torch.full_like(doy, aer_i),
            xsel[:, 0], xsel[:, 1], xsel[:, 2],
        ]
        feat = (torch.stack(f, -1) - stats["fmean"]) / stats["fstd"]
        d = net(feat)                                           # (M, 3)
        for v, k in enumerate(T3):
            fld[k][idx[:, 0], idx[:, 1], idx[:, 2]] += d[:, v]
        return fld

    return corrector
