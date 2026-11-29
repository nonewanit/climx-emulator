"""Step 1: per-index headroom diagnosis for the NN add-on.

For each of the 15 indices, on the ssp370 holdout (86 years, 27871 land cells):
  (a) achieved  = the v9 160-member ensemble score (region-aggregated nNSE)
  (b) ceiling   = what an M->inf ensemble of THIS emulator would score
                  (c = (R2 + 1/M) / (1 + 1/M), nNSE = c / (2 - c))
  (c) missed    = share of the truth's variance that still trends with forcings
                  in the residual truth - pred. Fits per cell:
                  r = a + b*Gt + c*Gt^2 + d*aer   (all standardized)
                  missed_share = Var(fitted)/Var(truth)
                  If ~0 -> the emulator already extracts the signal; a NN on
                  this index has nothing to learn. If >0 -> capturable headroom.

Inputs (already on disk from the validation run):
  v3/truth_ssp370.npz   (gidx truth, 86 years)
  v6/ssp370_final9.npz  (v9 160-member ensemble + Gt target GMST)
"""
import os, sys
import numpy as np

SRC = "/workspace/groups/grp15/nb-research/analog_out/climx_source"
sys.path.insert(0, SRC + "/v3")
os.environ["CLIMX_ROOT"] = SRC
os.environ["CLIMX_LITE"] = "/workspace/groups/grp15/climx-emulator/data/lite"
import emu, gidx, gm  # noqa: E402

truth = dict(np.load(f"{SRC}/v3/truth_ssp370.npz"))
pack = np.load(f"{SRC}/v6/ssp370_final9.npz")
pred = {k: pack[k].astype("f8") for k in gidx.INDEX}
Gt = pack["Gt"].astype("f8")
M = 160

# aerosol forcing component for ssp370 (from forc_components, hist+train fit)
train = ["ssp126", "ssp585"]
FC = emu.forc_components(train)
aer = FC["ssp370"][:, 1].astype("f8")
ghg = FC["ssp370"][:, 0].astype("f8")

mask = np.load(f"{SRC}/landmask.npy").reshape(-1)[emu.LAND]
lat = np.linspace(-90, 90, 192)[emu.LAND // 288]
cw = np.cos(np.deg2rad(lat))
regions = np.unique(mask)


def agg(arr):
    """region-aggregated nNSE over valid cells (mirrors emu.score)."""
    vals = []
    for rc in regions:
        m = (mask == rc) & np.isfinite(arr) & (var_total > 1e-6)
        if m.any():
            vals.append((arr[m] * cw[m]).sum() / cw[m].sum())
    return float(np.mean(vals))


# standardized forcing regressors
def z(x):
    return (x - x.mean()) / (x.std() + 1e-20)


G1, G2, A = z(Gt), z(Gt) ** 2, z(aer)
X = np.c_[np.ones(len(Gt)), G1, G2, A]
XX_inv = np.linalg.pinv(X)

rng = np.random.default_rng(0)
NPERM = 200

print(f"{'index':7s} {'achieved':>9s} {'ceiling':>9s} {'missed':>9s} {'null99':>9s}   verdict")
rows = []
for k in gidx.INDEX:
    t = truth[k].astype("f8")          # (86, C)
    p = pred[k]                        # (86, C)
    r = t - p                          # residual
    var_total = t.var(0)
    valid = var_total > 1e-6

    # (a)(b): R2 per cell, ensemble-corrected ceiling
    mse = (r ** 2).mean(0)
    r2 = np.where(valid, 1 - mse / np.maximum(var_total, 1e-6), np.nan)
    c = np.where(valid, (r2 + 1.0 / M) / (1.0 + 1.0 / M), np.nan)
    achieved = agg(np.where(valid, r2 / (2 - r2), np.nan))
    ceiling = agg(np.where(valid, c / (2 - c), np.nan))

    # (c): missed signal = fitted component of the residual on forcings
    B = XX_inv @ r                       # (4, C) per-cell coefficients
    fit = X @ B                          # (86, C) fitted component
    missed_cell = fit.var(0) / np.maximum(var_total, 1e-6)
    # trim pathological cells (pred explodes -> residual variance >> truth)
    good = valid & (missed_cell < 1.0) & (r.var(0) < 4 * var_total)
    missed = agg(np.where(good, missed_cell, np.nan))

    # permutation null: shuffle residual years, refit, same aggregation
    nulls = []
    for _ in range(NPERM):
        rp = r[rng.permutation(len(r)), :]
        fp = X @ (XX_inv @ rp)
        mp = fp.var(0) / np.maximum(var_total, 1e-6)
        nulls.append(agg(np.where(good, mp, np.nan)))
    null99 = float(np.percentile(nulls, 99))

    verdict = "TARGET" if missed > null99 else "noise"
    rows.append((k, achieved, ceiling, missed, null99, verdict))
    print(f"{k:7s} {achieved:9.4f} {ceiling:9.4f} {missed:9.4f} {null99:9.4f}   {verdict}")

print("\nTARGET = missed signal beats the 99th percentile of time-shuffled residuals.")

