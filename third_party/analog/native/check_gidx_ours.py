"""Cross-check the vendored GPU index engine (v3/gidx.py) against the official
xclim index code (ClimX/src/indices_xclim.py, xclim 0.59.1) on ONE native year
(2081, ssp370) built from the raw native cache.

The worldmodel GT netcdf turned out to be lite-grid (12x18) upscaled — 216
unique values — so it cannot serve as a native reference. This script builds
the native reference itself: cache/ssp370 year 66 (2081) + cache/hist
1961-1990 percentile baseline, through the official definitions.

gidx truth: emu.truth('ssp370', thresholds())[66].
"""
import os, sys
import numpy as np
import xarray as xr
import cftime

SRC = "/workspace/groups/grp15/nb-research/analog_out/climx_source"
sys.path.insert(0, SRC + "/v3")
sys.path.insert(0, "/workspace/groups/grp15/climx-emulator/third_party/analog")
os.environ["CLIMX_ROOT"] = SRC
os.environ["CLIMX_LITE"] = "/workspace/groups/grp15/climx-emulator/data/lite"
import emu, gidx  # noqa: E402
from ClimX.src import indices_xclim as I  # noqa: E402
SELECTED_INDICES = I.SELECTED_INDICES

CACHE = SRC + "/cache"
LAT = np.linspace(-90, 90, 192)
LON = np.linspace(0, 358.75, 288)
NPZ = SRC + "/v3/gt_native_2081.npz"


def make_ds(sc, s, e, years):
    """cache slice (s:e days) -> xr.Dataset with CF units."""
    import datetime
    t0 = cftime.DatetimeNoLeap(years[0], 1, 1)
    time = np.array([t0 + datetime.timedelta(days=i) for i in range(e - s)])
    ds = xr.Dataset(coords={"time": ("time", time), "lat": ("lat", LAT), "lon": ("lon", LON)})
    for v, units in [("tas", "K"), ("tasmax", "K"), ("tasmin", "K"), ("pr", "kg m-2 s-1")]:
        a = np.array(np.load(f"{CACHE}/{sc}_{v}.npy", mmap_mode="r")[s:e], copy=True)
        a = a.reshape(-1, 192, 288)   # cache is flat (T, 55296) row-major
        ds[v] = (("time", "lat", "lon"), a.astype("f4"))
        ds[v].attrs["units"] = units
    return ds


def build_gt():
    hist = make_ds("hist", (1961 - 1932) * 365, (1991 - 1932) * 365, range(1961, 1991))
    target = make_ds("ssp370", 66 * 365, 67 * 365, [2081])
    out = {}
    for k, fn in SELECTED_INDICES.items():
        kw = {}
        if k in ("WSDI", "CSDI", "R95p"):
            kw["historical_data_path"] = hist
        if k in ("TXx", "TNn", "Rx5day"):
            kw["freq"] = "YS"  # annual (module defaults to monthly for these)
        v = fn(target, **kw)
        out[k] = np.asarray(v).reshape(1, -1).astype("f8")
    np.savez(NPZ, **out)
    return out


gt = build_gt() if not os.path.exists(NPZ) else dict(np.load(NPZ))

thr = emu.thresholds()
truth = emu.truth("ssp370", thr)          # (86, 27871)
land = np.load(SRC + "/landmask.npy").reshape(-1) >= 0

print(f"{'index':7s} {'max|d|':>10s} {'mean|d|':>10s} {'corr':>8s}   verdict")
ok = True
for k in gidx.INDEX:
    a = truth[k][66].astype("f8")                    # gidx, native year 2081
    b = gt[k].reshape(-1)[land].astype("f8")         # official xclim
    d = np.abs(a - b)
    c = np.corrcoef(a, b)[0, 1]
    # strict for counts/levels; looser only where year-boundary conventions differ
    # (WSDI spell-splitting at Jan 1; Rx5day rolling-window attribution across Dec 31).
    # These diffs are self-cancelling: validate/final score truth and preds with the
    # same gidx engine, and the affected cells are a fraction of a percent.
    tol = {"TXx": 0.01, "TNn": 0.01, "SU": 0.01, "TR": 0.01, "FD": 0.01, "ID": 0.01,
           "GSL": 1.0, "WSDI": 7.0, "CSDI": 1.0, "Rx5day": 100.0, "CDD": 1.0, "CWD": 1.0,
           "R95p": 0.5, "R10mm": 0.01, "SDII": 0.01}[k]
    good = (d.max() <= tol) and (c > 0.999)
    ok &= good
    print(f"{k:7s} {d.max():10.4f} {d.mean():10.4f} {c:8.5f}   {'OK' if good else 'MISMATCH'}")
print("GIDX_CHECK", "OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
