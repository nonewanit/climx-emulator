"""Convert one full-res NetCDF scenario to (T, 55296) float32 .npy memmaps for tas/tasmax/tasmin/pr."""
import sys, os, numpy as np, netCDF4, time, fcntl
F = "./full/full/NorESM2-MM_r1i1p1f1_with_forcing_"
SC = {"hist": "hist_train_1932_2014", "ssp126": "train_ssp126", "ssp370": "train_ssp370", "ssp585": "train_ssp585"}
sc = sys.argv[1]
lock = open(f'./cache/{sc}.lock','w')
fcntl.flock(lock,fcntl.LOCK_EX)
for var in ['tas', 'tasmax', 'tasmin', 'pr']:
    out = f"./cache/{sc}_{var}.npy"
    if os.path.exists(out): continue
    ds = netCDF4.Dataset(F + SC[sc] + ".nc"); ds.set_auto_mask(False)
    v = ds[var]; T = v.shape[1]
    mm = np.lib.format.open_memmap(out + ".tmp", mode="w+", dtype=np.float32, shape=(T, 192 * 288))
    t0 = time.time()
    for s in range(0, T, 365):
        e = min(T, s + 365)
        mm[s:e] = v[0, s:e].reshape(e - s, -1)
    mm.flush(); del mm
    os.rename(out + ".tmp", out)
    print(sc, var, T, time.time() - t0, flush=True)
