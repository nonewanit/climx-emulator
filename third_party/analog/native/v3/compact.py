"""One pass over the float32 caches -> land-only compact arrays + per-year monthly stats + annual GMST.
temps: int16 centi-K offset from 273.15; pr: float16 mm/day. Shapes (T, 27871)."""
import numpy as np, os, sys, time, fcntl
LAND = np.where(np.load('./landmask.npy').reshape(-1) >= 0)[0]
LAT = np.linspace(-90, 90, 192)
W = np.repeat(np.cos(np.deg2rad(LAT)), 288); W /= W.sum()
MONTH = np.repeat(np.arange(12), [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
os.makedirs('./cland', exist_ok=True)
sc = sys.argv[1]
lock=open(f'./cland/{sc}.lock','w')
fcntl.flock(lock,fcntl.LOCK_EX)
for v in ['tas', 'tasmax', 'tasmin', 'pr']:
    out = f'./cland/{sc}_{v}.npy'
    if os.path.exists(out): continue
    a = np.load(f'./cache/{sc}_{v}.npy', mmap_mode='r'); T = a.shape[0]
    o = np.lib.format.open_memmap(out + '.tmp.npy', mode='w+', dtype=np.float16 if v == 'pr' else np.int16, shape=(T, len(LAND)))
    mstat = []; sstat = []; g = []
    t0 = time.time()
    for s in range(0, T, 365):
        x = np.array(a[s:s + 365])
        if v == 'tas': g.append(float((x @ W).mean()))
        x = x[:, LAND]
        if v == 'pr': x = x * np.float32(86400.0); o[s:s + 365] = x.astype(np.float16)
        else: o[s:s + 365] = np.round((x - 273.15) * 100.0).astype(np.int16)
        mo = MONTH[:len(x)]
        mstat.append(np.stack([x[mo == m].mean(0) for m in range(12)]))
        sstat.append(np.stack([x[mo == m].std(0) for m in range(12)]))
    o.flush(); del o
    np.savez(f'./cland/{sc}_{v}_stats.npz', mean=np.stack(mstat).astype(np.float32), std=np.stack(sstat).astype(np.float32), gmst=np.array(g))
    os.rename(out + '.tmp.npy', out)
    print(sc, v, T, round(time.time() - t0), flush=True)
