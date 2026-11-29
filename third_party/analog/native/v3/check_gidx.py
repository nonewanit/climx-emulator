"""Validate GPU index implementation against the official ClimX xclim code on sample land cells."""
import sys, numpy as np, xarray as xr, torch, cftime, time
sys.path.insert(0, './ClimX')
import xclim
from src import indices_xclim as I
sys.path.insert(0, './v3')
import gidx
LAND = np.where(np.load('./landmask.npy').reshape(-1) >= 0)[0]
rng = np.random.default_rng(0)
cells = np.sort(rng.choice(LAND, 300, replace=False))
def load(sc, y0, y1, first_year):
    out = {}
    for v in ['tas', 'tasmax', 'tasmin', 'pr']:
        a = np.load(f'./cache/{sc}_{v}.npy', mmap_mode='r')
        s = (y0 - first_year) * 365; e = min((y1 + 1 - first_year) * 365, a.shape[0])
        out[v] = np.array(a[s:e][:, cells])
    return out
def ds_of(d, y0):
    T = d['tas'].shape[0]
    times = xr.cftime_range(f'{y0}-01-01 12:00', periods=T, freq='D', calendar='noleap')
    units = dict(tas='K', tasmax='K', tasmin='K', pr='kg m-2 s-1')
    return xr.Dataset({v: xr.DataArray(d[v], dims=('time', 'cell'), coords={'time': times}, attrs={'units': units[v]}) for v in d})
base = load('hist', 1961, 1990, 1932)
bds = ds_of(base, 1961)
tst = load('ssp370', 2090, 2100, 2015)   # includes the short final year
tds = ds_of(tst, 2090)
t0 = time.time()
off = {}
for name, f in I.SELECTED_INDICES.items() if hasattr(I, 'SELECTED_INDICES') else []:
    pass
names = gidx.INDEX
fn = dict(TXx=I.txx, TNn=I.tnn, SU=I.su, TR=I.tr, FD=I.fd, ID=I.id_days, WSDI=I.wsdi, CSDI=I.csdi, GSL=I.gsl,
          Rx5day=I.rx5day, CDD=I.cdd, CWD=I.cwd, R95p=I.r95p, R10mm=I.r10mm, SDII=I.sdii)
for k in names:
    kw = {'historical_data_path': bds} if k in ('WSDI', 'CSDI', 'R95p') else {}
    r = fn[k](tds, **kw)
    if k in ('TXx', 'Rx5day'): r = r.resample(time='YS').max()
    if k == 'TNn': r = r.resample(time='YS').min()
    off[k] = np.asarray(r.values, np.float64)
print('official done', time.time() - t0)
dev = 'cuda'
def T(x): return torch.tensor(x, device=dev)
thr = {'tx90': gidx.pct_doy(T(base['tasmax']), 90), 'tn10': gidx.pct_doy(T(base['tasmin']), 10),
       'pr95': gidx.pct_doy(T(base['pr']), 95) * 86400.0}
# compare thresholds with xclim directly
p = xclim.core.calendar.percentile_doy(bds['tasmax'], window=5, per=90).squeeze('percentiles').values
print('thr tx90 maxdiff', np.abs(p.T - thr['tx90'].cpu().numpy()).max())
ny = 11
res = {k: [] for k in names}
for i in range(ny):
    s, e = i * 365, min((i + 1) * 365, tst['tas'].shape[0])
    g = {v: T(tst[v][s:e])[None] for v in tst}
    pr = g['pr'] * 86400.0
    prev = T(tst['pr'][s - 4:s])[None] * 86400.0 if i > 0 else None
    o = gidx.compute(g['tasmax'], g['tasmin'], g['tas'], pr, thr, prev)
    for k in names: res[k].append(o[k][0].cpu().numpy())
for k in names:
    a = np.stack(res[k]); b = off[k]
    if k == 'Rx5day':  # first year: official rolling has NaN for days 1-4 (no previous data)
        a, b = a[1:], b[1:]
    d = np.abs(a - b)
    print(f'{k:7s} maxabs {d.max():.3g} meanabs {d.mean():.3g} frac_mismatch {(d > 1e-3 * (1 + np.abs(b))).mean():.4f}')
