"""Forcing -> GMST models evaluated leave-one-scenario-out (annual GMST, smoothed truth)."""
import os, sys, numpy as np, xarray as xr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import emu
from scipy.ndimage import gaussian_filter1d
L = emu.LITE

def lite_gmst(fn):
    ds = xr.open_dataset(L + fn + '.nc'); t = ds.tas.isel(forcing_scenario=0).values
    w = np.cos(np.deg2rad(ds.lat.values)); w = w / w.sum() / ds.lon.size
    d = (t * w[None, :, None]).sum((1, 2)); n = len(d) // 365
    return d[:n * 365].reshape(n, 365).mean(1)

def gmst_all():
    a = lite_gmst('hist_train_1850_1931') + 0.2707
    h = np.r_[a, emu.gmst('hist')]
    return {'hist': h, **{s: emu.gmst(s) for s in ['ssp126', 'ssp370', 'ssp585']}}

def raw_forcing():
    fyh, fh = emu.forcing('hist')
    out = {}
    for s in ['ssp126', 'ssp245', 'ssp370', 'ssp585']:
        fy, f = emu.forcing(s); out[s] = np.concatenate([fh, f])
    out['hist'] = fh
    return out

def erf(f):
    co2, ch4, n2o, cfc11, cfc12 = f[:, 0] * 1e6, f[:, 1] * 1e9, f[:, 2] * 1e9, f[:, 3] * 1e12, f[:, 4] * 1e12
    F_co2 = 5.35 * np.log(co2 / co2[0])
    F_ch4 = 0.036 * (np.sqrt(ch4) - np.sqrt(ch4[0]))
    F_n2o = 0.12 * (np.sqrt(n2o) - np.sqrt(n2o[0]))
    F_cfc = 0.00025 * (cfc11 - cfc11[0]) + 0.00032 * (cfc12 - cfc12[0])
    ghg = F_co2 + F_ch4 + F_n2o + F_cfc
    so2 = f[:, 5] / 1e9; bc = f[:, 7] / 1e8; om = f[:, 9] / 1e9
    return np.stack([ghg, so2, bc, om], 1)

def conv(x, tau):
    a = np.exp(-1 / tau); y = np.zeros_like(x); acc = 0 * x[0]
    for i in range(len(x)):
        acc = a * acc + (1 - a) * x[i]; y[i] = acc
    return y

def design(f, taus=(4.0, 100.0), cols=(0, 1)):
    E = erf(f)[:, list(cols)]
    return np.concatenate([conv(E, t) for t in taus], 1)

def fit_predict(train, taus=(4.0, 100.0), cols=(0, 1), alpha=1e-3, hist_from=1850):
    G = gmst_all(); RF = raw_forcing()
    X, Y = [], []
    for s in ['hist'] + train:
        d = design(RF[s], taus, cols)
        if s == 'hist': X.append(d[hist_from - 1850:]); Y.append(G['hist'][hist_from - 1850:])
        else: X.append(d[165:]); Y.append(G[s])
    X = np.concatenate(X); Y = np.concatenate(Y)
    Xa = np.c_[np.ones(len(X)), X]
    beta = np.linalg.solve(Xa.T @ Xa + alpha * np.eye(Xa.shape[1]), Xa.T @ Y)
    out = {s: np.c_[np.ones(251), design(RF[s], taus, cols)][165:] @ beta for s in ['ssp126', 'ssp245', 'ssp370', 'ssp585']}
    return out, beta

if __name__ == '__main__':
    G = gmst_all()
    for taus in [(4.0, 100.0), (3.0, 30.0), (5.0, 200.0), (2.0, 10.0, 100.0)]:
        for cols in [(0,), (0, 1), (0, 1, 2), (0, 1, 2, 3)]:
            r = []
            for tgt in ['ssp126', 'ssp370', 'ssp585']:
                tr = [s for s in ['ssp126', 'ssp370', 'ssp585'] if s != tgt]
                P, b = fit_predict(tr, taus, cols)
                sm = emu.smooth_g(tgt)
                r.append(np.sqrt(((P[tgt] - sm) ** 2).mean()))
            P, b = fit_predict(['ssp126', 'ssp370', 'ssp585'], taus, cols)
            print(taus, cols, 'LOSO rmse', np.round(r, 3), 'mean', round(float(np.mean(r)), 3), 'ssp245 2015/2050/2100', np.round(P['ssp245'][[0, 35, 85]], 2))
    old = []
    for tgt in ['ssp126', 'ssp370', 'ssp585']:
        tr = [s for s in ['ssp126', 'ssp370', 'ssp585'] if s != tgt]
        old.append(np.sqrt(((emu.fit_gmst(tr)[tgt] - emu.smooth_g(tgt)) ** 2).mean()))
    print('old ridge LOSO', np.round(old, 3), np.round(emu.fit_gmst(['ssp126', 'ssp370', 'ssp585'])['ssp245'][[0, 35, 85]], 2))
