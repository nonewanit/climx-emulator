"""ClimX native-resolution GMST-analog daily-weather emulator (GPU).
Daily tas/tasmax/tasmin/pr fields = native training-weather year (pool: historical + training SSPs) shifted by
a native per-cell/monthly pattern-scaled forced change between its GMST and the target GMST.
Indices from official-equivalent GPU code (gidx.py, validated vs ClimX indices_xclim), unweighted mean over members."""
import numpy as np, torch, xarray as xr, time, json, sys, os, glob
from scipy.ndimage import gaussian_filter1d
ROOT = os.environ.get('CLIMX_ROOT', '.')  # working dir holding cache/, cland/, cocean/, landmask.npy
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gidx
DEV = 'cuda'
DOMAIN = os.environ.get('CLIMX_DOMAIN', 'land')  # 'ocean' = unscored cells, same emulator
CL = f'{ROOT}/cland' if DOMAIN == 'land' else f'{ROOT}/cocean'
_lite = glob.glob('/kaggle/input/**/*subsampled_16_forcings_all.nc', recursive=True) or glob.glob('/kaggle/input/climx-main-track/archive/*subsampled_16_forcings_all.nc')
LITE = os.environ.get('CLIMX_LITE', os.path.dirname(_lite[0]) if _lite else '/kaggle/input/climx-main-track/archive') + '/NorESM2-MM_r1i1p1f1_with_forcing_subsampled_16_'
_M = np.load(f'{ROOT}/landmask.npy').reshape(-1)
LAND = np.where(_M >= 0)[0] if DOMAIN == 'land' else np.where(_M < 0)[0]
C = len(LAND)
LEN = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]); MID = np.cumsum(LEN) - LEN / 2
VARS = ['tas', 'tasmax', 'tasmin', 'pr']
GHG = ['CO2_LBC', 'CH4_LBC', 'N2O_LBC', 'CFC11eq_LBC', 'CF2CL2_LBC']
AER = ['SO2', 'SO4_PR', 'BC_AX', 'BC_N', 'OM_NI']
FIRST = {'hist': 1932, 'ssp126': 2015, 'ssp370': 2015, 'ssp585': 2015, 'ssp245': 2015}


def forcing(sc):
    fn = {'hist': 'hist_train_1932_2014', 'ssp245': 'test_forcings_ssp245'}.get(sc, 'train_' + sc)
    ds = xr.open_dataset(LITE + fn + '.nc').isel(forcing_scenario=0)
    fy = np.array([t.year for t in ds.time_year.values]); my = np.array([t.year for t in ds.time_month.values])
    w = np.repeat(np.cos(np.deg2rad(ds.lat.values)), ds.lon.size); w /= w.sum()
    f = [ds[v].values.astype('f8') for v in GHG]
    for v in AER:
        a = ds[v].values.reshape(len(my), -1) @ w
        f.append(np.array([a[my == y].mean() for y in fy]))
    return fy, np.stack(f, 1)


def features(raw):
    z = raw.copy()
    z[:, 0] = np.log(z[:, 0] / z[0, 0] + 1e-12) if False else np.log(z[:, 0])
    z[:, 1] = np.sqrt(z[:, 1]); z[:, 2] = np.sqrt(z[:, 2])
    def ema(x, tau):
        a = np.exp(-1 / tau); y = x.copy()
        for i in range(1, len(x)): y[i] = a * y[i - 1] + (1 - a) * x[i]
        return y
    return np.concatenate([z, ema(z, 5), ema(z, 30)], 1)


def gmst(sc):
    return np.load(f'{CL}/{sc}_tas_stats.npz')['gmst']


def fit_gmst(train, alpha=10.0):
    fyh, fh = forcing('hist')
    X, Y = [], []
    feats = {}
    for sc in ['hist'] + train + [s for s in ['ssp126', 'ssp245', 'ssp370', 'ssp585'] if s not in train]:
        if sc == 'hist':
            x = features(fh); x = x[fyh >= 1932]
        else:
            fy, f = forcing(sc); x = features(np.concatenate([fh, f]))[len(fh):]
        feats[sc] = x
    for sc in ['hist'] + train:
        X.append(feats[sc]); Y.append(gmst(sc))
    X = np.concatenate(X); Y = np.concatenate(Y)
    mu, sd = X.mean(0), X.std(0) + 1e-20; Z = (X - mu) / sd; ym = Y.mean()
    beta = np.linalg.solve(Z.T @ Z + alpha * np.eye(Z.shape[1]), Z.T @ (Y - ym))
    return {sc: ((x - mu) / sd) @ beta + ym for sc, x in feats.items()}


def smooth_g(sc, sigma=3.0):
    gh = gmst('hist')
    if sc == 'hist': return gaussian_filter1d(gh, sigma, mode='nearest')
    g = gmst(sc); return gaussian_filter1d(np.r_[gh, g], sigma, mode='nearest')[len(gh):]


def forc_components(train):
    """Per-scenario annual (ghg_part, aer_part) of the ERF-convolution GMST model fitted on hist+train."""
    import gm
    RF = gm.raw_forcing(); _, beta = gm.fit_predict(train, taus=(5.0, 200.0), cols=(0, 1))
    out = {}
    for s in ['hist', 'ssp126', 'ssp245', 'ssp370', 'ssp585']:
        d = gm.design(RF[s], (5.0, 200.0), (0, 1))  # cols: ghg5, so2_5, ghg200, so2_200
        gh = beta[0] + d[:, 0] * beta[1] + d[:, 2] * beta[3]; ae = d[:, 1] * beta[2] + d[:, 3] * beta[4]
        X = np.stack([gh, ae], 1)
        out[s] = X[1932 - 1850:] if s == 'hist' else X[165:]
    return out


def month_to_day(a):
    """(12, C) -> (365, C) periodic linear interpolation between mid-months."""
    x = np.r_[MID[-1] - 365, MID, MID[0] + 365]; xx = np.arange(365) + .5
    j = np.searchsorted(x, xx) - 1; w = (xx - x[j]) / (x[j + 1] - x[j])
    aa = np.concatenate([a[-1:], a, a[:1]], 0)
    return (aa[j] * (1 - w[:, None]) + aa[j + 1] * w[:, None]).astype('f4')


def fit_patterns2(train, FC, ridge=0.0):
    """Per cell/month regression of monthly mean (log for pr) on 2 forcing components (ghg, aer); std on their sum."""
    keys = ['hist'] + train
    X = np.concatenate([FC[k] for k in keys]); Xc = X - X.mean(0)
    A = np.linalg.inv(Xc.T @ Xc + ridge * np.eye(2)) @ Xc.T
    g = X.sum(1); gc = g - g.mean()
    P = {}
    for v in VARS:
        m = np.concatenate([np.load(f'{CL}/{k}_{v}_stats.npz')['mean'] for k in keys]).astype('f8')
        s = np.concatenate([np.load(f'{CL}/{k}_{v}_stats.npz')['std'] for k in keys]).astype('f8')
        if v == 'pr': m = np.log(np.maximum(m, 1e-4))
        B = np.einsum('jy,ymc->jmc', A, m - m.mean(0))
        a = m.mean(0) - np.einsum('j,jmc->mc', X.mean(0), B)
        ls = np.log(np.maximum(s, 1e-4))
        bs = np.einsum('y,ymc->mc', gc, ls - ls.mean(0)) / (gc @ gc); as_ = ls.mean(0) - bs * g.mean()
        P[v] = dict(a=month_to_day(a), b1=month_to_day(B[0]), b2=month_to_day(B[1]), as_=month_to_day(as_), bs=month_to_day(np.clip(bs, -0.2, 0.2)))
    return P


def smooth_field(a, s_cells):
    """a: (M, C) on the domain cells -> normalized-convolution Gaussian smoothing on the 192x288 grid (periodic lon)."""
    if s_cells <= 0: return a
    from scipy.ndimage import gaussian_filter
    M = a.shape[0]; G = np.zeros((M, 192 * 288)); W = np.zeros(192 * 288)
    G[:, LAND] = a; W[LAND] = 1
    G = G.reshape(M, 192, 288); W = W.reshape(192, 288)
    num = gaussian_filter(G, (0, s_cells, s_cells), mode=('nearest', 'nearest', 'wrap'))
    den = gaussian_filter(W, (s_cells, s_cells), mode=('nearest', 'wrap'))
    return (num / np.maximum(den, 1e-6)[None]).reshape(M, -1)[:, LAND]


def fit_patterns(train, sigma=3.0, std_scale=True, gfun=None, sp_t=0.0, sp_p=0.0):
    """Per cell/month regression of monthly mean (log for pr) and log std on smoothed GMST."""
    keys = ['hist'] + train
    gfun = gfun or (lambda k: smooth_g(k, sigma))
    g = np.concatenate([gfun(k) for k in keys]); gc = g - g.mean()
    P = {}
    for v in VARS:
        m = np.concatenate([np.load(f'{CL}/{k}_{v}_stats.npz')['mean'] for k in keys]).astype('f8')
        s = np.concatenate([np.load(f'{CL}/{k}_{v}_stats.npz')['std'] for k in keys]).astype('f8')
        if v == 'pr': m = np.log(np.maximum(m, 1e-4))
        b = np.einsum('y,ymc->mc', gc, m - m.mean(0)) / (gc @ gc)
        ls = np.log(np.maximum(s, 1e-4))
        bs = np.einsum('y,ymc->mc', gc, ls - ls.mean(0)) / (gc @ gc)
        sp = sp_p if v == 'pr' else sp_t
        if sp > 0: b = smooth_field(b, sp); bs = smooth_field(bs, sp)
        a = m.mean(0) - b * g.mean(); as_ = ls.mean(0) - bs * g.mean()
        P[v] = dict(a=month_to_day(a), b=month_to_day(b), as_=month_to_day(as_), bs=month_to_day(np.clip(bs, -0.2, 0.2)))
    return P


class Pool:
    """Contiguous per-scenario compact land series on GPU (hist prepended to SSPs for continuity)."""
    def __init__(self, keys):
        self.data = {}
        for k in keys:
            d = {}
            for v in VARS:
                a = np.load(f'{CL}/{k}_{v}.npy', mmap_mode='r')
                d[v] = torch.from_numpy(np.ascontiguousarray(a))  # CPU pool; per-year GPU move in get()
            self.data[k] = d
        self.keys = keys

    def get(self, k, y, v, n=365, prev=0):
        """Daily data (n days) of scenario k year y with `prev` preceding days; physical units, padded."""
        a = self.data[k][v]; s = (y - FIRST[k]) * 365 - prev; e = s + prev + n
        T = a.shape[0]
        pad = max(0, -s); s = max(s, 0)
        x = a[s:min(e, T)]
        if pad: x = torch.cat([x[:1].expand(pad, -1), x], 0)
        if x.shape[0] < prev + n: x = torch.cat([x, x[-1:].expand(prev + n - x.shape[0], -1)], 0)
        x = x.float().to(DEV)
        return x if v == 'pr' else x * 0.01 + 273.15


def thresholds():
    p = f'{ROOT}/v3/thr.pt' if DOMAIN == 'land' else f'{ROOT}/v3/thr_ocean.pt'
    if os.path.exists(p): return torch.load(p, weights_only=False)
    out = {}
    s, e = (1961 - 1932) * 365, (1991 - 1932) * 365
    for v, q, key in [('tasmax', 90, 'tx90'), ('tasmin', 10, 'tn10'), ('pr', 95, 'pr95')]:
        a = np.load(f'{ROOT}/cache/hist_{v}.npy', mmap_mode='r')
        x = torch.from_numpy(np.ascontiguousarray(a[s:e][:, LAND])).to(DEV)
        t = gidx.pct_doy(x, q)
        if v == 'pr': t = t * 86400.0
        out[key] = t
    torch.save(out, p)
    return out


def truth(sc, thr):
    p = f'{ROOT}/v3/truth_{sc}.npz'
    if os.path.exists(p): return dict(np.load(p))
    A = {v: np.load(f'{ROOT}/cache/{sc}_{v}.npy', mmap_mode='r') for v in VARS}
    res = {k: [] for k in gidx.INDEX}; prev = None
    for i in range(86):
        s, e = i * 365, min((i + 1) * 365, A['tas'].shape[0])
        g = {v: torch.from_numpy(np.ascontiguousarray(A[v][s:e][:, LAND])).to(DEV)[None] for v in VARS}
        pr = g['pr'] * 86400.0
        o = gidx.compute(g['tasmax'], g['tasmin'], g['tas'], pr, thr, prev)
        prev = pr[:, -4:]
        for k in gidx.INDEX: res[k].append(o[k][0].cpu().numpy())
    res = {k: np.stack(v) for k, v in res.items()}
    np.savez(p, **res)
    return res


def run(target, train, K=64, sigma=3.0, var_scale=True, batch=32, nyears=86, select='nearest', seed=0, prcap=(0.5, 2.0),
        hist_from=1933, log=True, same_w=lambda i: 0.0, save=None, oracle=False, alpha=10.0, prfac=True, gmodel='ridge', Gt_override=None, pat_g='smooth', pr_shrink=1.0, t_shrink=1.0, sp_t=0.0, sp_p=0.0, qdm=(), quadratic=0.0, qlinear=False, qstrength=1.0, center=0.0, extra=0.0, extra_kind='so2', pr_center=0.0, qtail=False, pr_extra=0.0, fix_ex_center=False, center_std=0.0, var_shrink=1.0, qslope_boost=1.0, qhigh_boost=1.0, w_tau=0.0, quant_month=False, qsmooth=False, local_extra=0.0, save_fields=None, corrector=None):
    thr = thresholds()
    if gmodel == 'ridge':
        G = fit_gmst(train, alpha)
    else:
        import gm
        G, _ = gm.fit_predict(train, taus=(5.0, 200.0), cols=(0, 1))
    Gt = (G[target][:nyears] if target in G else smooth_g(target, sigma)[:nyears])
    if Gt_override is not None: Gt = np.asarray(Gt_override)[:nyears]
    if oracle: Gt = smooth_g(target, sigma)[:nyears]
    if pat_g == 'forc2':
        FC = forc_components(train)
        P = fit_patterns2(train, FC)
        if Gt_override is None and gmodel != 'ridge': Gt = FC[target].sum(1)[:nyears] + 0.0
    elif pat_g == 'forc1':
        FC = forc_components(train)
        P = fit_patterns(train, sigma, gfun=lambda k: FC[k].sum(1), sp_t=sp_t, sp_p=sp_p)
    else:
        P = fit_patterns(train, sigma)
    if quadratic:
        P = fit_quadratic(train, FC, quadratic)
    if extra:
        EX, EP = fit_extra(train, FC, extra_kind)
        EP = {v:torch.tensor(a*extra,device=DEV) for v,a in EP.items()}
    if local_extra:
        LX,LP=fit_local_extra(train,FC)
        LP={v:torch.tensor(a*local_extra,device=DEV) for v,a in LP.items()}
        LXT={k:torch.tensor(a,device=DEV,dtype=torch.float32) for k,a in LX.items()}
    PT = {v: {k: torch.from_numpy(a).to(DEV) for k, a in P[v].items()} for v in VARS}
    QF = fit_quant(train, FC, tuple(qdm), linear=qlinear, pr_extra=pr_extra, extra_kind=extra_kind, qslope_boost=qslope_boost, qhigh_boost=qhigh_boost, quant_month=quant_month) if qdm else {}
    pool = Pool(['hist'] + train)
    cand = []
    for k in ['hist'] + train:
        gs = smooth_g(k, sigma); yrs = np.arange(FIRST[k], FIRST[k] + len(gs))
        if pat_g in ('forc1', 'forc2'): gs = FC[k].sum(1)[:len(gs)]
        for j, (y, g) in enumerate(zip(yrs, gs)):
            if k == 'hist' and y < hist_from: continue
            cand.append((k, int(y), float(g), j))
    cg = np.array([c[2] for c in cand])
    if center:
        mst = {v: {k: np.load(f'{CL}/{k}_{v}_stats.npz')['mean'] for k in ['hist']+train} for v in VARS if v != 'pr'}
    if center_std:
        sst = {v: {k: np.log(np.maximum(np.load(f'{CL}/{k}_{v}_stats.npz')['std'], 1e-4)) for k in ['hist']+train} for v in VARS if v != 'pr'}
    if pr_center:
        suffix = 'qm' if quant_month else 'q'
        qst = {k: np.load(f'{CL}/{k}_pr_{suffix}.npy') for k in ['hist']+train}
    rng = np.random.default_rng(seed)
    out = {k: np.zeros((nyears, C), 'f8') for k in gidx.INDEX}
    fld_acc = {}
    t0 = time.time()
    for i in range(nyears):
        n = 364 if (FIRST[target] + i) == 2100 else 365
        yr = FIRST[target] + i
        same = [j for j, c in enumerate(cand) if c[0] != 'hist' and c[1] == yr]
        if select == 'nearest':
            idx = np.argsort(np.abs(cg - Gt[i]), kind='stable')[:K]
        elif select == 'sameyear':
            idx = np.array(same)
        elif select == 'hybrid':
            nsame = int(round(K * same_w(i))) if same else 0
            near = [j for j in np.argsort(np.abs(cg - Gt[i]), kind='stable') if j not in same][:K - nsame]
            if w_tau > 0 and len(near) > 0:
                d_near = np.abs(cg[near] - Gt[i])
                w_near = np.exp(-d_near / w_tau); w_near /= w_near.sum()
                # largest-remainder integer counts summing to K - nsame
                raw_c = w_near * (K - nsame)
                cnt = np.floor(raw_c).astype(int)
                rem = (K - nsame) - cnt.sum()
                if rem > 0:
                    top = np.argsort(raw_c - cnt)[::-1][:rem]
                    cnt[top] += 1
                near = list(np.repeat(near, cnt))
            idx = np.array(list(np.repeat(same, int(np.ceil(nsame / max(len(same), 1))))[:nsame]) + near)
        else:
            idx = rng.choice(len(cand), K, replace=False)
        correction = {}
        if center:
            near_idx = [j for j in idx if j not in same] if (w_tau > 0 and select == 'hybrid') else np.argsort(np.abs(cg - Gt[i]), kind='stable')[:K]
            # Correct finite-pool mean residuals at daily-field level, not indices.
            ex_m = float(np.mean([EX[cand[j][0]][cand[j][3]] for j in near_idx])) if (extra and fix_ex_center) else 0.0
            for v in mst:
                avg = month_to_day(np.mean([mst[v][cand[j][0]][cand[j][3]] for j in near_idx],axis=0))
                model_avg = P[v]['a'] + P[v]['b'] * cg[near_idx].mean()
                corr_t = torch.tensor((avg-model_avg)*center,device=DEV)
                if extra and fix_ex_center:
                    corr_t = corr_t - EP[v] * (ex_m * center)
                if local_extra:
                    local_mean=np.mean([LX[cand[j][0]][cand[j][3]] for j in near_idx],axis=0)
                    corr_t=corr_t-LP[v]*torch.tensor(local_mean*center,device=DEV)
                correction[v] = corr_t
        std_corr = {}
        if center_std:
            near_idx = [j for j in idx if j not in same] if (w_tau > 0 and select == 'hybrid') else np.argsort(np.abs(cg - Gt[i]), kind='stable')[:K]
            for v in sst:
                avg_s = month_to_day(np.mean([sst[v][cand[j][0]][cand[j][3]] for j in near_idx], axis=0))
                mod_s = P[v]['as_'] + P[v]['bs'] * cg[near_idx].mean()
                std_corr[v] = torch.tensor(np.exp(-(avg_s - mod_s) * center_std), device=DEV)
        pr_corr = None
        if pr_center and 'pr' in QF:
            near_idx = [j for j in idx if j not in same] if (w_tau > 0 and select == 'hybrid') else np.argsort(np.abs(cg - Gt[i]), kind='stable')[:K]
            q_pool = torch.tensor(np.mean([qst[cand[j][0]][cand[j][3]] for j in near_idx], axis=0), dtype=torch.float32, device=DEV)
            q_mod = QF['pr'][0] + QF['pr'][1] * float(cg[near_idx].mean())
            if len(QF['pr']) > 2 and QF['pr'][2] is not None:
                ex_m = float(np.mean([QF['pr'][3][cand[j][0]][cand[j][3]] for j in near_idx]))
                q_mod = q_mod + QF['pr'][2] * ex_m
            pr_corr = (q_pool - q_mod) * pr_center
        for b0 in range(0, K, batch):
            sel = idx[b0:b0 + batch]
            if len(sel) == 0:
                continue
            fld = {v: [] for v in VARS}
            for j in sel:
                k, y, gs, jj = cand[j][:4]; dG = float(Gt[i] - gs)
                if pat_g == 'forc2':
                    d1 = float(FC[target][i, 0] - FC[k][jj, 0]); d2 = float(FC[target][i, 1] - FC[k][jj, 1])
                for v in VARS:
                    if pat_g == 'forc2':
                        shift = PT[v]['b1'] * d1 + PT[v]['b2'] * d2
                    else:
                        shift = PT[v]['b'] * dG
                        if quadratic and v != 'pr':
                            shift = shift + PT[v]['c'] * ((float(Gt[i]) - 288.0)**2 - (gs - 288.0)**2)
                        if extra and v != 'pr':
                            shift = shift + EP[v] * float(EX[target][i] - EX[k][jj])
                        if local_extra and v != 'pr':
                            shift=shift+LP[v]*(LXT[target][i]-LXT[k][jj])
                    x = pool.get(k, y, v, 365, prev=4 if v == 'pr' else 0)
                    if v == 'pr' and 'pr' in QF:
                        xp = x[4:]
                        ex_s = float(QF['pr'][3][k][jj]) if (len(QF['pr']) > 2 and QF['pr'][2] is not None) else 0.0
                        ex_t = float(QF['pr'][3][target][i]) if (len(QF['pr']) > 2 and QF['pr'][2] is not None) else 0.0
                        c_pr = QF['pr'][2] if len(QF['pr']) > 2 else None
                        y = qdm_pr(xp, QF['pr'][0], QF['pr'][1], gs, float(Gt[i]), linear=qlinear, strength=qstrength, pr_corr=pr_corr, qtail=qtail, c=c_pr, ex_s=ex_s, ex_t=ex_t, smooth=qsmooth)
                        # preceding 4 days: use the same day-wise factor as the tail of the year (approx.)
                        x = torch.cat([x[:4] * (y[-4:] / xp[-4:].clamp(min=1e-6)).clamp(0, 10), y], 0)
                    elif v != 'pr' and v in QF:
                        mu_s = PT[v]['a'] + PT[v]['b'] * gs
                        x = mu_s + shift + qdm_t(x - mu_s, *QF[v], gs, float(Gt[i]))
                    elif v == 'pr' and prfac:
                        f = torch.exp(shift * pr_shrink).clamp(*prcap)
                        f = torch.cat([f[-4:], f], 0)
                        x = x * f
                    elif v != 'pr':
                        if var_scale:
                            mu = (PT[v]['a'] + PT[v]['b1'] * float(FC[k][jj, 0]) + PT[v]['b2'] * float(FC[k][jj, 1])) if pat_g == 'forc2' else PT[v]['a'] + PT[v]['b'] * gs
                            if quadratic:
                                mu = mu + PT[v]['c'] * (gs - 288.0)**2
                            if extra:
                                mu = mu + EP[v] * float(EX[k][jj])
                            if local_extra:
                                mu=mu+LP[v]*LXT[k][jj]
                            r = torch.exp(PT[v]['bs'] * (dG * var_shrink))
                            if center_std:
                                r = r * std_corr[v]
                            x = mu + shift * t_shrink + (x - mu) * r
                        else:
                            x = x + shift
                        if center:
                            x = x - correction[v]
                    fld[v].append(x)
            fld = {v: torch.stack(a) for v, a in fld.items()}
            if corrector is not None:
                fld = corrector(fld, float(Gt[i]), float(FC[target][i, 1]), n)
            if save_fields is not None:
                for v in ('tas', 'tasmax', 'tasmin'):
                    if v not in fld_acc:
                        fld_acc[v] = torch.zeros((n, C), dtype=torch.float32, device='cpu')
                    fld_acc[v] += fld[v][:, :n].sum(0).cpu()
            tas = fld['tas']; tx = torch.maximum(fld['tasmax'], tas); tn = torch.minimum(fld['tasmin'], tas)
            pr = fld['pr']
            prev = pr[:, :4] if i > 0 else None
            o = gidx.compute(tx[:, :n], tn[:, :n], tas[:, :n], pr[:, 4:4 + n], thr, prev)
            for kk in gidx.INDEX: out[kk][i] += o[kk].double().sum(0).cpu().numpy()
        Kc = len(idx)
        if Kc != K:
            for kk in gidx.INDEX: out[kk][i] *= K / Kc
            del fld, tas, tx, tn, pr, o
        if log and i % 20 == 0: print('year', i, round(time.time() - t0, 1), flush=True)
    if save_fields is not None:
        np.savez(save_fields, **{v: (fld_acc[v] / K).numpy().astype('f4') for v in ('tas', 'tasmax', 'tasmin')})
    return {k: (v / K).astype('f4') for k, v in out.items()}, Gt


def score(truth_, pred, per=False):
    mask = np.load(f'{ROOT}/landmask.npy').reshape(-1)[LAND]
    lat = np.linspace(-90, 90, 192)[LAND // 288]; cw = np.cos(np.deg2rad(lat))
    regions = np.unique(mask); res = {}
    for k in gidx.INDEX:
        gt = truth_[k].astype('f8'); p = pred[k].astype('f8')
        var = gt.var(0); valid = var > 1e-6
        r2 = 1 - ((gt - p) ** 2).mean(0) / np.maximum(var, 1e-6); nn = r2 / (2 - r2)
        vals = []
        for rc in regions:
            m = (mask == rc) & valid
            if m.any(): vals.append((nn[m] * cw[m]).sum() / cw[m].sum())
        res[k] = float(np.mean(vals))
    s = float(np.mean(list(res.values())))
    return (s, res) if per else s


def shared_resid(train, sigma=1.0):
    """Mean (over training SSPs) annual GMST residual of the ERF model vs year since 2015 (shared branch-point state)."""
    import gm
    G, _ = gm.fit_predict(train, taus=(5.0, 200.0), cols=(0, 1))
    r = np.mean([gmst(s) - G[s] for s in train], 0)
    return gaussian_filter1d(r, sigma, mode='nearest') if sigma > 0 else r


SEAS = [(0, 90), (90, 181), (181, 273), (273, 365)]
PR_EPS = 0.1


def fit_quant(train, FC, vars_=('pr',), linear=False, pr_extra=0.0, extra_kind='so2', qslope_boost=1.0, qhigh_boost=1.0, quant_month=False):
    """Per season/level/cell linear regression of daily quantiles (log(q+eps) for pr; monthly-mean anomaly for temps) on forcing-GMST."""
    keys = ['hist'] + train
    g = np.concatenate([FC[k].sum(1)[:np.load(f'{CL}/{k}_tas_q.npy', mmap_mode='r').shape[0]] for k in keys]); gc = g - g.mean()
    EX = None
    if pr_extra:
        EX, _ = fit_extra(train, FC, extra_kind)
        z = np.concatenate([EX[k] for k in keys]); z_denom = z @ z
    Q = {}
    for v in vars_:
        suffix = 'qm' if quant_month and v == 'pr' else 'q'
        q = np.concatenate([np.load(f'{CL}/{k}_{v}_{suffix}.npy') for k in keys]).astype('f8')
        if v == 'pr' and not linear: q = np.log(np.maximum(q, 0) + PR_EPS)
        b = np.einsum('y,yslc->slc', gc, q - q.mean(0)) / (gc @ gc)
        if v == 'pr' and (qslope_boost != 1.0 or qhigh_boost != 1.0):
            L = b.shape[1]
            mult = np.linspace(qslope_boost, qslope_boost * qhigh_boost, L)[None, :, None]
            b = b * mult
        a = q.mean(0) - b * g.mean()
        if v == 'pr' and pr_extra:
            c = np.einsum('y,yslc->slc', z, q - q.mean(0)) / z_denom
            Q[v] = (torch.from_numpy(a).float().to(DEV), torch.from_numpy(b).float().to(DEV), torch.from_numpy(c * pr_extra).float().to(DEV), EX)
        else:
            Q[v] = (torch.from_numpy(a).float().to(DEV), torch.from_numpy(b).float().to(DEV))
    return Q


def interp_knots(x, kx, ky):
    """x (D,C); kx,ky (L,C) with kx non-decreasing along L -> piecewise-linear ky(x) (constant beyond ends)."""
    xt = x.t().contiguous(); kxt = kx.t().contiguous(); kyt = ky.t().contiguous()
    L = kxt.shape[1]
    i = torch.searchsorted(kxt, xt).clamp(1, L - 1)
    x0 = torch.gather(kxt, 1, i - 1); x1 = torch.gather(kxt, 1, i)
    y0 = torch.gather(kyt, 1, i - 1); y1 = torch.gather(kyt, 1, i)
    w = ((xt - x0) / (x1 - x0).clamp(min=1e-6)).clamp(0, 1)
    return (y0 + w * (y1 - y0)).t()


def qdm_pr(x, a, b, gs, gt, mode='ratio', mfac=None, linear=False, strength=1.0, pr_corr=None, qtail=False, c=None, ex_s=0.0, ex_t=0.0, smooth=False):
    """x (365+4? , C) daily pr; seasonal quantile-delta mapping (multiplicative). x includes `off` leading days handled by caller."""
    out = torch.zeros_like(x)
    blocks = list(zip(np.r_[0,np.cumsum(LEN)[:-1]],np.cumsum(LEN))) if len(a) == 12 else SEAS
    centers = np.array([(s+e)/2 for s,e in blocks])
    days = np.arange(365)+.5
    for si, (s, e) in enumerate(blocks):
        if linear:
            qs = a[si] + b[si] * gs; qt = a[si] + b[si] * (gs + strength * (gt - gs))
            if c is not None:
                qs = qs + c[si] * ex_s; qt = qt + c[si] * ex_t
            if pr_corr is not None:
                qs = qs + pr_corr[si]
        else:
            qs = torch.exp(a[si] + b[si] * gs) - PR_EPS; qt = torch.exp(a[si] + b[si] * (gs + strength * (gt - gs))) - PR_EPS
        if qtail:
            z0 = torch.zeros_like(qs[:1])
            qs = torch.cat([z0, qs], 0); qt = torch.cat([z0, qt], 0)
        qs = torch.cummax(qs.clamp(min=0), 0).values
        r = (qt.clamp(min=0) + PR_EPS) / (qs + PR_EPS)
        if smooth:
            # Periodic linear interpolation of the *daily mapping*, never of indices.
            mid=centers[si]
            left=centers[si-1] if si else centers[-1]-365
            right=centers[si+1] if si+1<len(centers) else centers[0]+365
            dd=(days-mid+182.5)%365-182.5
            weight=np.where(dd<0,1+dd/(mid-left),1-dd/(right-mid)).clip(0,1)
            select=np.flatnonzero(weight>0)
            xx=x[select]
            out[select] += xx*interp_knots(xx,qs,r)*torch.tensor(weight[select,None],device=x.device,dtype=x.dtype)
        else:
            xx = x[s:e]
            out[s:e] = xx * interp_knots(xx, qs, r)
    return out


def fit_quadratic(train, FC, strength=1.0):
    """Quadratic native daily temperature means; curvature shrunk toward v5.
    Curvature fitted only from training-scenario monthly means, never index maps.
    """
    P = fit_patterns(train, gfun=lambda k: FC[k].sum(1))
    keys = ['hist'] + train
    g = np.concatenate([FC[k].sum(1) for k in keys])
    z = g - 288.0
    X = np.stack([np.ones_like(z), z, z*z], 1)
    inv = np.linalg.pinv(X)
    for v in ['tas', 'tasmax', 'tasmin']:
        m = np.concatenate([np.load(f'{CL}/{k}_{v}_stats.npz')['mean'] for k in keys]).astype('f8')
        B = np.einsum('jy,ymc->jmc', inv, m)
        a = month_to_day(B[0] - 288.0 * B[1]); b = month_to_day(B[1]); c = month_to_day(B[2])
        P[v]['a'] = (1-strength)*P[v]['a'] + strength*a
        P[v]['b'] = (1-strength)*P[v]['b'] + strength*b
        P[v]['c'] = strength*c
    return P


def fit_extra(train, FC, kind='so2'):
    """A forcing component orthogonalized to GMST on training rows only."""
    import gm
    rf = gm.raw_forcing(); keys = ['hist']+train
    X = {}
    for sc,f in rf.items():
        if kind == 'so2': e = gm.conv(gm.erf(f)[:,1],2.)
        elif kind == 'ghg': e = gm.erf(f)[:,0]
        elif kind == 'slow': e = gm.conv(gm.erf(f)[:,0],100.)
        else: raise ValueError(kind)
        X[sc] = e[82:] if sc == 'hist' else e[165:]
    gg = np.concatenate([FC[k].sum(1) for k in keys]); ex = np.concatenate([X[k] for k in keys])
    B = np.linalg.lstsq(np.c_[np.ones_like(gg),gg],ex,rcond=None)[0]
    X = {k:x-B[0]-B[1]*FC[k].sum(1) for k,x in X.items()}
    z = np.concatenate([X[k] for k in keys]); denom = z@z
    P = {}
    for v in ['tas','tasmax','tasmin']:
        m = np.concatenate([np.load(f'{CL}/{k}_{v}_stats.npz')['mean'] for k in keys]).astype('f8')
        b = np.einsum('y,ymc->mc',z,m)/denom
        P[v] = month_to_day(b)
    return X,P


def fit_local_extra(train, FC):
    """Local aerosol response, orthogonalized per cell against forced GMST.

    Only forcing inputs from excluded scenarios are accessed. Native coefficients
    are estimated from training monthly temperature means, not index targets.
    """
    import gm
    keys=['hist']+train
    raw={}
    for sc in ['hist','ssp126','ssp370','ssp585','ssp245']:
        fn={'hist':'hist_train_1932_2014','ssp245':'test_forcings_ssp245'}.get(sc,'train_'+sc)
        with xr.open_dataset(LITE+fn+'.nc') as ds:
            a=ds.SO2.isel(forcing_scenario=0).values.astype('f8')
        a=a.reshape(-1,12,12,18).mean(1).reshape(-1,216)/1e9
        raw[sc]=a
    coarse=(LAND//288//16)*18+(LAND%288//16)
    X={}
    for sc in raw:
        z=raw[sc] if sc=='hist' else np.concatenate([raw['hist'],raw[sc]])
        z=gm.conv(z,2.)
        X[sc]=(z[82:] if sc=='hist' else z[165:])[:,coarse]
    gg=np.concatenate([FC[k].sum(1) for k in keys]);x=np.concatenate([X[k] for k in keys])
    design=np.c_[np.ones(len(gg)),gg];beta=np.linalg.lstsq(design,x,rcond=None)[0]
    X={k:z-beta[0]-FC[k].sum(1)[:,None]*beta[1] for k,z in X.items()}
    z=np.concatenate([X[k] for k in keys]);denom=(z*z).sum(0)+1e-8
    P={}
    for v in ['tas','tasmax','tasmin']:
        m=np.concatenate([np.load(f'{CL}/{k}_{v}_stats.npz')['mean'] for k in keys]).astype('f8')
        P[v]=month_to_day(np.einsum('yc,ymc->mc',z,m)/denom)
    return X,P


def qdm_t(xa, a, b, gs, gt):
    """xa (365, C) temperature anomaly from monthly means; additive seasonal quantile delta."""
    out = torch.empty_like(xa)
    for si, (s, e) in enumerate(SEAS):
        qs = torch.cummax(a[si] + b[si] * gs, 0).values; d = b[si] * (gt - gs)
        xx = xa[s:e]
        out[s:e] = xx + interp_knots(xx, qs, d)
    return out
