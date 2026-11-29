"""GPU (torch) re-implementation of the 15 official ClimX indices (validated against
ClimX/src/indices_xclim.py with xclim 0.59.1 in check_gidx.py).
Arrays: (B, D, C) = (batch of realizations/years, days in year, cells). Temperatures K, pr mm/day."""
import torch

K0 = 273.15
INDEX = ['TXx', 'TNn', 'SU', 'TR', 'FD', 'ID', 'WSDI', 'CSDI', 'GSL', 'Rx5day', 'CDD', 'CWD', 'R95p', 'R10mm', 'SDII']


def run_lengths(mask):
    """mask (B,D,C) bool -> total length of the run each True day belongs to (0 where False)."""
    D = mask.shape[1]
    day = torch.arange(1, D + 1, device=mask.device, dtype=torch.int32)[None, :, None]
    fwd = day - torch.cummax(torch.where(mask, 0, day), dim=1).values
    rev = mask.flip(1)
    bwd = (day - torch.cummax(torch.where(rev, 0, day), dim=1).values).flip(1)
    return torch.where(mask, fwd + bwd - 1, 0)


def longest_run(mask):
    day = torch.arange(1, mask.shape[1] + 1, device=mask.device, dtype=torch.int32)[None, :, None]
    return (day - torch.cummax(torch.where(mask, 0, day), dim=1).values).amax(1).float()


def windowed_run_count(mask, w):
    tot = run_lengths(mask)
    return (tot >= w).sum(1).float()


def first_run_start(mask, w):
    """index of first day starting a run of >= w True values; -1 if none."""
    B, D, C = mask.shape
    m = mask.to(torch.int16)
    cs = torch.cat([torch.zeros((B, 1, C), dtype=torch.int16, device=m.device), torch.cumsum(m, 1, dtype=torch.int16)], 1)
    full = (cs[:, w:] - cs[:, :-w]) == w            # (B, D-w+1, C) window starting at d all True
    has = full.any(1)
    idx = torch.argmax(full.to(torch.int8), 1)
    return torch.where(has, idx, torch.full_like(idx, -1))


def gsl(tas, thresh=K0 + 5.0, window=6, mid=181):
    B, D, C = tas.shape
    over = tas >= thresh
    d = torch.arange(D, device=tas.device).view(1, D, 1)
    m1 = over & (d < mid + window - 1)
    beg = first_run_start(m1, window)
    m2 = (~over) & (d >= mid) & (d >= beg.clamp(min=0).unsqueeze(1))
    end = first_run_start(m2, window)
    L = torch.where(end >= 0, end - beg, D - beg)
    return torch.where(beg < 0, torch.zeros_like(L), L).float()


def compute(tx, tn, tg, pr, thr, pr_prev=None):
    """Annual indices for a batch of single years. thr: dict tx90, tn10, pr95 each (D,C).
    pr_prev: (B,4,C) the 4 days preceding each year (for the continuous Rx5day rolling sum) or None."""
    D = tx.shape[1]
    o = {}
    o['TXx'] = tx.amax(1)
    o['TNn'] = tn.amin(1)
    o['SU'] = (tx > K0 + 25).sum(1).float()
    o['TR'] = (tn > K0 + 20).sum(1).float()
    o['FD'] = (tn < K0).sum(1).float()
    o['ID'] = (tx < K0).sum(1).float()
    o['WSDI'] = windowed_run_count(tx > thr['tx90'][:D], 6)
    o['CSDI'] = windowed_run_count(tn < thr['tn10'][:D], 6)
    o['GSL'] = gsl(tg)
    p = pr.double()
    if pr_prev is not None:
        p = torch.cat([pr_prev.double(), p], 1)
    cs = torch.cat([torch.zeros_like(p[:, :1]), torch.cumsum(p, 1)], 1)
    o['Rx5day'] = (cs[:, 5:] - cs[:, :-5]).amax(1).float()
    o['CDD'] = longest_run(pr < 1.0)
    o['CWD'] = longest_run(pr >= 1.0)
    o['R95p'] = torch.where(pr > thr['pr95'][:D], pr, torch.zeros_like(pr)).double().sum(1).float()
    o['R10mm'] = (pr >= 10.0).sum(1).float()
    wet = pr >= 1.0
    n = wet.sum(1)
    s = torch.where(wet, pr, torch.zeros_like(pr)).double().sum(1)
    o['SDII'] = torch.where(n > 0, s / n.clamp(min=1), torch.zeros_like(s)).float()
    return o


def pct_doy(x, q, window=5):
    """x: (Y*365, C) continuous base-period daily series (float). xclim percentile_doy:
    centred rolling window (min_periods=1, truncated at series edges), Hyndman-Fan type 8 (alpha=beta=1/3)."""
    T, C = x.shape
    Y = T // 365
    h = window // 2
    out = torch.empty((365, C), dtype=torch.float32, device=x.device)
    tt = torch.arange(T, device=x.device)
    p = q / 100.0
    for d in range(365):
        idx = (torch.arange(Y, device=x.device) * 365 + d).view(-1, 1) + torch.arange(-h, h + 1, device=x.device).view(1, -1)
        idx = idx.reshape(-1)
        idx = idx[(idx >= 0) & (idx < T)]
        s = torch.sort(x[idx].double(), 0).values
        n = s.shape[0]
        hpos = (n + 1.0 / 3) * p + 1.0 / 3          # 1-based
        lo = int(min(max(int(torch.floor(torch.tensor(hpos))), 1), n))
        hi = min(lo + 1, n)
        frac = hpos - lo
        frac = min(max(frac, 0.0), 1.0)
        out[d] = (s[lo - 1] + frac * (s[hi - 1] - s[lo - 1])).float()
    return out
