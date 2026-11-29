"""Per scenario-year, per season block (JFM/AMJ/JAS/OND), per cell: quantiles of daily fields.
temps: anomalies from the year's own monthly means (shape change only); pr: raw mm/day."""
import sys, os, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import emu
LV = {'t': [0.02, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.98], 'pr': [0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.995]}
SEAS = [(0, 90), (90, 181), (181, 273), (273, 365)]
def qs(x, lv):  # x (D, C) torch -> (L, C)
    return torch.quantile(x, torch.tensor(lv, device=x.device, dtype=x.dtype), dim=0)
for k in sys.argv[1].split(','):
    for v in emu.VARS:
        out = f'{emu.CL}/{k}_{v}_q.npy'
        if os.path.exists(out): continue
        a = np.load(f'{emu.CL}/{k}_{v}.npy', mmap_mode='r'); st = np.load(f'{emu.CL}/{k}_{v}_stats.npz')['mean']
        Y = st.shape[0]; lv = LV['pr'] if v == 'pr' else LV['t']
        R = np.zeros((Y, 4, len(lv), emu.C), 'f4')
        for y in range(Y):
            x = torch.from_numpy(np.array(a[y * 365:(y + 1) * 365])).cuda().float()
            if v != 'pr':
                x = x * 0.01
                x = x - torch.from_numpy(emu.month_to_day(st[y])).cuda()[:x.shape[0]]
            for si, (s, e) in enumerate(SEAS):
                xx = x[s:min(e, x.shape[0])]
                R[y, si] = qs(xx, lv).cpu().numpy()
        np.save(out, R); print(k, v, R.shape, flush=True)
