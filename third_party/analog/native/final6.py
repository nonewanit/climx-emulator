"""Frozen v7 configuration, selected by training-scenario LOSO only."""
import sys, os, numpy as np
from pathlib import Path
sys.path.insert(0, './v3')
import emu, gm
Path(f'{emu.ROOT}/v7').mkdir(exist_ok=True)
train = ['ssp126','ssp370','ssp585']
G, beta = gm.fit_predict(train, taus=(5.,200.), cols=(0,1))
Gt = G['ssp245'] + emu.shared_resid(train,1.) * np.exp(-np.arange(86)/3.)
pred, Gt = emu.run('ssp245', train, K=160, gmodel='erf', pat_g='forc1', select='hybrid',
                   same_w=lambda i:.6*np.exp(-i/1.5), qdm=('pr',), Gt_override=Gt,
                   center=.5, qlinear=True, t_shrink=.9, extra=.5, extra_kind='so2',
                   pr_center=.5, pr_extra=.3, fix_ex_center=True, qstrength=.8, w_tau=1.5)
np.savez(f'{emu.ROOT}/v7/final7_{emu.DOMAIN}.npz',cells=emu.LAND,Gt=Gt,**pred)
np.save(f'{emu.ROOT}/v7/gmst_beta.npy',beta)
print('Final v7 complete:',emu.DOMAIN)
