"""Frozen session-9 configuration selected exclusively on scenario holdouts."""
import sys,json,os,numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'v3'))
import emu,gm
root=Path(emu.ROOT);(root/'v9').mkdir(exist_ok=True)
cfg=json.loads((Path(__file__).resolve().parent/'candidate9.json').read_text())
train=['ssp126','ssp370','ssp585'];G,beta=gm.fit_predict(train,taus=(5.,200.),cols=(0,1))
Gt=G['ssp245']+emu.shared_resid(train,1.)*np.exp(-np.arange(86)/3.)
config=dict(K=160,gmodel='erf',pat_g='forc1',select='hybrid',same_w=lambda i:.6*np.exp(-i/1.5),qdm=('pr',),Gt_override=Gt)
config.update(cfg)
pred,gt=emu.run('ssp245',train,**config)
np.savez(root/f'v9/final9_{emu.DOMAIN}.npz',cells=emu.LAND,Gt=gt,**pred)
np.save(root/'v9/gmst_beta.npy',beta)
print('Final session9 complete',emu.DOMAIN,flush=True)
