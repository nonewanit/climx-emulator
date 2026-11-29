"""Run independent scenario holdouts and retain every candidate and its metrics."""
import sys, os, json, time
from pathlib import Path
import numpy as np
sys.path.insert(0, './v3')
import emu, gm
root = Path(emu.ROOT); (root / 'v6').mkdir(exist_ok=True)
target = sys.argv[1]; specs = json.loads(sys.argv[2])
train = [s for s in ['ssp126', 'ssp370', 'ssp585'] if s != target]
truth = emu.truth(target, emu.thresholds())
G, _ = gm.fit_predict(train, taus=(5.,200.), cols=(0,1))
Gt = G[target] + emu.shared_resid(train,1.) * np.exp(-np.arange(86)/3.)
for spec in specs:
    opts = spec.copy(); name = opts.pop('name'); t = time.time()
    config = dict(K=160,gmodel='erf',pat_g='forc1',select='hybrid',same_w=lambda i: .6*np.exp(-i/1.5),
                  qdm=('pr',),Gt_override=Gt,log=False)
    config.update(opts)
    pred, gt = emu.run(target,train,**config)
    score, per = emu.score(truth,pred,per=True)
    rec = dict(target=target,name=name,config=opts,score=score,per=per,seconds=time.time()-t,cells=emu.C)
    print(json.dumps(rec),flush=True)
    with (root/'v6/validation.jsonl').open('a') as f: f.write(json.dumps(rec)+'\n')
    np.savez(root/f'v6/{target}_{name}.npz',Gt=gt,**pred)
