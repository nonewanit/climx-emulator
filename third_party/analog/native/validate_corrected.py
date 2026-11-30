"""Gate the NN corrector: v9 config + corrector on the ssp370 holdout.

Expects corrector_net.pt + mu0.npz (from train_corrector.py). Prints the
JSON record like validate6. Adopt the corrector only if score > 0.180326 + 0.01.
"""
import os, sys, json, time
import numpy as np

ROOT = "/workspace/groups/grp15/nb-research/analog_out/climx_source"
os.environ["CLIMX_ROOT"] = ROOT
os.environ["CLIMX_LITE"] = "/workspace/groups/grp15/climx-emulator/data/lite"
sys.path.insert(0, ROOT + "/v3")
sys.path.insert(0, ROOT)
import emu, gidx, gm  # noqa: E402
from nn_corrector import make_corrector  # noqa: E402

train = ["ssp126", "ssp585"]
target = "ssp370"
truth = emu.truth(target, emu.thresholds())
G, _ = gm.fit_predict(train, taus=(5.0, 200.0), cols=(0, 1))
Gt = G[target] + emu.shared_resid(train, 1.0) * np.exp(-np.arange(86) / 3.0)

cfg = json.loads(open(f"{ROOT}/candidate9.json").read())
config = dict(K=160, gmodel="erf", pat_g="forc1", select="hybrid",
              same_w=lambda i: .6 * np.exp(-i / 1.5), qdm=("pr",),
              Gt_override=Gt, log=True,
              corrector=make_corrector(f"{ROOT}/corrector_net.pt", f"{ROOT}/mu0.npz"))
config.update(cfg)

t = time.time()
pred, gt = emu.run(target, train, **config)
score, per = emu.score(truth, pred, per=True)
rec = dict(target=target, name="v9+nn-coldtail", score=score, per=per,
           seconds=time.time() - t, cells=emu.C)
print(json.dumps(rec), flush=True)
print(f"baseline v9: 0.180326 | corrected: {score:.6f} | delta: {score - 0.180326:+.6f}", flush=True)
