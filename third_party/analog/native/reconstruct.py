"""Reconstruct the v9 forced fields on the training scenarios (oracle GMST).

Runs the exact session9 config with oracle=True (truth's smoothed GMST) so the
member-mean fields are the emulator's best reconstruction of the forced
component. Saves {ROOT}/fields/fields_{sc}.npz: tas/tasmax/tasmin
(nyears, 365, 27871) float32. Training targets for the NN corrector:
    delta = real_field (cache) - reconstructed field.
"""
import os, sys, json, time
import numpy as np

ROOT = "/workspace/groups/grp15/nb-research/analog_out/climx_source"
os.environ["CLIMX_ROOT"] = ROOT
os.environ["CLIMX_LITE"] = "/workspace/groups/grp15/climx-emulator/data/lite"
sys.path.insert(0, ROOT + "/v3")
import emu  # noqa: E402

TRAIN = ["ssp126", "ssp585"]
cfg = json.loads(open(ROOT + "/candidate9.json").read())
os.makedirs(ROOT + "/fields", exist_ok=True)

for sc in ["hist", "ssp126", "ssp585"]:
    out = f"{ROOT}/fields/fields_{sc}.npz"
    if os.path.exists(out):
        print("skip", sc, "(exists)")
        continue
    ny = 83 if sc == "hist" else 86
    config = dict(K=64, batch=16, gmodel="erf", pat_g="forc1", select="hybrid",
                  same_w=lambda i: .6 * np.exp(-i / 1.5), qdm=("pr",),
                  oracle=True, log=True, save_fields=out, nyears=ny)
    config.update(cfg)
    t = time.time()
    emu.run(sc, TRAIN, **config)
    print(f"reconstruct done {sc} ({time.time() - t:.0f}s)", flush=True)
