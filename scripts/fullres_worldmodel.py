"""Full-res world-model TRAINING + EVALUATE — cluster (192x288, from cache).

The Phase-C world model (ConvLSTM temporal core) at full resolution:
teacher-forced window training from the fp16 scenario-pure cache, rollout-aware
model selection (RolloutMonitor), then the shared 86-year evaluate (streamed
autoregressive rollout -> zarr -> reversal -> indices -> submission parquet).

Scaling: --base-channels 128 (default) with DDP across the GPUs in
CUDA_VISIBLE_DEVICES (--devices 2 for two cards, the group's TA limit;
falls back to 1 when only one card is free). --max-days > 0 = cheap smoke.

Run (cluster):  bash scripts/cluster/run.sh wm --epochs 15 --devices 2
"""
import argparse
import gc
import json
import logging
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import xarray as xr

import climx_project  # noqa: F401  (vendor + env + compat patches)
from climx_project import paths, submission
from climx_project.cachebuild import open_hist_from_cache
from climx_project.data import FULL_PREFIX, daily_forcings
from climx_project.models.worldmodel import WorldModelEmulator
from climx_project.runners.base import set_seed

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
log = logging.getLogger("fullres_worldmodel")
logging.getLogger("httpx").setLevel(logging.WARNING)

CACHE_DIR = paths.CACHE_DIR
SCALING_JSON = paths.SCALING_PARAMS_FULL
CLIMATOLOGY = paths.CLIMATOLOGY_FULL
MODE_MARKER = paths.MODE_MARKER_FULL
SCENARIOS = ["ssp126", "ssp370", "ssp585"]
MODEL_PATH = paths.MODELS_DIR / "worldmodel_full"      # Lightning checkpoints
EMULATOR_PT = paths.MODELS_DIR / "worldmodel_full.pt"  # emulator.save() artifact
PRED_PATH = paths.PREDICTIONS_DIR / "worldmodel_full_predictions.zarr"
EVAL_JSON = paths.INDICES_DIR / "worldmodel_full_evaluation.json"


def stage(name, fn):
    t0 = time.time()
    log.info("=== %s ===", name)
    try:
        out = fn()
    except Exception as e:
        log.error("FAILED %s: %r", name, e)
        raise
    log.info("OK %s (%.1f min)", name, (time.time() - t0) / 60)
    return out


def pick_devices(requested):
    """Resolve CUDA_VISIBLE_DEVICES + free-memory check -> device count."""
    import torch
    if not torch.cuda.is_available():
        return 1
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    n_visible = len([v for v in visible.split(",") if v]) or torch.cuda.device_count()
    n = min(requested, n_visible)
    if n == 1:
        return 1
    free = torch.cuda.mem_get_info(1)[0] if n > 1 else 0
    # second card needs >= 40 GB free (b=128 with batch 16 ~ 20-30 GB peak)
    if torch.cuda.device_count() >= 2 and free > 40 * 2**30:
        log.info("2 GPUs: card0 free %.1f GB, card1 free %.1f GB",
                 torch.cuda.mem_get_info(0)[0] / 2**30, free / 2**30)
        return 2
    log.warning("second GPU has <40 GB free — falling back to 1 GPU")
    return 1


def extract_warm_start(cache_dir, year, tau):
    """Real (tau, 7, 192, 288) state ending just before `year` — the shared
    historical end state for 2015, or the real ssp370 state for the holdout."""
    scen = "ssp370" if year > 2015 else "ssp126"
    from climx_project.models.worldmodel import _CacheWindowDataset
    t_len = len(xr.open_zarr(sorted((cache_dir / f"X_{scen}").glob("*.zarr"))[0]
                              if (cache_dir / f"X_{scen}").is_dir()
                              else sorted(cache_dir.glob(f"X_*_{scen}.zarr"))[0]).time)
    # days (year - 2015)*365 - tau .. -1 within the scenario arrays; for the
    # 2015 warm start use the LAST tau days of 2014 = days -tau .. -1 of ssp126
    start = (year - 2015) * 365 - tau
    if start < 0:
        raise ValueError(f"warm start year {year} needs {tau} preceding days "
                         "inside the scenario cache")
    ds = _CacheWindowDataset(cache_dir, [scen],
                             {scen: np.arange(start, start + tau)}, tau)
    f0, h0, y0 = ds[0]
    return h0.numpy()  # (tau, 7, H, W) real states


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=16, help="per-GPU batch size")
    ap.add_argument("--base-channels", type=int, default=128)
    ap.add_argument("--tau", type=int, default=7)
    ap.add_argument("--learning-rate", type=float, default=1e-3)
    ap.add_argument("--devices", type=int, default=2, help="GPUs to use (TA limit 2)")
    ap.add_argument("--sample-step", type=int, default=3,
                    help="subsample training days (windows stay contiguous)")
    ap.add_argument("--scenarios", default=",".join(SCENARIOS))
    ap.add_argument("--max-days", type=int, default=0, help=">0 = smoke")
    ap.add_argument("--skip-evaluate", action="store_true")
    ap.add_argument("--load-model", default=None,
                    help="skip fit: evaluate with a saved worldmodel_full.pt")
    ap.add_argument("--logger", default="tensorboard",
                    choices=("tensorboard", "none"))
    args = ap.parse_args()

    paths.ensure_dirs()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    train_scenarios = [x.strip() for x in args.scenarios.split(",") if x.strip()]
    if not list(CACHE_DIR.glob("X_*.zarr")):
        raise FileNotFoundError(
            f"no cache stores in {CACHE_DIR} — build them with "
            "scripts/full_cache.py first (cluster: run.sh cache)")

    if not SCALING_JSON.exists():
        import shutil
        bundled = paths.PROJECT_ROOT / "assets" / "fullres_scaling_parameters.json"
        shutil.copy2(bundled, SCALING_JSON)
        MODE_MARKER.write_text("none")

    metadata = {
        "climatology_path": str(CLIMATOLOGY),
        "scaling_params_path": str(SCALING_JSON),
        "scaling_params": json.load(open(SCALING_JSON)),
        "stationarization_mode": "none",
    }

    model_params = dict(
        n_in=22, n_out=7, base_channels=args.base_channels,
        tau=args.tau, learning_rate=args.learning_rate,
        variable_weights=[1.0, 1.5, 0.5, 0.5, 1.5, 1.5, 1.5],
        pad_to=[192, 288], skip_connections=False,
        history_mask_prob=0.1, scheduled_sampling=0.25,
        ss_warmup_epochs=3, ss_ramp_epochs=7)
    emulator = WorldModelEmulator(model_params)
    if args.load_model:
        stage("load model", lambda: emulator.load(args.load_model))

    devices = pick_devices(args.devices)
    trainer_params = dict(
        max_epochs=args.epochs, batch_size=args.batch,
        # num_workers=0: workers re-fork every epoch from a process that
        # already has active dask/zarr threads -> deadlock at epoch 2
        # (observed: GPU0 busy / GPU1 idle forever). Inline loading keeps
        # the block-LRU reads in the main process.
        num_workers=0,
        sample_step=args.sample_step, scenarios=train_scenarios,
        max_days=args.max_days, accelerator="gpu", devices=devices,
        strategy="ddp" if devices > 1 else "auto",
        model_path=str(MODEL_PATH),
        rollout_monitor=True, rollout_days=60, rollout_patience=8,
        logger=False if args.logger == "none" else None)
    if args.logger == "tensorboard":
        from climx_project import monitoring
        from types import SimpleNamespace
        cfg = SimpleNamespace(backend="tensorboard",
                              name=f"worldmodel-full-e{args.epochs}-b{args.base_channels}",
                              offline=False, log_model=False, project="ClimX")
        trainer_params["logger"] = monitoring.build_logger(cfg)

    if not args.load_model:
        set_seed(42)
        stage(f"fit (cache 192x288, b={args.base_channels}, {devices} GPU)",
              lambda: emulator.fit(CACHE_DIR, None, trainer_params=trainer_params))
        emulator.save(str(EMULATOR_PT))

    gc.collect()
    import torch
    torch.cuda.empty_cache()

    if args.skip_evaluate:
        log.info("SKIP_EVALUATE — model saved (%s + checkpoints)", EMULATOR_PT)
        return

    # ---- evaluate: 86-year rollout -> indices -> submission ----
    from climx_project.fullres_eval import (compute_indices_eagerly,
                                            evaluate_pass1,
                                            open_hist_from_mount)
    raw_test = paths.FULL_DIR / f"{FULL_PREFIX}test_forcings_ssp245.nc"
    if not (raw_test.exists() and raw_test.stat().st_size > 1e9):
        raise FileNotFoundError(
            f"{raw_test} missing — run `python -m climx_project.data download-full`")
    hist = stage("open hist window", lambda: (
        open_hist_from_cache(CACHE_DIR) if list(CACHE_DIR.glob("hist_*.zarr"))
        else open_hist_from_mount([str(CACHE_DIR)], CACHE_DIR)))

    # warm start from the REAL end-of-2014 state (shared branch point)
    emulator.warm_start_states[2015] = stage(
        "extract 2015 warm start",
        lambda: extract_warm_start(CACHE_DIR, 2015, args.tau))

    stage("evaluate pass 1 (rollout + reversal + save)",
          lambda: evaluate_pass1(emulator, raw_test, metadata, PRED_PATH))
    _, indices_pred = stage(
        "evaluate pass 2 (indices from saved predictions)", lambda: emulator.evaluate(
            raw_test, metadata, results_path=EVAL_JSON,
            predictions_path=PRED_PATH, historical_data_path=hist,
            TARGET_VARIABLES=paths.TARGET_VARIABLES,
            LOAD_PREDICTIONS=True, compute_indices=True))
    indices_pred = stage("compute indices (one at a time)",
                         lambda: compute_indices_eagerly(indices_pred))
    del hist
    gc.collect()
    torch.cuda.empty_cache()

    out = stage("build submission parquet", lambda: submission.build_submission(
        indices_pred, name="submission_worldmodel_full.parquet"))
    log.info("FULLRES_WM_OK — %s", out)
    log.info("parquet verified: %s", submission.verify_parquet(out))


if __name__ == "__main__":
    main()
