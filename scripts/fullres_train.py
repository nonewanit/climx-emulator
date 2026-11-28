"""Full-res U-Net TRAINING — cluster (default) or Kaggle GPU session.

TWO MODES:
  1. Default (build-in-session): raw files come from CLIMX_FULL_DIR
     (populated by `python -m climx_project.data download-full`; on Kaggle
     from the attached input dataset `dtdoww/climx-full-resolution-data` with
     --download-missing) and the whole cache is built first (~2-5 h).
  2. --from-cache (recommended): use the cache built by
     scripts/full_cache.py. On the cluster the stores already live in
     CLIMX_CACHE_DIR (no copy); on Kaggle set CLIMX_CACHE_INPUT_DIRS to the
     attached private-dataset mount dirs (colon-separated) and the files are
     plain-copied to /tmp (~30-40 min). The raw 171 GB input is NOT needed
     except the 1.4 GB test forcings for the evaluate.

Run:  %run scripts/fullres_train.py [--subsample 3] [--epochs 2] [--batch 16]
      (cluster: bash scripts/cluster/run.sh train --epochs 5)
"""

import argparse
import json
import logging
import os
import shutil
import subprocess
import time
from pathlib import Path

import xarray as xr

import climx_project  # noqa: F401  (vendor + env + compat patches)
from climx_project import paths, submission
from climx_project.cachebuild import (
    copy_datasets_to_cache, open_hist_from_cache, write_cache_x, write_cache_y,
    write_hist_window)
from climx_project.cacheio import zarr_fp16_encoding
from climx_project.data import (
    FULL_PREFIX, HF_MIRROR, HF_REPO, _curl_download, daily_forcings,
    open_full_datasets_local)
from climx_project.models.unet import UNetEmulator
from climx_project.runners.base import set_seed
from src.data_preprocessing.preprocessing import preprocess_train

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
log = logging.getLogger("fullres_train")
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("huggingface_hub").setLevel(logging.WARNING)

CACHE_DIR = paths.CACHE_DIR
SCALING_JSON = paths.SCALING_PARAMS_FULL
CLIMATOLOGY = paths.CLIMATOLOGY_FULL
MODE_MARKER = paths.MODE_MARKER_FULL
BUNDLED_SCALING = paths.PROJECT_ROOT / "assets" / "fullres_scaling_parameters.json"
SCENARIOS = ["ssp126", "ssp370", "ssp585"]
RAW_TMP = Path(os.environ.get("CLIMX_RAW_TMP_DIR", "/tmp/raw_full"))  # Kaggle legacy
MODEL_PATH = paths.MODELS_DIR / "full_unet"           # Lightning checkpoints
EMULATOR_PT = paths.MODELS_DIR / "full_unet.pt"       # emulator.save() artifact
PRED_PATH = paths.PREDICTIONS_DIR / "full_unet_predictions.zarr"
EVAL_JSON = paths.INDICES_DIR / "full_unet_evaluation.json"

_CHUNKS = {"time": 365, "time_month": 24, "time_year": -1, "lat": -1, "lon": -1}
_HIST_CHUNKS = {"time": 3650, "time_month": 24, "time_year": -1, "lat": -1, "lon": -1}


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


def find_full_dir() -> Path:
    """Raw full-data directory: CLIMX_FULL_DIR > Kaggle mount > paths.FULL_DIR.

    Never globs /kaggle/input unless it exists (it raises off-Kaggle; the old
    eager-default bug made this function run even when CLIMX_FULL_DIR was set).
    """
    import pathlib
    env = os.environ.get("CLIMX_FULL_DIR")
    if env:
        return Path(env)
    kaggle_root = pathlib.Path("/kaggle/input")
    default = kaggle_root / "datasets/dtdoww/climx-full-resolution-data"
    if default.is_dir():
        return default
    if kaggle_root.is_dir():
        hits = list(kaggle_root.rglob(f"{FULL_PREFIX}train_ssp126.nc"))
        if hits:
            return hits[0].parent
    if not any(paths.FULL_DIR.glob("*.nc")):
        raise FileNotFoundError(
            f"full-res files not found in {paths.FULL_DIR} — run "
            "`python -m climx_project.data download-full` (or set "
            "CLIMX_FULL_DIR to a directory holding the six 192x288 NetCDFs).")
    return paths.FULL_DIR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subsample", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--base-channels", type=int, default=64)
    ap.add_argument("--learning-rate", type=float, default=1e-3)
    ap.add_argument("--skip-connections", type=int, default=1, choices=(0, 1))
    ap.add_argument("--scenarios", default=",".join(SCENARIOS),
                    help="comma-separated scenarios to train on (the session "
                         "storage quota ~57.6 GiB can't hold the full x1 cache "
                         "- one scenario ~24 GB + hist ~11 GB fits)")
    ap.add_argument("--load-model", default=None,
                    help="path to a saved full_unet.pt or Lightning .ckpt — "
                         "skip the fit and evaluate with this model")
    ap.add_argument("--finetune", action="store_true",
                    help="with --load-model: CONTINUE training the loaded "
                         "weights on --scenarios (multi-scenario curriculum "
                         "across sessions: ssp370 -> ssp126 -> ssp585)")
    ap.add_argument("--skip-evaluate", action="store_true",
                    help="fit-only: skip the ~2.5h 86-year evaluate + "
                         "submission build (for curriculum sessions; "
                         "evaluate in the final session)")
    ap.add_argument("--max-days", type=int, default=0,
                    help=">0 = smoke: truncate training days per scenario")
    ap.add_argument("--patience", type=int, default=8,
                    help="early-stopping patience on val_loss (the default 3 "
                         "stops long runs before the variance opens up)")
    ap.add_argument("--logger", default="tensorboard",
                    choices=("wandb", "tensorboard", "none"),
                    help="training logger backend; wandb needs WANDB_API_KEY "
                         "in the environment (Kaggle notebook Secret), and "
                         "falls back to offline mode without it")
    ap.add_argument("--wandb-project", default="ClimX")
    ap.add_argument("--wandb-entity",
                    default=os.environ.get("WANDB_ENTITY",
                                           "nonewanit-tsinghua-university"))
    ap.add_argument("--download-missing", action="store_true",
                    help="download raw files missing from CLIMX_FULL_DIR from "
                         "the HF mirror (Kaggle legacy; on the cluster prefer "
                         "`python -m climx_project.data download-full`)")
    ap.add_argument("--build-x-test", action="store_true",
                    help="build X_test.nc (~35 GB, ~1 h) in build mode — "
                         "never consumed by the evaluate (it re-preprocesses "
                         "test forcings chunk-wise), so off by default")
    ap.add_argument("--free-cache-after-train", action="store_true",
                    help="delete X_*/y_* scenario stores after fit (Kaggle's "
                         "storage-quota workaround; off on the cluster so the "
                         "cache survives for holdout/finetune)")
    args = ap.parse_args()

    paths.ensure_dirs()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    full_dir = find_full_dir()
    log.info("full-res data dir: %s", full_dir)
    log.info("disk:\n%s", subprocess.run(["df", "-h", str(CACHE_DIR), str(full_dir)],
                                         capture_output=True, text=True).stdout)

    from_cache_dirs = [d for d in os.environ.get("CLIMX_CACHE_INPUT_DIRS", "").split(":") if d]
    if not from_cache_dirs and list(CACHE_DIR.glob("X_*.zarr")):
        from_cache_dirs = [str(CACHE_DIR)]  # cluster default: stores already local
    train_scenarios = [x.strip() for x in args.scenarios.split(",") if x.strip()]
    mode = "none"

    def _metadata_for():
        return {
            "climatology_path": str(CLIMATOLOGY),
            "scaling_params_path": str(SCALING_JSON),
            "scaling_params": json.load(open(SCALING_JSON)),
            "stationarization_mode": mode,
        }

    if from_cache_dirs:
        # ---------- from-cache mode: use prebuilt stores, no slow reads ----------
        log.info("from-cache mode: %s", from_cache_dirs)
        if not SCALING_JSON.exists() and BUNDLED_SCALING.exists():
            SCALING_JSON.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(BUNDLED_SCALING, SCALING_JSON)
            MODE_MARKER.write_text("none")
        # The evaluate needs: the raw test forcings (1.4 GB, from
        # CLIMX_FULL_DIR) and the hist window (from the local stores, or
        # extracted from the mount packages on Kaggle). X_test.nc and the
        # hist packages are NOT copied: the 86-year submission makes the
        # preprocessed X_test ~152 GB, so the forcings are transformed
        # lazily per predict chunk instead.
        if from_cache_dirs == [str(CACHE_DIR)]:
            log.info("cache stores already local in %s — skipping copy", CACHE_DIR)
        elif args.load_model and not args.finetune:
            stage("copy cache datasets to /tmp",
                  lambda: copy_datasets_to_cache(from_cache_dirs, CACHE_DIR,
                                                 only_scenarios=[],
                                                 skip_x_test=True, skip_hist=True))
        else:
            stage("copy cache datasets to /tmp",
                  lambda: copy_datasets_to_cache(from_cache_dirs, CACHE_DIR,
                                                 only_scenarios=train_scenarios,
                                                 skip_x_test=True, skip_hist=True))
        metadata_test = _metadata_for()
        ds = None
    else:
        # ---------- build-in-session mode ----------
        # Cluster: raw files already live in CLIMX_FULL_DIR (or a custom
        # CLIMX_FULL_DIR) — read in place.
        # Kaggle: the mount reads at ~26 MB/s, so localize the files to /tmp
        # first — HF download (--download-missing) with mount-copy fallback.
        if str(full_dir).startswith("/kaggle/input"):
            RAW_TMP.mkdir(parents=True, exist_ok=True)
            for n in ("hist_train_1850_1931", "hist_train_1932_2014",
                      "train_ssp126", "train_ssp370", "train_ssp585",
                      "test_forcings_ssp245"):
                dst = RAW_TMP / f"{FULL_PREFIX}{n}.nc"
                if dst.exists() and dst.stat().st_size > 1e9:
                    continue
                if args.download_missing:
                    try:
                        _curl_download(
                            f"{HF_MIRROR}/datasets/{HF_REPO}/resolve/main/full/"
                            f"{FULL_PREFIX}{n}.nc", dst, min_bytes=1_000_000_000)
                    except Exception as e:
                        log.warning("hf-mirror download failed (%s) — mount copy fallback", e)
                        shutil.copy2(full_dir / f"{FULL_PREFIX}{n}.nc", dst)
                else:
                    log.info("copy %s from mount", f"{FULL_PREFIX}{n}.nc")
                    shutil.copy2(full_dir / f"{FULL_PREFIX}{n}.nc", dst)
            full_dir = RAW_TMP
        log.info("full-res data dir: %s", full_dir)
        ds = stage("open local full-res datasets", lambda: open_full_datasets_local(
            full_dir, scenarios=SCENARIOS))
        log.info("hist: %s | train: %s", dict(ds.hist.sizes), dict(ds.train.sizes))
        ds.hist = ds.hist.chunk(_HIST_CHUNKS)
        ds.train = ds.train.chunk(_CHUNKS)
        ds.hist = daily_forcings(ds.hist)

        if not SCALING_JSON.exists() and BUNDLED_SCALING.exists():
            log.info("using repo-bundled scaling params (%s)", BUNDLED_SCALING)
            SCALING_JSON.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(BUNDLED_SCALING, SCALING_JSON)
            MODE_MARKER.write_text("none")

        ds.test_forcings = ds.test_forcings.sel(time=slice("2081-01-01", "2101-01-01"))
        if args.build_x_test:
            X_TEST_NC = CACHE_DIR / "X_test.nc"
            if X_TEST_NC.exists():
                try:
                    X_test = xr.open_dataset(X_TEST_NC, chunks={"time": 512, "lat": -1, "lon": -1})
                    _ = dict(X_test.sizes)
                    metadata_test = _metadata_for()
                except Exception:
                    log.warning("X_test.nc is corrupt — removing and redoing")
                    X_TEST_NC.unlink()
            if not X_TEST_NC.exists():
                if mode == "none" and not CLIMATOLOGY.exists():
                    xr.Dataset().to_netcdf(CLIMATOLOGY)
                from climx_project.preprocess import _save_chunked
                from src.data_preprocessing.preprocessing import preprocess_test
                X_test, metadata_test = stage(
                    "preprocess_test (SSP2-4.5 forcings)", lambda: preprocess_test(
                        ds, preprocessing_path=paths.PREPROCESSING_DIR_FULL, version="full",
                        scaling_params_path=SCALING_JSON, load_into_memory=False,
                        stationarization_mode=mode))
                metadata_test["stationarization_mode"] = mode
                X_test = X_test.astype("float32")  # netCDF4 has no float16; f4 still halves the float64 bloat
                encoding = {v: {"zlib": False, "_FillValue": None} for v in X_test.data_vars}
                _save_chunked(X_test, X_TEST_NC, encoding=encoding)
            log.info("X_test: %s", dict(X_test.sizes))
        else:
            # X_test.nc is never consumed by the evaluate (test forcings are
            # re-preprocessed chunk-wise); metadata is all it needs.
            metadata_test = _metadata_for()

        ds.train = ds.train.isel(time=slice(0, None, args.subsample))
        X_scaled, _, _ = stage("pass B: lazy scaled fields", lambda: preprocess_train(
            ds, preprocessing_path=paths.PREPROCESSING_DIR_FULL, version="full",
            scaling_params_path=SCALING_JSON, load_into_memory=False,
            stationarization_mode=mode))

        ENCODING = zarr_fp16_encoding()
        write_cache_x(X_scaled, CACHE_DIR, SCENARIOS, ENCODING)
        write_cache_y(full_dir, CACHE_DIR, SCENARIOS, ENCODING, SCALING_JSON)
        # The evaluate's hist window (Kaggle one-shots got it from the extras
        # dataset; build mode must write its own).
        stage("write hist window (1961-1990)", lambda: write_hist_window(
            ds.hist, CACHE_DIR, ENCODING))

    # ---------- fit (shared) ----------
    # Training logger (W&B cloud on Kaggle via the notebook Secret; offline
    # fallback without a key). Built once here so fit() gets it either way.
    train_logger = None
    if args.logger != "none":
        from climx_project import monitoring

        class _LoggerCfg:
            pass

        cfg = _LoggerCfg()
        cfg.backend = args.logger
        cfg.project = args.wandb_project
        cfg.entity = args.wandb_entity
        cfg.name = f"fullres-unet-{','.join(train_scenarios)}-e{args.epochs}-b{args.batch}"
        cfg.offline = False
        train_logger = monitoring.build_logger(cfg)
        log.info("training logger: %s", type(train_logger).__name__)

    if args.load_model:
        emulator = UNetEmulator(dict(
            n_in=22, n_out=7, base_channels=args.base_channels,
            learning_rate=args.learning_rate,
            variable_weights=[1.0, 1.5, 0.5, 0.5, 1.5, 1.5, 1.5],
            pad_to=[192, 288], skip_connections=bool(args.skip_connections)))
        if str(args.load_model).endswith(".ckpt"):
            # Lightning periodic/best snapshot — different format from
            # emulator.save's .pt. Rebuild the channel order from the mount
            # packages (or the unpacked stores when the fit ran here).
            from climx_project.models.unet import (TARGET_VARIABLE_ORDER,
                                                   UNetModule)
            emulator.model = UNetModule.load_from_checkpoint(args.load_model)
            names = None
            for d in from_cache_dirs:
                pkgs = sorted(Path(d).glob("X_*_ssp370.zarr.zarrpkg"))
                if pkgs:
                    names = [p.name.split("_", 1)[1].rsplit("_", 1)[0]
                             for p in pkgs]
                    break
            if not names:
                names = [p.name.split("_", 1)[1].rsplit("_", 1)[0]
                         for p in sorted(CACHE_DIR.glob("X_*_ssp370.zarr"))]
            if not names:
                raise FileNotFoundError(
                    "cannot derive the channel order for this ckpt — no "
                    "X_*_ssp370 stores in the mounts or CACHE_DIR")
            emulator.feature_vars = names
            emulator.target_vars = list(TARGET_VARIABLE_ORDER)
            log.info("loaded ckpt with feature_vars=%s", names)
        else:
            stage("load model", lambda: emulator.load(args.load_model))
        import torch
        if torch.cuda.is_available():
            emulator.model = emulator.model.to("cuda")
            log.info("model moved to GPU")
        if args.finetune:
            log.info("FINETUNE: continuing %s on %s", args.load_model,
                     train_scenarios)
        else:
            log.info("fit SKIPPED — evaluating %s", args.load_model)
    else:
        set_seed(42)
        emulator = UNetEmulator(dict(
            n_in=22, n_out=7, base_channels=args.base_channels,
            learning_rate=args.learning_rate,
            variable_weights=[1.0, 1.5, 0.5, 0.5, 1.5, 1.5, 1.5],
            pad_to=[192, 288], skip_connections=bool(args.skip_connections)))
    if not args.load_model or args.finetune:
        set_seed(42)
        stage("fit (cache, 192x288)", lambda: emulator.fit(
            CACHE_DIR, None, trainer_params=dict(
                max_epochs=args.epochs, batch_size=args.batch, num_workers=2,
                sample_step=1, scenarios=train_scenarios, max_days=args.max_days,
                early_stop_patience=args.patience,
                accelerator="auto", devices=1,
                model_path=str(MODEL_PATH),
                logger=train_logger if train_logger else False)))
        emulator.save(str(EMULATOR_PT))
        # The scenario stores are dead weight after training — on Kaggle free
        # the storage quota before the evaluate (opt-in; the cluster keeps
        # the cache for holdout/finetune).
        if args.free_cache_after_train:
            for dead in list(CACHE_DIR.glob("X_*.zarr")) + list(CACHE_DIR.glob("y_*.zarr")):
                shutil.rmtree(dead)
    # Free the training-side + GPU memory before the evaluate: predict
    # accumulates ~12 GB of predictions and the reversal copies it; the GPU
    # training arena otherwise lingers and the forward OOMs.
    import gc, torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if args.skip_evaluate:
        log.info("SKIP_EVALUATE — model saved (%s + %s checkpoints); "
                 "evaluate in a later session with --load-model (no --finetune)",
                 EMULATOR_PT, MODEL_PATH)
        return

    # ---------- evaluate (86-year submission) ----------
    # The submission wants the indices over the FULL 2015-2100 span
    # (86 yearly values x grid — verified against sample_submission). The
    # preprocessed X_test for that span would be ~152 GB, so the test
    # forcings are transformed lazily per predict chunk.
    from climx_project.fullres_eval import (compute_indices_eagerly,
                                            evaluate_pass1,
                                            open_hist_from_mount)
    raw_test = full_dir / f"{FULL_PREFIX}test_forcings_ssp245.nc"
    if not (raw_test.exists() and raw_test.stat().st_size > 1e9):
        # Kaggle legacy: keep a /tmp copy (mount reads are slow); on the
        # cluster the file lives in CLIMX_FULL_DIR.
        local = RAW_TMP / raw_test.name
        if local.exists() and local.stat().st_size > 1e9:
            raw_test = local
        elif args.download_missing:
            _curl_download(f"{HF_MIRROR}/datasets/{HF_REPO}/resolve/main/full/"
                           f"{raw_test.name}", local, min_bytes=1_000_000_000)
            raw_test = local
        else:
            raise FileNotFoundError(
                f"{raw_test} missing — run `python -m climx_project.data "
                "download-full` (or pass --download-missing to fetch this "
                "one file from the HF mirror)")
    stage("evaluate pass 1 (predict + reversal + save, fp16)",
          lambda: evaluate_pass1(emulator, raw_test, metadata_test, PRED_PATH))
    X_test = raw_test  # pass 2 loads the saved predictions; X_test is unused
    hist = stage("open hist window", lambda: (
        open_hist_from_cache(CACHE_DIR) if list(CACHE_DIR.glob("hist_*.zarr"))
        else open_hist_from_mount(from_cache_dirs, CACHE_DIR)))
    _, indices_pred = stage(
        "evaluate pass 2 (indices from saved predictions)", lambda: emulator.evaluate(
            X_test, metadata_test,
            results_path=EVAL_JSON,
            predictions_path=PRED_PATH,
            historical_data_path=hist, TARGET_VARIABLES=paths.TARGET_VARIABLES,
            LOAD_PREDICTIONS=True, compute_indices=True))
    # The 15 indices come back as lazy dask graphs over the prediction zarr +
    # hist stores. Materialize them one at a time (the fused compute in
    # build_submission OOM'd the session), then drop everything that is now
    # dead weight before the parquet build.
    indices_pred = stage("compute indices (one at a time)",
                         lambda: compute_indices_eagerly(indices_pred))
    del hist, X_test, metadata_test
    gc.collect()
    torch.cuda.empty_cache()
    parquet = stage("build submission parquet", lambda: submission.build_submission(
        indices_pred, "unet_full"))
    report = submission.verify_parquet(parquet)
    log.info("parquet verified: %s", report)
    log.info("FULLRES_TRAIN_OK — %s", parquet)


if __name__ == "__main__":
    main()
