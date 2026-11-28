"""Full-res cache BUILDER — cluster mode (--no-upload) or Kaggle CPU session.

Builds everything the training script needs, ONCE, under CLIMX_CACHE_DIR
(default data/full_cache; /tmp/full_cache on Kaggle):
  X_<var>_<scenario>.zarr   (fp16+zstd)
  y_<var>_<scenario>.zarr   (slab-read, RAM-safe)
  hist_<var>.zarr           (1961-1990 window — all the indices ever read)
  X_test.nc                 (7,300-day test forcings; skipped by --skip-x-test)

CLUSTER (see docs/CLUSTER.md): raw full files come from CLIMX_FULL_DIR
(populated by `python -m climx_project.data download-full`), stores stay
local — run one session per scenario IN PARALLEL (the worker whose list
includes ssp126 also builds X_test + the hist window):
  python scripts/full_cache.py --no-upload --scenarios ssp126

KAGGLE (legacy): without --no-upload the stores are uploaded in ~18 GB
batches as PRIVATE Kaggle datasets (climx-cache-b1, -b2, ...) and a
manifest is printed to commit. Raw files are HF-downloaded per scenario
into /tmp/raw_full and deleted after use (the session overlay is small).
GPU training sessions then attach those datasets and plain-copy them to
/tmp — no slow reads, no re-preprocessing, no raw 171 GB input needed.
"""

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import xarray as xr

import climx_project  # noqa: F401
from climx_project import paths
from climx_project.cachebuild import (
    upload_cache, write_cache_x, write_cache_y, write_hist_window)
from climx_project.cacheio import zarr_fp16_encoding
from climx_project.data import (
    FULL_PREFIX, HF_MIRROR, HF_REPO, _curl_download, open_full_datasets_local)
from src.data_preprocessing.preprocessing import preprocess_train

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
log = logging.getLogger("full_cache")
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("huggingface_hub").setLevel(logging.WARNING)

CACHE_DIR = paths.CACHE_DIR
MANIFEST = paths.PROJECT_ROOT / "data" / "full_cache_manifest.json"
OWNER = os.environ.get("CLIMX_KAGGLE_OWNER", "nonewanitchollakit")
SCALING_JSON = paths.SCALING_PARAMS_FULL
CLIMATOLOGY = paths.CLIMATOLOGY_FULL
BUNDLED_SCALING = paths.PROJECT_ROOT / "assets" / "fullres_scaling_parameters.json"
SCENARIOS = ["ssp126", "ssp370", "ssp585"]
RAW_TMP = Path(os.environ.get("CLIMX_RAW_TMP_DIR", "/tmp/raw_full"))  # Kaggle legacy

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
    ap.add_argument("--subsample", type=int, default=1)
    ap.add_argument("--scenarios", default=",".join(SCENARIOS),
                    help="comma-separated scenarios this worker builds — run "
                         "one session per scenario in PARALLEL (the worker "
                         "that includes ssp126 also builds X_test + the hist "
                         "window).")
    ap.add_argument("--no-upload", action="store_true",
                    help="cluster mode: keep the stores in CLIMX_CACHE_DIR, "
                         "skip all Kaggle dataset uploads")
    ap.add_argument("--download-missing", action="store_true",
                    help="download raw files missing from CLIMX_FULL_DIR from "
                         "the HF mirror (Kaggle legacy; on the cluster prefer "
                         "`python -m climx_project.data download-full`)")
    ap.add_argument("--keep-raw", action="store_true", default=None,
                    help="do not delete downloaded raw files after use "
                         "(default: true when --no-upload)")
    ap.add_argument("--skip-x-test", action="store_true", default=True,
                    help="skip building X_test.nc (~35 GB, never consumed by "
                         "training/eval — they re-preprocess test forcings on "
                         "the fly). The hist window is still built.")
    args = ap.parse_args()
    if args.keep_raw is None:
        args.keep_raw = args.no_upload
    workers_scenarios = [x.strip() for x in args.scenarios.split(",") if x.strip()]

    paths.ensure_dirs()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    full_dir = find_full_dir()
    log.info("full-res data dir: %s", full_dir)
    log.info("disk:\n%s", subprocess.run(["df", "-h", str(CACHE_DIR), str(full_dir)],
                                         capture_output=True, text=True).stdout)

    # Raw data is used ONLY for lazy metadata opens + per-scenario reads.
    # On Kaggle the per-scenario files arrive via HF downloads and are
    # deleted after use (the session overlay is small, ~100-150 GB); on the
    # cluster they persist in CLIMX_FULL_DIR.
    ds = stage("open full datasets (metadata only)", lambda: open_full_datasets_local(
        full_dir, scenarios=SCENARIOS))
    ds.hist = ds.hist.chunk(_HIST_CHUNKS)

    # Frozen scaling params (none mode): bundled in the repo.
    if not SCALING_JSON.exists() and BUNDLED_SCALING.exists():
        SCALING_JSON.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(BUNDLED_SCALING, SCALING_JSON)
        log.info("using repo-bundled scaling params")
    if not SCALING_JSON.exists():
        raise RuntimeError("no scaling params — run the training script once or check assets/")

    ENCODING = zarr_fp16_encoding()
    PREFIX = FULL_PREFIX

    def worker(manifest_path: Path, slug_prefix: str) -> dict:
        """One worker context: its own manifest + dataset-name prefix, so
        parallel sessions never collide."""
        def uploaded_set() -> set:
            m = {}
            if manifest_path.exists():
                m = json.load(open(manifest_path))
            stems = {f for files in m.values() for f in files}
            if not stems:
                # Fresh notebook copy lost the local manifest — derive the
                # uploaded set from the attached dataset mounts (the ground
                # truth). When the manifest EXISTS it is the authority: its
                # exclusions (e.g. dropping hist_psl to force a rebuild) must
                # win over the mount.
                for env in ("CLIMX_RECOVER_PKG_DIR", "CLIMX_RECOVER_EXTRAS_DIR"):
                    d = os.environ.get(env)
                    if not d:
                        continue
                    for q in Path(d).iterdir():
                        if q.name.endswith(".zarrpkg"):
                            stems.add(q.name[:-8].rsplit(".zarr", 1)[0])
                        elif q.name == "X_test.nc":
                            stems.add(q.name)
            return stems

        def download_one(name: str) -> tuple[Path, bool]:
            """Raw full file for `name`: (path, downloaded).

            Prefers full_dir (CLIMX_FULL_DIR / paths.FULL_DIR); downloads
            from the HF mirror into RAW_TMP only when missing AND
            --download-missing was passed (Kaggle legacy).
            """
            local = full_dir / name
            if local.exists() and local.stat().st_size > 1e9:
                return local, False
            if not args.download_missing:
                raise FileNotFoundError(
                    f"{local} missing — run `python -m climx_project.data "
                    "download-full` (or pass --download-missing to fetch this "
                    "one file from the HF mirror)")
            dst = RAW_TMP / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not (dst.exists() and dst.stat().st_size > 1e9):
                t0 = time.time()
                _curl_download(f"{HF_MIRROR}/datasets/{HF_REPO}/resolve/main/full/{name}",
                               dst, min_bytes=1_000_000_000)
                log.info("OK hf-mirror download %s (%.1f min)", name,
                         (time.time() - t0) / 60)
            return dst, True

        def build_scenario(scen: str):
            raw, downloaded = download_one(f"{PREFIX}train_{scen}.nc")
            one = type("DS", (), {
                "hist": ds.hist,
                "train": xr.open_dataset(raw, engine="h5netcdf", chunks=_CHUNKS)
                          .isel(time=slice(0, None, args.subsample)),
                "test_forcings": ds.test_forcings,
            })()
            X_scaled, _, _ = stage(f"pass B ({scen})", lambda one=one: preprocess_train(
                one, preprocessing_path=paths.PREPROCESSING_DIR_FULL, version="full",
                scaling_params_path=SCALING_JSON, load_into_memory=False,
                stationarization_mode="none"))
            write_cache_x(X_scaled, CACHE_DIR, [scen], ENCODING,
                          skip=uploaded_set())
            write_cache_y(raw.parent, CACHE_DIR, [scen], ENCODING, SCALING_JSON,
                          skip=uploaded_set(), step=args.subsample)
            if downloaded and not args.keep_raw:
                raw.unlink()
                log.info("deleted %s", raw.name)

        def build_extras():
            # X_test (~35 GB): only on demand — the train script's eval
            # re-preprocesses the test forcings chunk-wise, so X_test.nc is
            # never consumed by it.
            if not args.skip_x_test:
                test_raw, downloaded = download_one(f"{PREFIX}test_forcings_ssp245.nc")
                ds.test_forcings = xr.open_dataset(test_raw, engine="h5netcdf",
                                                   chunks=_CHUNKS).sel(
                    time=slice("2081-01-01", "2101-01-01"))
                X_TEST_NC = CACHE_DIR / "X_test.nc"
                if not X_TEST_NC.exists():
                    if not CLIMATOLOGY.exists():
                        xr.Dataset().to_netcdf(CLIMATOLOGY)
                    from climx_project.preprocess import _save_chunked
                    from src.data_preprocessing.preprocessing import preprocess_test
                    X_test, _m = stage("preprocess_test (SSP2-4.5 forcings)",
                                       lambda: preprocess_test(
                                           ds, preprocessing_path=paths.PREPROCESSING_DIR_FULL,
                                           version="full", scaling_params_path=SCALING_JSON,
                                           load_into_memory=False,
                                           stationarization_mode="none"))
                    X_test = X_test.astype("float32")  # netCDF4 has no float16; f4 still halves the float64 bloat
                    encoding = {v: {"zlib": False, "_FillValue": None}
                                for v in X_test.data_vars}
                    _save_chunked(X_test, X_TEST_NC, encoding=encoding)
                if downloaded and not args.keep_raw:
                    test_raw.unlink()
            # Hist window: 1961-1990 lies entirely inside the second hist file.
            hist_raw, downloaded = download_one(f"{PREFIX}hist_train_1932_2014.nc")
            hist_ds = xr.open_dataset(hist_raw, engine="h5netcdf", chunks=_HIST_CHUNKS)
            # the EXTRAS manifest is the skip authority for the extras (the
            # scenario manifest has no hist entries)
            extras_manifest = paths.PROJECT_ROOT / "data" / "full_cache_manifest_extras.json"
            m = json.load(open(extras_manifest)) if extras_manifest.exists() else {}
            extras_uploaded = {f for files in m.values() for f in files}
            write_hist_window(hist_ds, CACHE_DIR, ENCODING, skip=extras_uploaded)
            if downloaded and not args.keep_raw:
                hist_raw.unlink()

        return {"uploaded_set": uploaded_set, "download_one": download_one,
                "build_scenario": build_scenario, "build_extras": build_extras}

    # One worker per scenario, each with its own manifest + dataset prefix.
    # The worker whose list includes ssp126 also builds X_test + the hist
    # window (single-writer for the shared extras — parallel sessions must
    # not both build them).
    for scen in workers_scenarios:
        w = worker(paths.PROJECT_ROOT / "data" / f"full_cache_manifest_{scen}.json",
                   f"climx-cache-{scen}-b")
        w["build_scenario"](scen)
        if args.no_upload:
            if scen == "ssp126":
                w["build_extras"]()
            log.info("CACHE_BUILD_OK (%s) — stores kept in %s", scen, CACHE_DIR)
            continue
        # Upload BEFORE the extras: the scenario cache is ~60-70 GB and the
        # hist download (~32 GB) would otherwise tip the small overlay over.
        # RECOVERY mode (CLIMX_RECOVER_PKG_DIR): also stage the EXISTING
        # X_*.zarrpkg files from the attached dataset so the new version
        # contains the complete corrected set.
        recover_dir = Path(os.environ["CLIMX_RECOVER_PKG_DIR"]) \
            if os.environ.get("CLIMX_RECOVER_PKG_DIR") else None
        upload_cache(CACHE_DIR, OWNER,
                     paths.PROJECT_ROOT / "data" / f"full_cache_manifest_{scen}.json",
                     slug_prefix=f"climx-cache-{scen}",
                     include_pkg_from=recover_dir,
                     versioned=recover_dir is not None)
        if scen == "ssp126":
            w["build_extras"]()
            # Extras upload to their OWN dataset: re-creating the scenario
            # slug silently drops the new files (and the code then deleted
            # them from /tmp — they must be rebuilt once).
            extras_dir = Path(os.environ["CLIMX_RECOVER_EXTRAS_DIR"]) \
                if os.environ.get("CLIMX_RECOVER_EXTRAS_DIR") else None
            upload_cache(CACHE_DIR, OWNER,
                         paths.PROJECT_ROOT / "data" / "full_cache_manifest_extras.json",
                         slug_prefix="climx-cache-extras",
                         include_pkg_from=extras_dir,
                         versioned=extras_dir is not None)
        manifest = upload_cache(CACHE_DIR, OWNER,
                                paths.PROJECT_ROOT / "data" / f"full_cache_manifest_{scen}.json",
                                slug_prefix=f"climx-cache-{scen}")
        log.info("CACHE_UPLOAD_OK (%s) — %d dataset(s):", scen, len(manifest))
        for slug, files in manifest.items():
            log.info("  %s: %s", slug, files)


if __name__ == "__main__":
    main()
