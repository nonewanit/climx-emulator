"""All directory constants, derived from this file's location.

Every path is __file__-relative on purpose: Hydra changes the process cwd to
its run dir, so any cwd-relative path would silently break. Nothing in this
repo may build paths from os.getcwd().

NOTE: every env var below is read at IMPORT time — set it before
`import climx_project` (see scripts/cluster/env.sh for the cluster setup).

Env overrides (lite):
  CLIMX_DATA_DIR           root for downloads/raw (default: <repo>/data).
                           Every other default derives from it, so pointing
                           it at a big partition relocates everything.
  CLIMX_LITE_DIR           where the 6 lite .nc files live (default: data/lite);
                           point at /kaggle/input/climx-main-track to avoid
                           copying the 800 MB bundle
  CLIMX_PREPROCESS_DIR     lite preprocessing outputs (default:
                           data/preprocessing_data_lite)
  CLIMX_DATA_VERSION       "lite" (default) | "full" — picks the version
                           suffix of CLIMATOLOGY_NC / SCALING_PARAMS_JSON

Env overrides (full-resolution, used by scripts/fullres_*.py):
  CLIMX_FULL_DIR           raw full 192x288 NetCDFs (default: data/full/raw)
  CLIMX_PREPROCESS_DIR_FULL  full preprocessing outputs (default:
                           data/preprocessing_data_full)
  CLIMX_CACHE_DIR          fp16+zstd cache stores (default: data/full_cache)
"""

import logging
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = Path(os.environ.get("CLIMX_DATA_DIR", str(PROJECT_ROOT / "data")))
RAW_DIR = DATA_DIR / "raw"
LITE_DIR = Path(os.environ.get("CLIMX_LITE_DIR", str(DATA_DIR / "lite")))
PREPROCESSING_DIR = Path(os.environ.get(
    "CLIMX_PREPROCESS_DIR", str(DATA_DIR / "preprocessing_data_lite")))
FULL_DIR = Path(os.environ.get("CLIMX_FULL_DIR", str(DATA_DIR / "full" / "raw")))
PREPROCESSING_DIR_FULL = Path(os.environ.get(
    "CLIMX_PREPROCESS_DIR_FULL", str(DATA_DIR / "preprocessing_data_full")))
CACHE_DIR = Path(os.environ.get("CLIMX_CACHE_DIR", str(DATA_DIR / "full_cache")))

RESULTS_DIR = PROJECT_ROOT / "results"
RUNS_DIR = RESULTS_DIR / "runs"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"
INDICES_DIR = RESULTS_DIR / "indices"
MODELS_DIR = RESULTS_DIR / "models"
SUBMISSIONS_DIR = RESULTS_DIR / "submissions"
SCORES_MD = RESULTS_DIR / "scores.md"
LOGS_DIR = RESULTS_DIR / "logs"          # scripts/cluster/run.sh pipe-pane logs

# Same order as the starter kit's preprocessing.TARGET_VARIABLES.
TARGET_VARIABLES = ["huss", "pr", "psl", "sfcWind", "tas", "tasmax", "tasmin"]

DATA_VERSION = os.environ.get("CLIMX_DATA_VERSION", "lite")
CLIMATOLOGY_NC = PREPROCESSING_DIR / f"climatology_{DATA_VERSION}.nc"
SCALING_PARAMS_JSON = PREPROCESSING_DIR / f"scaling_parameters_{DATA_VERSION}.json"
X_TRAIN_NC = PREPROCESSING_DIR / "X_train.nc"
Y_TRAIN_NC = PREPROCESSING_DIR / "y_train.nc"
X_TEST_NC = PREPROCESSING_DIR / "X_test.nc"

# Full-resolution artifacts (the "_full" names the fullres scripts expect).
CLIMATOLOGY_FULL = PREPROCESSING_DIR_FULL / "climatology_full.nc"
SCALING_PARAMS_FULL = PREPROCESSING_DIR_FULL / "scaling_parameters_full.json"
MODE_MARKER_FULL = PREPROCESSING_DIR_FULL / "stationarization_mode.txt"


def ensure_dirs() -> None:
    """Create the artifact directories that must exist before a run.

    Never raises on OSError (read-only external mounts like Kaggle's
    /kaggle/input raise EROFS rather than FileExistsError; a wrong
    CLIMX_LITE_DIR surfaces later with a clear message from check_lite_files).
    """
    for d in (RAW_DIR, LITE_DIR, PREPROCESSING_DIR, FULL_DIR,
              PREPROCESSING_DIR_FULL, CACHE_DIR, LOGS_DIR,
              RUNS_DIR, PREDICTIONS_DIR, INDICES_DIR, MODELS_DIR,
              SUBMISSIONS_DIR):
        try:
            d.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            logging.getLogger(__name__).info(
                "ensure_dirs: cannot create %s (%s) — skipping", d, e)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
