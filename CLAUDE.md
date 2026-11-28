# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

Code for the **ClimX** Kaggle competition (extreme-aware emulation of the NorESM2-MM Earth System Model) — Tsinghua ML course 80245013, Fall 2026. Current state (week 11–12): **5 approaches** — climatology, LPS, FFNN baselines, lite U-Net (best lite: local nNSE −0.4289), worldmodel (ConvLSTM + AR rollout) — plus a **full-grid (192×288) pipeline** (fp16+zstd cache, chunk-streamed train/evaluate). The course cluster (8× A800, no Slurm → tmux) is now the primary compute; Kaggle notebooks are a legacy fallback. Proposal + research notes in sibling `../proposal/` (docs-only). Kaggle closes **Dec 15, 2026** (treat Nov 30 as the safe target); mid-term report ~Nov 15.

## Environment & commands

```bash
source ~/miniforge3/etc/profile.d/conda.sh && conda activate climx   # conda env `climx` (python 3.11, CPU, zarr 2)
pip install -e .          # installs ONLY climx_project; run from repo root
```

**Local (WSL2, lite-scale):**
- `python train.py experiment=climatology|lps|ffnn|unet|worldmodel` — Hydra entry point, **lite-only**: `data=full` deliberately raises `NotImplementedError` pointing at the fullres scripts.
- `make data | preprocess | climatology | lps | ffnn | worldmodel | verify FILE=... | submit FILE=... MSG=...` — pipeline stages.
- Module CLIs: `python -m climx_project.data {download,download-hf,map-lite,check,download-full,check-full}`, `python -m climx_project.preprocess`, `python -m climx_project.submission {verify,submit}`, `python -m climx_project.holdout`.

**Cluster (8× A800, full-grid — see `docs/CLUSTER.md` for the step-by-step):**
- Env: `mamba env create -y -f environment-cluster.yml` (zarr 3) + torch 2.9.0+cu129 via direct wheel download (the aliyun pytorch-wheels page is JS-rendered — pip can't parse it; `curl -4 -L -C - -O <cu129 wheel URL>` then `pip install ./wheel`; fallback TUNA pypi's CUDA-bundled default wheel; CUDA 13.0 driver runs cu12x wheels; the cu130 index is unreliable) + `pip install -e .`.
- `bash scripts/cluster/run.sh <stage>` — tmux-backed launcher, stages `env-check download check cache smoke train holdout tb submit` (args pass through; logs → `results/logs/<stage>.log`; `make cluster-<stage> ARGS=...` aliases). One session per scenario for the cache build.
- `python scripts/fullres_train.py [--from-cache implied] [--epochs N] [--finetune] [--skip-evaluate] [--max-days N]`, `scripts/full_cache.py --no-upload --scenarios <scen>`, `scripts/fullres_holdout.py`, `scripts/fullres_smoke.py --local`.
- TensorBoard: `run.sh tb` + `ssh -L 6006:localhost:6006 <host>` from WSL2. No W&B on the cluster.
- No tests/linter; correctness is verified by the run artifacts (sizes, `results/scores.md`, parquet invariants, `FULLRES_SMOKE_OK`/`FULLRES_TRAIN_OK`/`CACHE_BUILD_OK` stage markers).
- Hydra chdirs into a per-run dir — full logs land in `results/runs/<experiment>/<timestamp>/` (gitignored); stdout/stderr still goes to the console.

## Architecture

- **One approach = one Hydra config + one thin runner.** `train.py` composes `configs/config.yaml` + `configs/experiment/<name>.yaml` + `configs/data/<lite|full>.yaml`, instantiates the `runner._target_`, and the runner does model-specific fit then delegates to the shared tail. `train.py` guards `data.version != "lite"`.
- **Shared plumbing lives once** in `src/climx_project/`: `data.py` (lite download/map/check + full `download-full`/`check-full` via hf-mirror curl; `open_full_datasets[_local]`; `daily_forcings()` — full files store forcings at native monthly/yearly resolution, lite had them pre-merged), `preprocess.py` (starter preprocess_train/test wrappers; writes `data/preprocessing_data_lite/`), `validation.py` (SSP3-7.0 2081–2100 holdout, GT indices from raw fields, upscale 12×18→192×288 with a native-192×288 pass-through guard, `rnNSE.score` — mirrors the leaderboard exactly; hard-asserts rows % 55296 to avoid rnNSE's silent non-regional fallback), `submission.py` (parquet build + read-back verification, refuses to let the starter's writer silently zero-fill NaNs), `monitoring.py` (shared logger builder: `backend: tensorboard` = local browser dashboard via `tensorboard --logdir results/runs/tensorboard`; `backend: wandb` = cloud, auto-offline when no key/blocked network).
- **Full-res pipeline (cluster)** — cache-centric, chunk-streamed: `scripts/fullres_train.py` (build-in-session or from-cache fit via `UNetEmulator._CacheDataset`, then 86-year evaluate + submission), `scripts/full_cache.py` (per-scenario `X_*`/`y_*`/`hist_*` fp16+zstd stores; `--no-upload` on the cluster), `cachebuild.py` (`write_cache_x/y`, `write_hist_window`, `open_hist_from_cache`, Kaggle upload/copy layers), `cacheio.zarr_fp16_encoding`, `fullres_eval.py` (`evaluate_pass1`, `preprocess_chunk`, `compute_indices_eagerly`, `open_hist_from_mount`), `indices_numpy.py` (streaming WSDI/CSDI/R95p with cached hist percentile thresholds). Bundled `assets/fullres_scaling_parameters.json` (frozen "none"-mode scaling params) is copied to `scaling_parameters_full.json` on first use.
- **All paths are `__file__`-relative** (`src/climx_project/paths.py`) and env-overridable, read at import time: `CLIMX_DATA_DIR` (root — everything derives from it), `CLIMX_LITE_DIR`, `CLIMX_PREPROCESS_DIR`, `CLIMX_DATA_VERSION`, `CLIMX_FULL_DIR`, `CLIMX_PREPROCESS_DIR_FULL`, `CLIMX_CACHE_DIR`, `CLIMX_DASK_SCHEDULER`. Nothing may build paths from `os.getcwd()`.
- `base.run_experiment(..., record=)` — `record=False` (smoke runs) skips submission parquet + scores.md writes; combine with `experiment.model_dir=` + `experiment.trainer.max_epochs=1` so smoke runs never clobber real artifacts.
- **`third_party/climx/` is a vendored snapshot** of IPL-UV/ClimX @ `21e6502` — never edit it, never `cd` into it. Its code mixes relative and `from src...` absolute imports with no `__init__.py`, so its root must sit on `sys.path`: `src/climx_project/__init__.py` is the ONE place that does this (plus `HDF5_USE_FILE_LOCKING=FALSE` and `dask.config.set(scheduler="single-threaded")`). **Every script must `import climx_project` first**, before any `from src...` import — and must set path env vars BEFORE that import.
- `results/scores.md` is the tracked score log (date | model | local nNSE | parquet | Kaggle LB | commit) — the mid-term report's data source. Everything else under `data/` and `results/` is gitignored (incl. `results/logs/`, `scripts/cluster/env.sh`).

## Machine constraints (hard-won; do not "fix" without reason)

**WSL2 local:**
- **aarch64**, **no GPU**, 7.5 GB RAM — lite-scale only; full-grid work happens on the cluster.
- **Network**: `github.com` and `huggingface.co` are blocked. Clone git via `https://ghfast.top/https://github.com/...` (SSH to github.com:22 also blocked — try `ssh.github.com:443` first when pushing); download HF data from `https://hf-mirror.com` with **`curl -4`** (no IPv6 route — `huggingface_hub`'s HTTP client hangs).
- **dask scheduler must stay single-threaded** — the threads scheduler deadlocked in `to_netcdf` (all threads in `futex_do_wait`), and `zarr` writes are at the same risk.
- `to_netcdf(..., compute=False)` returns a Delayed that **must be `.compute()`d** — discarding it writes only the file header (~300 KB files, no data).
- `make` is not installed here — run the underlying commands directly.

**Cluster (course, 8× A800):**
- x86_64, CUDA driver 13.0, **no Slurm — tmux only** (sessions survive SSH drops, not reboots; every pipeline stage is resumable by design). GPUs are first-come-first-served: `nvidia-smi` before launching, `CUDA_VISIBLE_DEVICES` in `scripts/cluster/env.sh`.
- Network there (verified Nov 28, 2026): `github.com` reachable directly (WSL2's ghfast.top/ssh-443 workarounds don't apply); `huggingface.co` blocked → hf-mirror; pypi via TUNA (course-preset `PIP_INDEX_URL` in `.bashrc`); wandb.ai reachable but TensorBoard stays the default. Miniforge3 + mamba 2.9 live at `~/miniforge3` with TUNA conda mirrors in `~/.condarc` (`mamba 2.x` dropped `mamba init` — the shell hook is `conda init`). **torch from the aliyun pytorch-wheels mirror** (cu129; cu126 fallback — never the cu130 index).
- Env: `environment-cluster.yml` (**zarr 3** — `fullres_eval` needs `zarr.codecs.BloscCodec`; the fullres path was validated against zarr 3 on Kaggle), no torch/wandb (TensorBoard only).
- `CLIMX_DASK_SCHEDULER=threads` for the cache build (local files; the WSL deadlock doesn't apply). Keep the single-threaded default everywhere else.
- Disk: group quota **400 GB soft / 500 GB hard** (`quota -s`); one full pipeline round ≈ 334 GB (raw 164 + cache ~110 + results ~50) — delete the big raw files after the cache build to free 163 GB (keep `test_forcings_ssp245.nc` — the evaluate reads it). TA rules: ≤2 GPUs per group, pick a free card (never default GPU 0), idle >48 h killed, account expires 2027-01-18.
- Kaggle CLI credentials live at `~/.kaggle/access_token` (new-style; legacy `kaggle.json` also accepted — `climx_project.data` checks for either). Team must be registered **before the first submission** (merging teams later wipes history). Daily submission quota ~2.
- **Kaggle notebooks = legacy fallback** (the Nov 7 pivot): interactive `notebooks/kaggle-*.ipynb` with W&B tracking; headless `kaggle kernels push` is deprecated (no remote stop, blind logs). `kaggle-headless/` + `kaggle-fullsmoke/` are legacy. No CLI/API stop-session exists; only the notebook page's "Stop Session" ends a session.

## Starter-kit bugs we route around

- `data_processing.py` looks for the non-existent `scaling_params_lite.json` (correct: `scaling_parameters_lite.json`) — never run that file.
- `train.py` has stale `n_forcing_vars=12` (correct post-split: **22** — 5 GHG + 15 aerosol-split + 2 seasonal).
- Notebook defaults `DATA_VERSION='full'` + an organizer-internal `data_path` — the adapted copy is `notebooks/playground_lite.ipynb`.
- **Stationarization reversal is broken upstream**: `_stationarize_single_scenario` broadcasts the raw monthly climatology and `evaluate()` collapses it with `isel(month=0)` — January's climatology added to every day (~2 K annual bias, summer ~15–20 K cold). Fixed by monkeypatch in `src/climx_project/compat.py` (`_patch_stationarize_reverse`) — **applies to the full pipeline too** (same upstream code); the round-trip test (anomalies → reversal → raw fields) must stay at ~1e-5 K bias.
- xclim on the noleap cftime axis: pandas 2.2 + pyarrow make `CFTimeIndex.strftime` return an `ArrowStringArray` whose `.reshape` is unimplemented — patched in `compat.py` (patch 1); breaks WSDI/CSDI/R95p on both lite and full otherwise.
- **Full-data landmines**: `open_mfdataset(combine="by_coords")` can't open the full tier (identical time axes across scenarios) — use `data.open_full_datasets[_local]`'s explicit `xr.concat`; full files need `data.daily_forcings()` (drop `isel(time=0)` + degenerate `forcing_scenario`, interp with `fill_value="extrapolate"`) before the starter's preprocessing; `preprocess_train(load_into_memory=False)` is mandatory at 192×288; the hist percentile thresholds for the indices must be cached (`indices_numpy.py`).

## Validation conventions & expectations

- **Lite holdout** = SSP3-7.0, 2081–2100 (matches the starter's own NN val convention). Expected local nNSE band **−0.3 … −0.7**, climatology worst (≈ −0.5; NOT 0 — nNSE=0 means "predict the period's own mean", and the 1850–2014 climatology under SSP370 warming is systematically off). Organizer full-test references: climatology −0.5653, LPS −0.4487, FFNN −0.4664. The climatology runner's self-check (~1.0) validates the scoring plumbing; if it fails, stop and debug before trusting any score.
- **Full-grid holdout** = `scripts/fullres_holdout.py` (same ssp370 2081–2100 window, official rnNSE, no upscale after the pass-through guard; plus a land-mean tas trend check). Healthy here + bad LB ⇒ scenario generalization gap.
- Worldmodel warm-start index `24090 = (2081−2015)×365` is noleap daily-grid arithmetic (fine for full daily data), but `WorldModelEmulator.fit`'s cache path is unimplemented — the full-grid worldmodel port is a follow-up.
