# Cluster guide — full-data pipeline on the course cluster (8× A800)

Step-by-step: move the repo to the cluster, download + preprocess the FULL
192×288 dataset (~164 GB), train in tmux, score, and submit. Local WSL2
development keeps working exactly as before (lite pipeline untouched).

- No Slurm on this cluster → **tmux** is the run mechanism (taught in §10).
- Network (verified Nov 28, 2026): `github.com` is reachable directly from
  the cluster (WSL2 still needs ghfast.top / ssh-443); `huggingface.co` is
  BLOCKED — data comes from `https://hf-mirror.com`; pypi goes through the
  TUNA mirror (already preset by the course in `~/.bashrc`).
- TensorBoard is the logger (wandb.ai happens to be reachable, but
  TensorBoard stays the default per team decision).

## 1. Overview

| What | Value |
|---|---|
| GPUs | 8× NVIDIA A800 (sm_80), CUDA driver 13.0 — **shared, first-come-first-served** |
| GPU rules (TA) | check `nvidia-smi`/`nvitop` before launching, pick a FREE card (never default to GPU 0); **≤2 GPUs per group** (we use 1); idle-GPU processes >48 h get killed |
| Scheduler | none — you are the scheduler; long jobs MUST run in tmux |
| Disk quota | **400 GB soft / 500 GB hard per group** (`quota -s`); shared pool 6 TB |
| Sessions | SSH + tmux (sessions survive SSH drops, NOT reboots) |
| Account | group account expires **2027-01-18** (competition ends Dec 15) |

Directory layout (everything derives from `CLIMX_DATA_DIR`):

| Dir (env var) | Contents | Size |
|---|---|---|
| `data/full/raw` (`CLIMX_FULL_DIR`) | 6 raw 192×288 NetCDFs | ~164 GB |
| `data/full_cache` (`CLIMX_CACHE_DIR`) | fp16+zstd stores the trainer reads | ~110 GB |
| `data/preprocessing_data_full` (`CLIMX_PREPROCESS_DIR_FULL`) | scaling JSON + climatology | ~1 GB |
| `results/models`, `results/predictions` | checkpoints, 86-year prediction zarr | ~50 GB |
| `results/logs` | `run.sh` pipe-pane logs (gitignored) | small |

One full round ≈ 334 GB — **fits the 400 GB soft quota but leaves little
slack**. Free 163 GB any time by deleting the raw files after the cache is
built (they're only needed again for rebuilds; the 1.4 GB test forcings are
the only raw file the evaluate still reads):

```bash
quota -s                                            # always check first
cd "$CLIMX_DATA_DIR/full/raw" && ls                 # look before deleting
rm *hist_train_*.nc *train_ssp*.nc                  # keep test_forcings_ssp245.nc
mamba clean -a                                      # frees the package cache too
```

Env vars (set in `scripts/cluster/env.sh`; **all are read at
`import climx_project` time** — `run.sh` sources env.sh first):

| Var | Default | Purpose |
|---|---|---|
| `CLIMX_DATA_DIR` | `<repo>/data` | root — point at the big partition |
| `CLIMX_FULL_DIR` | `$CLIMX_DATA_DIR/full/raw` | raw full NetCDFs |
| `CLIMX_CACHE_DIR` | `$CLIMX_DATA_DIR/full_cache` | fp16+zstd stores |
| `CLIMX_PREPROCESS_DIR_FULL` | `$CLIMX_DATA_DIR/preprocessing_data_full` | scaling params etc. |
| `CLIMX_DASK_SCHEDULER` | single-threaded | `threads` on the cluster (local files) |
| `CUDA_VISIBLE_DEVICES` | unset | pick a free GPU after `nvidia-smi` |

Wall-clock expectations: download 2–6 h (3 parallel resumable streams) ·
cache build ~3–4 h (3 parallel tmux sessions) · one epoch ~30–60 min ·
86-year evaluate + submission ~2–4 h · holdout ~1 h.

## 2. SSH access

```bash
ssh <user>@<host>            # from WSL2
tmux ls                      # first thing after every reconnect
```

Install tmux if missing (system package, NOT in the conda env):
`sudo apt install tmux` (or ask your course admin).

## 3. Git setup

github.com is reachable DIRECTLY from the cluster (verified Nov 28, 2026):

```bash
git clone https://github.com/nonewanit/climx-emulator.git
cd climx-emulator
```

(On WSL2 github.com is blocked — clone via
`https://ghfast.top/https://github.com/...` or push over ssh-443; see
CLAUDE.md's WSL2 section. If the cluster's access ever changes, the same
ghfast.top URL works there too.)

Pushing results back (scores.md, script fixes) from the cluster: plain
`git push` if you add an SSH key for the account on the cluster, or HTTPS
with a GitHub PAT. The repo itself is small (MBs — `data/` and `results/`
are gitignored), so transfers are cheap.

## 4. Environment

Miniforge3 is already installed at `~/miniforge3` (conda 26.9 + mamba 2.9)
with TUNA channel mirrors in `~/.condarc` and `conda init bash` in
`~/.bashrc` (mamba 2.x dropped `mamba init` — use `conda init`). The course
server already presets `PIP_INDEX_URL` to TUNA. (The TA also documents a
rootless-podman route with nvidia/cuda images — not needed for this
pipeline, and container images count toward the same quota.)

```bash
cd climx-emulator
mamba env create -y -f environment-cluster.yml  # zarr 3, no torch yet
# (-y: new mamba asks "Confirm changes: [Y/n]" for transactions)
conda activate climx

# torch: CUDA 13.0 driver runs cu12x wheels fine (backward compatible).
# The aliyun pytorch-wheels page is JS-rendered, so pip can't read it —
# download the wheel directly (resumable curl), then install the file:
curl -4 -L -C - -O "https://mirrors.aliyun.com/pytorch-wheels/cu129/torch-2.9.0+cu129-cp311-cp311-manylinux_2_28_x86_64.whl"
pip install ./torch-2.9.0+cu129-cp311-cp311-manylinux_2_28_x86_64.whl   # deps via TUNA pypi
# fallback: pip install torch==2.9.0 -i https://pypi.tuna.tsinghua.edu.cn/simple
# (the PyPI default wheel bundles CUDA and runs on this driver too;
#  do NOT use the cu130 index — its listing is unreliable)

pip install -e .

# machine-specific setup
cp scripts/cluster/env.sh.example scripts/cluster/env.sh
# edit env.sh: df -h FIRST, then set CLIMX_DATA_DIR to the big partition
# and CUDA_VISIBLE_DEVICES to a free GPU (see nvidia-smi)

bash scripts/cluster/run.sh env-check    # must print torch + "NVIDIA A800"
```

## 5. Data download (~164 GB)

```bash
bash scripts/cluster/run.sh download     # tmux session 'climx-download'
tmux attach -t climx-download            # watch progress
# detach: Ctrl-b, then d                  # it keeps running
tail -f results/logs/download.log        # read the log without attaching
```

- All 6 files download in parallel; each splits across 4 connections via
  `aria2c` (installed in the `climx` env; plain `curl -4 -C -` fallback when
  absent). hf-mirror throttles per-connection and per-host (~10 MB/s
  aggregate measured) — expect ~4-6 h for the full 164 GB.
- **aria2 preallocates**: `ls`/`du` show the FULL size from the start — read
  the log's `[#xxxx 12GiB/30GiB(40%) ...]` lines (or `tail -f
  results/logs/download.log`) for real progress.
- **Resume**: kill it any time (even `tmux kill-session -t climx-download`);
  rerunning continues partial files. Try this once on purpose.
- Do NOT try the Kaggle API route for bulk data: downloads from kaggle.com
  to this cluster are throttled to ~25 KB/s (measured Nov 2026). The team's
  private 171 GB mirror `dtdoww/climx-full-resolution-data` exists for
  Kaggle-notebook use only.
- Verify: `bash scripts/cluster/run.sh check` — six files, ~30 GB each,
  192×288 grids (a truncated file fails the grid open and is reported).

## 6. Cache build (preprocessing, ~110 GB)

Three parallel sessions, one scenario each (the ssp126 worker also builds
the shared hist window; stores already built are skipped, so reruns after a
crash are safe):

```bash
bash scripts/cluster/run.sh cache --scenarios ssp126
bash scripts/cluster/run.sh cache --scenarios ssp370
bash scripts/cluster/run.sh cache --scenarios ssp585
tmux ls      # climx-cache-ssp126|ssp370|ssp585
```

Each store: `X_<var>_<scen>.zarr` (model inputs, 22 channels), `y_<var>_<scen>.zarr`
(targets), `hist_<var>.zarr` (1961–1990 window the indices need).
`X_test.nc` (~35 GB) is skipped — the evaluate re-preprocesses the test
forcings chunk-wise and never reads it.

Smoke test after the raw files are in place (before or after the cache):
`bash scripts/cluster/run.sh smoke` → final line `FULLRES_SMOKE_OK` proves
torch/CUDA/zarr3/dask on this box (no cache needed, ~30–60 min).

## 7. Training

```bash
bash scripts/cluster/run.sh train --epochs 5 --batch 16
# extra args pass through to scripts/fullres_train.py:
#   --scenarios ssp126,ssp370,ssp585   --skip-connections 0|1
#   --finetune  (with --load-model)    --skip-evaluate  (fit only)
#   --max-days N (truncate, smoke)     --patience N
#   --load-model results/models/full_unet.pt | <epoch .ckpt>
```

- Uses the cache in place (`CLIMX_CACHE_DIR`) — no copying, no raw reads
  except the 1.4 GB test forcings at evaluate time.
- Checkpoints: `results/models/full_unet/` (Lightning, one per epoch);
  final artifact `results/models/full_unet.pt`; predictions
  `results/predictions/full_unet_predictions.zarr` (kept for resume).
- Ends with `FULLRES_TRAIN_OK <parquet>` + a `results/scores.md` row.

## 8. Holdout + submission

```bash
bash scripts/cluster/run.sh holdout
# -> "LOCAL HOLDOUT nNSE (ssp370 2081-2100): -0.xxxxx"
#    + trend plot results/trend_diag_fullres_tas.png
# healthy here + bad LB  -> scenario generalization gap
# bad here too           -> undertraining / model problem

python -m climx_project.submission verify results/submissions/submission_unet_full.parquet
# must report 4,755,456 rows, all finite

bash scripts/cluster/run.sh submit results/submissions/submission_unet_full.parquet "full unet v1"
```

Kaggle credentials on the cluster: same as locally — `~/.kaggle/access_token`
(CLI v2.x) or legacy `kaggle.json`. Confirm the CLI works first:
`kaggle competitions list -c climx-main-track`. Team quota is ~2
submissions/day (shared with teammates).

## 9. TensorBoard

```bash
bash scripts/cluster/run.sh tb          # cluster: port 6006
# from WSL2 (keep this terminal open):
ssh -L 6006:localhost:6006 <user>@<host>
# then open http://localhost:6006 in the WSL2 browser
```

## 10. tmux tutorial (the whole point of this cluster)

**Mental model**: a tmux *server* keeps running on the cluster even after
your SSH connection dies. Inside it live *sessions*; each session has
*windows* (tabs) and each window can split into *panes*. Your program runs
inside a pane. When you reconnect: `tmux ls` → `tmux attach -t <name>`.

| Action | Command / key |
|---|---|
| new named session | `tmux new -s myjob` |
| list sessions | `tmux ls` |
| attach / attach read-only | `tmux attach -t myjob` / `-r` |
| detach (job keeps running!) | **Ctrl-b, then d** |
| kill a session | `tmux kill-session -t myjob` |
| new window / next / prev | Ctrl-b **c** / **n** / **p** |
| split pane horizontal / vertical | Ctrl-b **"** / **%** |
| move between panes | Ctrl-b **arrow keys** |
| scrollback / exit scrollback | Ctrl-b **[** (then PgUp) / **q** |
| search in scrollback | Ctrl-b **[** then Ctrl-s |

(The prefix is Ctrl-b by default. `run.sh` already does all of this for the
pipeline stages — use it. This table is for anything `run.sh` doesn't cover,
e.g. a notebook or an ad-hoc debug loop.)

**Long-job hygiene** (no Slurm = YOU are the scheduler):

1. **Log everything**: `run.sh` pipes each stage into
   `results/logs/<stage>.log` (`tmux pipe-pane`), so you can `tail -f` a log
   and even miss the session entirely. For manual sessions:
   `tmux pipe-pane -t myjob -o 'cat >> results/logs/myjob.log'`.
2. **Reconnect reflex**: SSH in → `tmux ls` → attach. Always.
3. **GPUs are shared**: `nvidia-smi` (or `watch -n 60 nvidia-smi`) before
   and during runs; set `CUDA_VISIBLE_DEVICES` in env.sh.
4. **Reboots kill tmux** — every pipeline stage is resumable by design
   (curl `-C -`, store-exists skips, epoch checkpoints, prediction-stage
   reuse), so a reboot only costs wall-clock. Nothing corrupts.
5. **Close sessions when done** (`tmux kill-session`) — leave no zombie
   python eating GPU memory.

## 11. Slurm reference (NOT on this cluster)

If a future cluster has Slurm, the equivalents are:

```bash
sbatch job.sh                    # submit a batch script (#!/bin/bash +
                                 #   #SBATCH --gres=gpu:1 --time=12:00:00)
srun --gres=gpu:1 python train.py experiment=unet   # interactive
squeue -u $USER                  # your jobs
scancel <jobid>                  # stop one
```

## 12. Troubleshooting

- **`disk quota exceeded` / `no space left`** → `quota -s`; the cleanup
  block in §1 frees 163 GB instantly; `du -sh ~/* ~/.cache` to find the rest
  (conda pkgs cache via `mamba clean -a`, old checkpoints, finished
  prediction zarrs). Soft quota gives a 7-day grace; the hard 500 GB does not.
- **GPU taken / my job died** → `nvitop` shows who; idle-GPU processes are
  cleaned after 48 h (with notice in the class group). Stay within the
  2-GPU group cap.
- **`torch.cuda.is_available()` is False** → wrong wheel variant; reinstall
  with the cu129/cu126 index-url, or check `nvidia-smi` for the driver.
- **hf-mirror stalls** → downloads resume (`-C -`); 3 parallel streams; kill
  and rerun `run.sh download` any time.
- **`dask` hang during cache build** → `CLIMX_DASK_SCHEDULER=threads` should
  be set by env.sh; if a `to_netcdf` hang ever appears, drop back to
  single-threaded (the WSL2 workaround default).
- **Disk full** → `df -h`; the escape hatch is deleting raw files after the
  cache build (they're only needed again for rebuilds), or re-pointing
  `CLIMX_DATA_DIR`.
- **DDP hang in fit** → `devices=1` is already forced in fullres_train.py;
  never raise it on a shared box.
- **zarr 2/3** → the cluster env pins zarr 3 (the full-res path needs it).
  The lite Hydra pipeline on the cluster (quick worldmodel tests) writes
  prediction zarrs — if that ever trips, run lite experiments on WSL2.
- **`train.py data=full`** → deliberately raises `NotImplementedError`;
  full-res training is `scripts/fullres_train.py` (cache-based fit).

## 13. Out of scope / next steps

- Worldmodel on the full grid is NOT ported yet (`WorldModelEmulator.fit`
  raises `NotImplementedError` for cache dirs; its warm-start indices are
  lite arithmetic). Port = a windowed cache dataset + re-derived warm starts.
- Kaggle notebooks (`notebooks/kaggle-*.ipynb`) keep working as a legacy
  fallback — the cluster supersedes them for full-res runs.
