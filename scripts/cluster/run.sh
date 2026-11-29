#!/usr/bin/env bash
# Cluster launcher — runs one pipeline stage inside a tmux session so it
# survives SSH drops. Re-running an existing stage re-uses its session
# instead of double-launching.
#
#   bash scripts/cluster/run.sh <stage> [args...]
#
# Stages:
#   env-check   torch + CUDA + GPU sanity check
#   download    full-resolution raw data (~164 GB, hf-mirror, resumable)
#   check       verify the full raw layout (sizes + 192x288 grids)
#   cache       build the fp16+zstd cache stores (add --scenarios ssp126 &c.)
#   smoke       end-to-end full-grid smoke test (needs raw files)
#   train       full-res U-Net training (args go to scripts/fullres_train.py)
#   holdout     ssp370 2081-2100 local rnNSE holdout
#   tb          TensorBoard server (tunnel: ssh -L 6006:localhost:6006 ...)
#   submit      kaggle submission (FILE and MSG args required)
#
# Full output also lands in results/logs/<stage>.log (gitignored).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$SCRIPT_DIR/../.." && pwd)"
ENVSH="$SCRIPT_DIR/env.sh"
[ -f "$ENVSH" ] && source "$ENVSH"

usage() {
    echo "usage: run.sh <stage> [tag] [args...]   stages: env-check download check cache smoke train hydra holdout tb submit"
    exit 2
}
[ $# -ge 1 ] || usage
STAGE="$1"; shift || true

# Optional tag for stages you may run in PARALLEL (cache per scenario,
# concurrent train runs): `run.sh cache ssp126 --scenarios ssp126` ->
# session climx-cache-ssp126, log results/logs/cache-ssp126.log.
TAG=""
if [ $# -ge 1 ] && [[ "$1" != -* ]] && { [ "$STAGE" = cache ] || [ "$STAGE" = train ] || [ "$STAGE" = hydra ] || [ "$STAGE" = holdout ]; }; then
    TAG="-$1"; shift
fi

SESSION="climx-$STAGE$TAG"
LOGDIR="$REPO/results/logs"
LOG="$LOGDIR/$STAGE$TAG.log"
mkdir -p "$LOGDIR"

case "$STAGE" in
    env-check) CMD="python -c 'import torch; print(\"torch\", torch.__version__, \"| cuda available:\", torch.cuda.is_available(), \"|\", torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"NO GPU\")' && nvidia-smi" ;;
    download)  CMD="python -m climx_project.data download-full" ;;
    check)     CMD="python -m climx_project.data check-full" ;;
    cache)     CMD="python scripts/full_cache.py --no-upload $*" ;;
    smoke)     CMD="python scripts/fullres_smoke.py --local" ;;
    train)     CMD="python scripts/fullres_train.py $*" ;;
    hydra)     CMD="python train.py $*" ;;
    holdout)   CMD="python scripts/fullres_holdout.py $*" ;;
    tb)        CMD="tensorboard --logdir results/runs/tensorboard --port 6006 --bind_all" ;;
    submit)    CMD="python -m climx_project.submission submit $*" ;;
    *)         usage ;;
esac

# Per-run GPU override: RUNSH_CUDA=5 run.sh train foo ... (defaults to
# env.sh's CUDA_VISIBLE_DEVICES). Used for parallel runs on different cards.
if [ -n "${RUNSH_CUDA:-}" ]; then
    CMD="export CUDA_VISIBLE_DEVICES=$RUNSH_CUDA && $CMD"
fi

# Re-source env.sh INSIDE the pane: the tmux SERVER caches a global
# environment from whenever it first started, and that stale copy overrides
# the launching client's env (observed: CUDA_VISIBLE_DEVICES stuck at 3
# while env.sh said 4). Re-exporting in the pane guarantees env.sh wins.
if [ -f "$ENVSH" ]; then
    CMD="source $ENVSH && $CMD"
fi

# Activate the conda env named in env.sh (CLIMX_CONDA_ENV) inside the tmux
# pane — its shell only has the base hook, and every stage needs `climx`.
if [ -n "${CLIMX_CONDA_ENV:-}" ]; then
    CONDA_BASE="${CLIMX_CONDA_BASE:-$HOME/miniforge3}"
    CMD="source $CONDA_BASE/etc/profile.d/conda.sh && conda activate $CLIMX_CONDA_ENV && $CMD"
fi

if ! command -v tmux >/dev/null 2>&1; then
    echo "tmux is not installed (it's a system package, not a conda one)."
    echo "Run the stage in the foreground instead:  cd $REPO && $CMD"
    exit 1
fi

if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "session '$SESSION' already running — attach with:  tmux attach -t $SESSION"
    echo "log: $LOG"
    exit 0
fi

tmux new-session -d -s "$SESSION" -x 220 -y 50
tmux pipe-pane -t "$SESSION" -o "cat >> $LOG"
tmux send-keys -t "$SESSION" "cd $REPO && $CMD" Enter
echo "started '$SESSION' — attach:  tmux attach -t $SESSION"
echo "log: $LOG   (tail -f it without attaching)"
echo "detach again with Ctrl-b then d; sessions survive SSH drops."
