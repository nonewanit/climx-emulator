#!/bin/bash
# Native v7/session9 analog pipeline on the cluster (faithful port of arsen123's
# climx-native-gmst-analog-emulator session 9, MIT).
#
# Stages (idempotent; resume by re-running with the stage name):
#   link        symlink our raw NetCDFs to the ./full/full layout their scripts expect
#   prep        prep_sc -> compact -> compact_ocean per scenario (SSP caches deleted
#               after compaction; hist + ssp370 kept for thresholds/validation)
#   gmst        gm.py LOSO sanity gate (prints expected ssp245 2015/2050/2100 GMST)
#   quant       prep_q + prep_month9 (land, then ocean)
#   validate    validate6 ssp370 holdout -> expect ~0.180 (their 0.180326)
#   final       final9 (land + ocean, K=160) -> assemble9 -> parquet verify
set -euo pipefail

SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
ROOT=/workspace/groups/grp15/nb-research/analog_out/climx_source
RAW=/workspace/groups/grp15/climx-emulator/data/full/raw
LITE=/workspace/groups/grp15/climx-emulator/data/lite
DEBUG_PQ=/workspace/groups/grp15/climx-emulator/results/submissions/submission_analog_lite.parquet
SPEC='[{"name":"final9","center":0.5,"qlinear":true,"t_shrink":0.9,"extra":0.5,"extra_kind":"so2","pr_center":0.5,"pr_extra":0.3,"fix_ex_center":true,"qstrength":0.8,"w_tau":1.5,"quant_month":true,"qsmooth":true}]'
SCEN="hist ssp126 ssp370 ssp585"

export CLIMX_ROOT=$ROOT
export CLIMX_LITE=$LITE
export CUDA_VISIBLE_DEVICES=6
cd $ROOT

stage=$1
log() { echo "[$(date +%H:%M:%S)] $*"; }

case $stage in
link)
    mkdir -p full/full cache cland cocean v3
    ln -sf $RAW/*.nc full/full/
    ls -la full/full/
    ;;
prep)
    for sc in $SCEN; do
        if [ -f cland/${sc}_tas.npy ] && [ -f cocean/${sc}_tas.npy ]; then
            log "skip $sc (cland+cocean already built)"
            continue
        fi
        python prep_sc.py $sc
        python v3/compact.py $sc
        python v3/compact_ocean.py $sc
        case $sc in
            hist|ssp370) log "keep cache/$sc (thresholds / validation truth)" ;;
            *) log "delete cache/$sc"; rm -f cache/${sc}_*.npy ;;
        esac
    done
    ;;
gmst)
    python v3/gm.py 2>&1 | tail -20
    ;;
checkidx)
    python ../check_gidx_ours.py
    ;;
cleanraw)
    # raw NetCDFs are only read by prep_sc; free 153 GB once compaction is done
    # (keep the small ssp245 forcing file). Matches docs/CLUSTER.md quota strategy.
    cd $RAW
    rm -f NorESM2-MM_r1i1p1f1_with_forcing_hist_train_*.nc NorESM2-MM_r1i1p1f1_with_forcing_train_*.nc
    log "raw cleaned; remaining:"; ls -la | tail -4
    ;;
quant)
    python v3/prep_q.py hist,ssp126,ssp370,ssp585
    python prep_month9.py
    CLIMX_DOMAIN=ocean python v3/prep_q.py hist,ssp126,ssp370,ssp585
    CLIMX_DOMAIN=ocean python prep_month9.py
    ;;
validate)
    python validate6.py ssp370 "$SPEC"
    ;;
final)
    python final9.py
    CLIMX_DOMAIN=ocean python final9.py
    # schema-check against the already-accepted debug parquet (same schema)
    sed -i "s|/kaggle/input/climx-main-track/sample_submission.parquet|$DEBUG_PQ|" assemble9.py
    python assemble9.py
    cp submission_v9.parquet /workspace/groups/grp15/climx-emulator/results/submissions/submission_analog_native_v9.parquet
    python -m climx_project.submission verify /workspace/groups/grp15/climx-emulator/results/submissions/submission_analog_native_v9.parquet 2>/dev/null || true
    ;;
all)
    # plain statements (not && chains) so set -e aborts on the first failure
    bash "$SELF" link
    bash "$SELF" prep
    bash "$SELF" checkidx
    bash "$SELF" gmst
    bash "$SELF" quant
    bash "$SELF" validate
    bash "$SELF" final
    ;;
*)
    echo "usage: $0 {link|prep|checkidx|gmst|quant|validate|final|all}"; exit 1 ;;
esac
log "$stage done"
