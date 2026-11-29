# Native (192×288) daily analog emulator — arsen123, session 9 (MIT)

Vendored source of the native-resolution pipeline from the public notebook
`arsen123/climx-native-gmst-analog-emulator` (Kaggle climx-main-track, session-9
update). Public score 0.10015. The notebook itself is a lite-grid walkthrough;
the native pipeline lives here in the notebook's attached source zip
(`source_manifest.json` carries the upstream SHA-256 of every file, unmodified).

## What it does

Daily tas/tasmax/tasmin/pr fields = a native training-weather year (pool:
historical + training SSPs) shifted by a per-cell/monthly pattern-scaled forced
change between its smoothed GMST and the target GMST, with a seasonal
quantile-delta mapping for precipitation (v7 config = `candidate9.json`).
15 ETCCDI indices are computed on GPU by `v3/gidx.py` (validated by the author
against `ClimX/src/indices_xclim.py`), then averaged unweighted over K=160
realizations (organizer-compliant: same draws for all indices and cells).

## Pipeline (each step idempotent/resumable)

```
dl2.py <scenario>      download the 5 full-res NetCDFs from HF        (we: data/full/raw, symlinked)
prep_sc.py <scenario>  NetCDF -> (T, 55296) float32 .npy in cache/
v3/compact.py <sc>     -> cland/ land-only (T, 27871) int16/f16 + monthly stats + GMST
v3/compact_ocean.py    -> cocean/ same for ocean cells (unscored; assemble asserts finite)
v3/prep_q.py <scs>     per-season daily quantiles (cland/{sc}_{var}_q.npy)
prep_month9.py         monthly +/-30d rain quantiles (cland/{sc}_pr_qm.npy)
validate6.py <tgt> ... leave-one-scenario-out holdout (gate: ssp370 ~0.180)
final9.py              K=160 final emulation of ssp245 (land, then DOMAIN=ocean)
assemble9.py           -> submission parquet (schema check vs sample)
```

Inputs beyond the data: `landmask.npy` (192×288 AR6 mask; regenerated from the
RLE in `ClimX/rnNSE.py`), the lite forcing files (`CLIMX_LITE`, for forcing ->
GMST models), and `cache/hist_*` (1961-1991 thresholds for WSDI/CSDI/R95p).

## Our cluster runner

`scripts/cluster/` — `run_native.sh` in the cluster scratch dir
(`/workspace/groups/grp15/nb-research/analog_out/run_native.sh`) drives the
stages above in tmux (`climx-analog`), pointing `CLIMX_ROOT` at this directory,
with disk-quota hygiene (SSP caches deleted after compaction) and two extra
gates: `check_gidx_ours.py` (GPU indices vs our official-xclim GT for ssp370
2081-2100) and the `gm.py` LOSO GMST table.

## Compliance

Same as the lite walkthrough: daily fields only, official index definitions,
unweighted realization averaging on indices. MIT license (see LICENSE; the
organizer metric/index code retains the IPL-UV notice in ClimX/LICENSE).
