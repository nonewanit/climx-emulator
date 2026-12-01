| date | model | local nNSE (SSP370 holdout) | parquet | kaggle LB | commit |
|---|---|---|---|---|---|
| 2026-10-24 | climatology | -0.6460 | submission_climatology.parquet | -0.61699 | b1e3832 |
| 2026-10-24 | lps | -0.4409 | submission_lps.parquet | -0.54241 | f917a0d |
| 2026-10-24 | ffnn | -0.4247 | submission_ffnn.parquet | -0.55664 | c33eb2f |
| 2026-11-06 | unet | -0.4380 | submission_unet.parquet | -0.54374 | kaggle-gpu-run |
| 2026-11-07 | unet | -0.4340 | submission_unet.parquet | - | edeb04d (20 epochs, early stop) |
| 2026-11-07 | unet (skips ON) | -0.4348 | - | - | 44421a9 (A/B arm A) |
| 2026-11-07 | unet (skips OFF) | -0.4289 | submission_unet.parquet | - | 44421a9 (A/B arm B — best lite U-Net) |
| 2026-11-16 | unet (metric weights) | -0.4415 | - | - | bbbafc4 (scorer-derived loss — negative on lite; confounded by LR + sync_dist) |
| 2026-11-29 | unet_full (5ep) | -0.6048 | submission_unet_full.parquet | – | ec320ae |
| 2026-11-29 | worldmodel (lite, best local ckpt) | -0.4737 | – | – | holdout rerun |
| 2026-11-29 | worldmodel | -0.4378 | submission_worldmodel.parquet | - | 9bcffd8 |
| 2026-11-29 | worldmodel+SOFT (lite, CLI holdout) | -0.4595 | – | – | SOFT arXiv:2607.21080 |
| 2026-11-29 | worldmodel base (lite, CLI holdout) | -0.4376 | – | – | fresh pretrain, best-roller ep03 |
| 2026-11-29 | analog lite debug (4 members) | +0.14659 (lite diag, non-native metric) | submission_analog_lite.parquet | **-0.46408** | 8d1d02d — best LB entry; beats every NN; native v7 next |
| 2026-11-30 | analog native v9 (160 members) | **0.180326 (ssp370, exact repro of public 0.180326)** | submission_analog_native_v9.parquet | **+0.10016** | dfdf438 — full session9 pipeline on cluster; matches public 0.10015; best entry by far |
| 2026-12-01 | unet_invariant (FOIL-lite) | -0.4188 | submission_unet_invariant.parquet | - | 08ac0f4 — cluster run; +0.0101 over unet (gate cleared), beats LPS -0.4409 by +0.0221; LB pending |
