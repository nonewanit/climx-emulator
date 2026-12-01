# Papers → Deep-Model Add-Ons (branch `Mark`)

Two 2024–26 papers, adapted as bounded experiments ON TOP of the existing
pipeline, with **linear pattern scaling (LPS)** as the explicit comparison
target: on the Kaggle LB the ERM-trained NNs LOSE to LPS (unet −0.5437,
ffnn −0.5566 vs **lps −0.5424**) — the OOD-generalization gap both papers
attack. Analog native v9 (+0.10016 LB) stays the overall best entry; these
experiments fight for "best deep model" and the final-report story.

| paper | what it diagnoses | what we took | where |
|---|---|---|---|
| FOIL — *TSF for OOD Generalization via Invariant Learning* (arXiv:2406.09130, ICML 2024) | NNs learn scenario-specific correlations that break on unseen scenarios | the invariant-risk term of Eq. 10 — with the 3 training scenarios as FOIL's environments (real labels → no environment inference needed) + optional IRN loss | `models/unet_invariant.py` + `experiment=unet_invariant` |
| *Controlling Transient Amplification Improves Long-horizon Rollouts* (arXiv:2605.08856) | AR rollout drift comes from non-normal, non-commuting latent Jacobians | the two JVP training penalties (commutator + normality) on the ConvLSTM latent advance, fine-tuned from the base ckpt, zero inference cost | `scripts/worldmodel_cr.py` |

## Phase 1 — FOIL-lite U-Net

Loss (train only): `L = mean_e R_e + λ · Var_e(R_e)`, R_e = per-scenario
weighted MSE in the batch; batches are scenario-stratified (balanced
mix); `val_loss` stays the plain weighted MSE → checkpoint selection and
the holdout are directly comparable with `unet`. λ default 0.1
(`experiment.model.model_params.lambda_invariance`), IRN behind
`irn_loss: true`.

```bash
conda activate climx
python train.py experiment=unet_invariant                    # full run (GPU or CPU)
# λ grid if flat:
python train.py experiment=unet_invariant \
    experiment.model.model_params.lambda_invariance=0.3
# smoke (never clobbers real artifacts):
python train.py experiment=unet_invariant experiment.record=false \
    experiment.trainer.max_days=1200 experiment.trainer.max_epochs=1 \
    experiment.trainer.num_workers=0 experiment.logger.backend=none \
    experiment.model_dir=results/models/unet_invariant_smoke
```

Baselines & gate: unet −0.4289 local (same backbone, ERM), lps −0.4409
local / −0.5424 LB. **Adopt only if ≥ +0.01 local nNSE over unet.**

## Phase 2 — Commutativity-regularized worldmodel

Fine-tune from the base checkpoint (teacher-forced, rollout-aware
selection — the SOFT protocol) with the two penalties applied every
`--cr-every` batches on `--cr-sub-batch` probe samples:

```bash
# 0) base checkpoint (skip if results/models/worldmodel_base/worldmodel.ckpt exists)
#    NOTE: model_dir overrides passed to train.py MUST be ABSOLUTE paths —
#    Hydra chdirs into results/runs/<override_dirname>/ before the runner
#    resolves them, so a relative path lands inside the run dir. (The runners
#    now anchor relative overrides to the repo root, but absolute is still
#    the safe habit — and older checkouts don't have the fix.)
python train.py experiment=worldmodel experiment.record=false \
    experiment.model_dir=/workspace/groups/grp15/climx-emulator/results/models/worldmodel_base \
    experiment.logger.backend=none

# 1) CR fine-tune (paper KdV hyperparameters as defaults)
python scripts/worldmodel_cr.py \
    --base-ckpt results/models/worldmodel_base/worldmodel.ckpt \
    --epochs 8 --lr 1e-4 --lambda-comm 1e-4 --lambda-norm 1e-4 --cr-every 10

# 2) holdout (NOTE: the plain ckpt — the CR Lightning ckpt carries extra
#    hparams the holdout CLI cannot rebuild)
python -m climx_project.holdout worldmodel \
    --checkpoint results/models/worldmodel_cr/best-rollout-plain.ckpt

# 3) rollout stability profile (the report figure): base vs CR on the same
#    ssp370 2081- window, identical real warm start
python scripts/worldmodel_profile_compare.py \
    --ckpt-a results/models/worldmodel_base/worldmodel.ckpt --name-a base \
    --ckpt-b results/models/worldmodel_cr/worldmodel_cr.ckpt  --name-b cr \
    --days 730
```

CR baselines: worldmodel base −0.4482 (cluster same-machine holdout; Kaggle-era
base −0.4376), SOFT −0.4595. **Verdict (2026-12-02): no adoption.** CR holdout
−0.4547 (worse) and the rollout profile shows CR uniformly worse at every
horizon window (mean rollout RMSE 1.52 vs base 1.06; no flattening).
Interpretation: in this setting drift is dominated by scenario shift /
per-day forcing re-anchoring, not latent transient amplification (tau=7
window, daily forcings) — the paper's mechanism targets long unrolls through
a dynamics-carrying bottleneck. Confounded by the fine-tune itself (SOFT also
degraded the holdout); optional λ=0 control arm:
`python scripts/worldmodel_cr.py --base-ckpt ... --lambda-comm 0 --lambda-norm 0`

## Results (fill from results/scores.md / holdout runs)

| date | model | local nNSE (ssp370 holdout) | kaggle LB | commit |
|---|---|---|---|---|
| — | unet (ERM baseline) | −0.4289 | −0.54374 | 44421a9 |
| — | lps (linear regression) | −0.4409 | −0.54241 | f917a0d |
| — | worldmodel base | −0.4376 (Kaggle run) | – | 9bcffd8 |
| — | worldmodel base (cluster, 2026-12-02) | **−0.4482** ← same-machine CR baseline | – | fbdc76d |
| — | worldmodel+SOFT | −0.4595 | – | b349aad |
| 2026-12-01 | **unet_invariant (FOIL-lite)** | **−0.4188** — clears the +0.01 gate over unet (+0.0101); beats LPS by +0.0221 | parquet built + verified; LB pending | fbdc76d cluster run |
| 2026-12-02 | **worldmodel+CR (commutativity reg.)** | **−0.4547 vs base −0.4482 — gate NOT cleared** | – | 94a42a6 cluster run |
| 2026-12-02 | rollout profile (base vs CR, ssp370 2081-, 730 days) | base 1.06 mean / CR 1.52 mean RMSE — **CR worse at every horizon window**; no transient-suppression benefit in this setting | – | 1e22a7d |

## Implementation notes (why it is built this way)

- FOIL's environment-inference module (EM clustering + temporal label
  propagation) is skipped ON PURPOSE: ClimX ships real environment labels
  (ssp126/370/585). A stratified batch sampler guarantees every batch mixes
  all three, so the variance term is estimated every step.
- The invariant module subclasses `UNetModule`; it adds NO parameters, so
  checkpoints stay load-compatible and `predict()`/the shared evaluate()
  tail are inherited unchanged.
- CR's Jacobian-vector products run through `torch.func.jvp/vjp`
  (forward-over-reverse verified: gradients flow into the cell weights).
  The capture pass detaches states (penalties shape weights only) and
  flips the state encoders to eval() so BatchNorm running stats are not
  double-updated.
- CR saves THREE artifacts: the Lightning ckpt (CR hparams), a plain
  WorldModelModule Lightning ckpt for the holdout CLI, and an
  emulator-format save for predict/profiles.

## Kaggle submission (unet_invariant — recommended, one slot)

The parquet is built + verified on the cluster. The laptop's ~/.kaggle has the
token; the LB target to beat is LPS −0.54241:

```bash
scp grp15@<cluster>:~/climx-emulator/results/submissions/submission_unet_invariant.parquet \
    results/submissions/
python -m climx_project.submission verify results/submissions/submission_unet_invariant.parquet
python -m climx_project.submission submit results/submissions/submission_unet_invariant.parquet \
    "FOIL-lite unet (scenario-invariant)"
# then update the kaggle LB column in results/scores.md
```

## Follow-ups / loose ends

- Optional λ=0 control arm for the CR negative result (10 min, disentangles
  "fine-tune hurt" from "CR hurt"): `--lambda-comm 0 --lambda-norm 0`.
- If FOIL-lite beats LPS on the LB: seed trio (7/42/123) of unet_invariant
  for an ensemble submission (see docs/EXPERIMENTS.md rules).
- The corrector add-on (third_party/analog/native/nn_corrector.py) can now be
  trained on FOIL-lite member fields instead of analog — strongest NN backbone.
