"""SOFT fine-tune for the lite worldmodel.

Implements Stage 2 of "Nipping the Butterfly Effect in the Bud:
Self-Output Fine-Tuning for Autoregressive Weather Prediction"
(arXiv:2607.21080), mapped onto the tau-window ConvLSTM:

  Stage 1: pretrained base (teacher forcing + scheduled sampling) — existing
           worldmodel training (train.py experiment=worldmodel).
  Stage 2 (this script): a FROZEN copy of the base generates one-step
           self-outputs  yhat[t] = f_base(f_t, y[t-tau:t])  (stopgrad via
           no_grad); the model is then fine-tuned on windows whose LAST
           history slot is yhat[t-1] — the biased input the model will see
           from itself at inference — predicting y_t. Inference afterwards is
           the standard AR rollout (predict() unchanged).

The one-step self-output is the paper's X̂_t = stopgrad[f_base(X_{t-dt})];
the tau-window map is: real history y[t-tau+1:t-1] plus generated yhat[t-1].

Run:
  python scripts/worldmodel_soft.py \
      --base-ckpt results/models/worldmodel_base/worldmodel.ckpt \
      --epochs 8 --lr 1e-4 --out results/models/worldmodel_soft
then score it:
  python -m climx_project.holdout worldmodel \
      --checkpoint <out>/best-rollout-*.ckpt
"""
import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import climx_project  # noqa: F401  (vendor + env + compat patches)
from climx_project import paths, preprocess
from climx_project.models.unet import DEFAULT_VARIABLE_WEIGHTS
from climx_project.models.train_utils import run_trainer
from climx_project.models.worldmodel import (
    SoftWindowDataset, WorldModelEmulator, WorldModelModule, RolloutMonitor,
    _WindowDataset, _to_numpy_per_scenario, generate_biased_states)
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from torch.utils.data import DataLoader

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("worldmodel_soft")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-ckpt", required=True,
                    help="pretrained base model (emulator.save() .ckpt format)")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4,
                    help="fine-tune LR (paper uses ~3e-5 peak; our pretrain is 1e-3)")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--max-days", type=int, default=0,
                    help=">0 = smoke split on the first N days per scenario")
    ap.add_argument("--out", default=str(paths.MODELS_DIR / "worldmodel_soft"),
                    help="checkpoint dir")
    args = ap.parse_args()

    pre = preprocess.load_preprocessed()
    X_train, y_train = pre["X_train"], pre["y_train"]

    emulator = WorldModelEmulator(dict(
        n_in=22, n_out=7, base_channels=64, tau=7, learning_rate=args.lr,
        variable_weights=list(DEFAULT_VARIABLE_WEIGHTS),
        pad_to=[16, 32], skip_connections=False,
        history_mask_prob=0.0, scheduled_sampling=0.0))
    emulator.load(args.base_ckpt)
    tau = int(emulator.model.tau)
    logger.info("base loaded: feature_vars=%s target_vars=%s",
                emulator.feature_vars, emulator.target_vars)

    # Same split convention as fit(): train 2015-2080, val from tau days
    # BEFORE 2081 (real history for every val window).
    if args.max_days > 0:
        n = int(X_train.sizes["time"])
        cut = max(tau + 2, int(n * 0.8))
        val_n = max(tau + 2, args.max_days // 4)
        logger.info("smoke split: %d days total, train %d / val %d", n, cut, val_n)
        X_tr_ds = X_train.isel(time=slice(0, min(cut, args.max_days)))
        y_tr_ds = y_train.isel(time=slice(0, min(cut, args.max_days)))
        X_val_ds = X_train.isel(time=slice(cut, cut + val_n))
        y_val_ds = y_train.isel(time=slice(cut, cut + val_n))
    else:
        val_start = str((pd.Timestamp("2081-01-01")
                         - pd.Timedelta(days=tau)).date())
        X_tr_ds = X_train.sel(time=slice("2015-01-01", "2080-12-31"))
        y_tr_ds = y_train.sel(time=slice("2015-01-01", "2080-12-31"))
        X_val_ds = X_train.sel(time=slice(val_start, "2100-12-31"))
        y_val_ds = y_train.sel(time=slice(val_start, "2100-12-31"))

    xs_tr = _to_numpy_per_scenario(X_tr_ds)
    ys_tr = _to_numpy_per_scenario(y_tr_ds)
    xs_val = _to_numpy_per_scenario(X_val_ds)
    ys_val = _to_numpy_per_scenario(y_val_ds)

    # Stage 2a: frozen base generates one-step self-outputs over ALL train days.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    emulator.model = emulator.model.to(device).eval()
    yhats = {}
    for scen in xs_tr:
        logger.info("generating biased states: %s (%d days)", scen, xs_tr[scen].shape[0])
        yhats[scen] = generate_biased_states(emulator.model, xs_tr[scen],
                                             ys_tr[scen], device=device)

    train_ds = SoftWindowDataset(xs_tr, ys_tr, yhats, tau)
    val_ds = _WindowDataset(xs_val, ys_val, tau)
    logger.info("SOFT train windows %d, val windows %d (tau=%d)",
                len(train_ds), len(val_ds), tau)

    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                          num_workers=args.num_workers)
    val_dl = DataLoader(val_ds, batch_size=args.batch, shuffle=False,
                        num_workers=args.num_workers)

    # Rollout-aware selection, same as fit(): pick the best ROLLER, not the
    # best teacher-forced validator.
    scen = "ssp370" if "ssp370" in xs_val else next(iter(xs_val))
    days = 60
    n = min(days, xs_val[scen].shape[0] - tau)
    if n < 10:
        raise RuntimeError(f"rollout window too short ({n} days)")
    init = ys_val[scen][:tau]
    out_dir = Path(args.out)
    tp = dict(max_epochs=args.epochs, batch_size=args.batch,
              num_workers=args.num_workers, accelerator="auto", devices=1,
              model_path=str(out_dir),
              callbacks=[
                  RolloutMonitor(xs_val[scen][tau:tau + n],
                                 ys_val[scen][tau:tau + n], init),
                  ModelCheckpoint(monitor="val_rollout_rmse", mode="min",
                                  save_top_k=1, save_last=False,
                                  dirpath=str(out_dir),
                                  filename="best-rollout-{epoch:02d}-{val_rollout_rmse:.4f}"),
                  EarlyStopping(monitor="val_rollout_rmse", mode="min",
                                patience=8, min_delta=1e-4, verbose=True,
                                check_on_train_epoch_end=False),
              ])

    emulator.model = run_trainer(
        emulator.model,
        lambda ckpt: WorldModelModule.load_from_checkpoint(ckpt),
        train_dl, val_dl, tp)

    out_dir.mkdir(parents=True, exist_ok=True)
    emulator.save(out_dir / "worldmodel_soft.ckpt")
    logger.info("SOFT_DONE — checkpoints in %s (holdout with "
                "best-rollout-*.ckpt via python -m climx_project.holdout "
                "worldmodel --checkpoint ...)", out_dir)


if __name__ == "__main__":
    main()
