"""Commutativity-regularization fine-tune for the lite worldmodel.

Implements "Controlling Transient Amplification Improves Long-horizon
Rollouts" (Pervez & Locatello, arXiv:2605.08856) on the tau-window ConvLSTM:

  Diagnosis: autoregressive rollout drift is driven by TRANSIENT
  AMPLIFICATION — the latent Jacobians J_t along a rollout are non-normal and
  non-commuting, so the propagator ||J_{T-1}...J_0|| can far exceed the
  spectral-norm bound even when every step is contractive. This is the
  structural mechanism behind the worldmodel's rollout instability ("best
  ROLLER" checkpoint selection is a symptom, not a cure).

  Method: two auxiliary TRAINING losses on the latent advance map
  G(feat, z) = ConvLSTMCell(feat, z) with z = (h, c), estimated with a single
  random probe v (Hutchinson) per active minibatch, every `cr_every` batches:

    commutator   L_comm = || [J_1, J_2] v ||^2        (cross-step compounding)
    normality    L_norm = || (J^T J - J J^T) v ||^2   (within-step transients)

  where J_1 = dG/dz at (z_1, feat_1) and J_2 = dG/dz at (z_2, feat_2) are the
  adjacent teacher-forced steps of the current batch (z_2 = G(feat_1, z_1)
  exactly). All Jacobian-vector products run through torch.func.jvp/vjp
  (forward-over-reverse verified: gradients flow into the cell's weights).
  The states/feats are detached, so the penalties shape the WEIGHTS only.
  The state encoders are flipped to eval() during the capture pass so their
  BatchNorm running stats are not double-updated. Inference is untouched —
  zero rollout-time cost (paper Appendix C).

  Fine-tune protocol mirrors scripts/worldmodel_soft.py: load the pretrained
  base, plain teacher forcing (history mask / scheduled sampling OFF), LR
  1e-4, rollout-aware checkpoint selection (best ROLLER), then holdout via
  the saved plain checkpoint.

Outputs (out dir):
  best-rollout-*.ckpt            Lightning ckpt (CR hyperparameters inside)
  best-rollout-plain.ckpt        SAME weights re-encoded as a plain
                                 WorldModelModule ckpt — this is the file to
                                 pass to `python -m climx_project.holdout
                                 worldmodel --checkpoint ...` (the holdout CLI
                                 rebuilds via WorldModelModule and must not
                                 see the CR hyperparameters)
  worldmodel_cr.ckpt             emulator-format save (predict()/rollout use)

Run:
  python scripts/worldmodel_cr.py \
      --base-ckpt results/models/worldmodel_base/worldmodel.ckpt \
      --epochs 8 --lr 1e-4 \
      --lambda-comm 1e-4 --lambda-norm 1e-4 --cr-every 10 \
      --out results/models/worldmodel_cr
Smoke:
  python scripts/worldmodel_cr.py --base-ckpt ... --max-days 400 --epochs 1
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch
from torch.func import jvp, vjp
from torch.utils.data import DataLoader

import climx_project  # noqa: F401  (vendor + env + compat patches)
from climx_project import paths, preprocess
from climx_project.models.unet import DEFAULT_VARIABLE_WEIGHTS
from climx_project.models.train_utils import run_trainer
from climx_project.models.worldmodel import (
    RolloutMonitor, WorldModelEmulator, WorldModelModule,
    _WindowDataset, _to_numpy_per_scenario)
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("worldmodel_cr")

# hparams that belong to the CR wrapper, not to WorldModelModule's signature.
CR_KEYS = ("lambda_comm", "lambda_norm", "cr_every", "cr_sub_batch")


class WorldModelCRModule(WorldModelModule):
    """WorldModelModule + the two JVP-based transient-amplification penalties.

    The extra keys live in hparams via a second save_hyperparameters() call
    (Lightning inheritance pattern); the state_dict is IDENTICAL to the
    parent's (no new parameters), so base checkpoints load strict=True.
    """

    def __init__(self, lambda_comm=1e-4, lambda_norm=1e-4, cr_every=10,
                 cr_sub_batch=8, **wm_kwargs):
        super().__init__(**wm_kwargs)
        self.save_hyperparameters()
        self.lambda_comm = float(lambda_comm)
        self.lambda_norm = float(lambda_norm)
        self.cr_every = int(cr_every)
        self.cr_sub_batch = int(cr_sub_batch)

    # ------------------------------------------------------------- penalties

    def _adjacent_states(self, f, history):
        """Re-run the teacher-forced window loop on (a slice of) the batch,
        capturing each step's (feat, z_before, z_after) with all tensors
        DETACHED. z_after of step k IS z_before of step k+1, so consecutive
        entries are exactly G(feat_k) evaluated at consecutive rollout states.

        The state encoders (encs1/encs2 — the only BatchNorm modules on this
        path) are temporarily set to eval() so the capture pass does not
        double-update their running stats (the main forward already updated
        them with the full batch)."""
        encs = (self.encs1, self.encs2)
        was = [m.training for m in encs]
        for m in encs:
            m.eval()
        try:
            b = f.shape[0]
            hist_p = self._pad(history)
            h, c = self._init_hidden(b, f.device)
            steps = []
            with torch.no_grad():
                for k in range(self.tau):
                    feat = self.encode_state(hist_p[:, k]).detach()
                    h_b, c_b = h.detach(), c.detach()
                    h, (h, c) = self.lstm(feat, (h, c))
                    steps.append((feat, h_b, c_b, h.detach(), c.detach()))
        finally:
            for m, w in zip(encs, was):
                m.train(w)
        return steps

    @staticmethod
    def _make_advance(cell, feat):
        """Latent advance map G_feat: (h, c) -> (h', c') at fixed input feat."""
        def fn(h, c):
            h2, (h2, c2) = cell(feat, (h, c))
            return h2, c2
        return fn

    def _cr_penalties(self, f, history, pair):
        """(L_comm, L_norm) via torch.func jvp/vjp on the adjacent pair.

        commutator: [J_1, J_2] v = J_1(J_2 v) - J_2(J_1 v)      (4 jvps)
        normality:  (J^T J - J J^T) v = J^T(J v) - J(J^T v)     (2 jvps + vjp)
        """
        steps = self._adjacent_states(f, history)
        feat1, h1b, c1b, _, _ = steps[pair]
        feat2, h2b, c2b, _, _ = steps[pair + 1]
        fn1 = self._make_advance(self.lstm, feat1)
        fn2 = self._make_advance(self.lstm, feat2)
        z1, z2 = (h1b, c1b), (h2b, c2b)
        v = (torch.randn_like(h1b), torch.randn_like(c1b))

        _, j2v = jvp(fn2, z2, v)
        _, j1v = jvp(fn1, z1, v)
        _, a = jvp(fn1, z1, j2v)          # J_1 J_2 v
        _, b = jvp(fn2, z2, j1v)          # J_2 J_1 v
        l_comm = sum((x - y_).square().mean() for x, y_ in zip(a, b))

        _, pb = vjp(fn1, *z1)             # pullback: cotangent -> J_1^T cotangent
        jv = jvp(fn1, z1, v)[1]
        jtjv = pb((jv[0], jv[1]))         # J_1^T J_1 v
        jjtv = jvp(fn1, z1, pb((v[0], v[1])))[1]   # J_1 J_1^T v
        l_norm = sum((x - y_).square().mean() for x, y_ in zip(jtjv, jjtv))
        return l_comm, l_norm

    # ------------------------------------------------------------- Lightning

    def training_step(self, batch, batch_idx):
        f, history, y = batch
        # Plain teacher-forced fit (the fine-tune disables history masking
        # and scheduled sampling at construction; see module params).
        loss = self._step((f, history, y), "train")
        if (self.lambda_comm > 0 or self.lambda_norm > 0) \
                and batch_idx % self.cr_every == 0:
            sb = min(self.cr_sub_batch, f.shape[0])
            # Cycle the adjacent pair so all tau-1 pairs get regularized.
            pair = batch_idx % max(1, self.tau - 1)
            l_comm, l_norm = self._cr_penalties(f[:sb], history[:sb], pair)
            self.log("train_cr_comm", l_comm.detach(), prog_bar=False,
                     on_step=False, on_epoch=True, sync_dist=True)
            self.log("train_cr_norm", l_norm.detach(), prog_bar=False,
                     on_step=False, on_epoch=True, sync_dist=True)
            loss = loss + self.lambda_comm * l_comm + self.lambda_norm * l_norm
            self.log("train_loss_total", loss.detach(), prog_bar=False,
                     on_step=False, on_epoch=True, sync_dist=True)
        return loss

    def validation_step(self, batch, batch_idx):
        # Teacher-forced only — identical to the parent (val_loss comparable
        # with the base/SOFT runs); rollout quality is watched by the
        # RolloutMonitor callback, as in every worldmodel run.
        return self._step(batch, "val")


class PlainRolloutCheckpoint(ModelCheckpoint):
    """ModelCheckpoint that ALSO re-encodes the best weights as a plain
    WorldModelModule Lightning ckpt on every save, so the holdout CLI
    (which rebuilds via the parent class signature) can load them."""

    def __init__(self, *args, plain_path=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._plain_path = plain_path

    def on_validation_epoch_end(self, trainer, pl_module):
        super().on_validation_epoch_end(trainer, pl_module)
        best = self.best_model_path
        if not best or not Path(best).exists() or not self._plain_path:
            return
        # Manual re-encode: NEVER construct a LightningModule inside a
        # callback hook — save_hyperparameters() walks the call-stack frames
        # to collect init args, and callback frames (fn(trainer, ..., *args))
        # break that introspection (KeyError: 'args', seen on the cluster).
        # The Lightning ckpt on disk already carries state_dict +
        # hyper_parameters; strip the CR keys and re-save verbatim.
        best_ckpt = torch.load(best, map_location="cpu", weights_only=False)
        clean = {k: v for k, v in best_ckpt["hyper_parameters"].items()
                 if k not in CR_KEYS}
        torch.save({"state_dict": best_ckpt["state_dict"],
                    "hyper_parameters": clean,
                    "pytorch-lightning_version": pl.__version__,
                    "epoch": 0, "global_step": 0}, self._plain_path)


def _save_plain(module: WorldModelCRModule, path: Path) -> None:
    """Write a WorldModelModule-compatible Lightning ckpt (parent signature).

    Manual dict write — no WorldModelModule construction (see
    PlainRolloutCheckpoint: save_hyperparameters() frame-walking is unsafe
    outside a plain module-level call stack)."""
    clean = {k: v for k, v in module.hparams.items() if k not in CR_KEYS}
    torch.save({"state_dict": module.state_dict(),
                "hyper_parameters": clean,
                "pytorch-lightning_version": pl.__version__,
                "epoch": 0, "global_step": 0}, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-ckpt", required=True,
                    help="pretrained base model (emulator.save() format)")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--max-days", type=int, default=0,
                    help=">0 = smoke split on the first N days per scenario")
    ap.add_argument("--lambda-comm", type=float, default=1e-4,
                    help="commutator penalty weight (paper KdV table: 1e-4)")
    ap.add_argument("--lambda-norm", type=float, default=1e-4,
                    help="normality penalty weight (paper KdV table: 1e-4)")
    ap.add_argument("--cr-every", type=int, default=10,
                    help="apply the penalties every K-th minibatch "
                         "(paper: every 10th; ~10-30%% train overhead)")
    ap.add_argument("--cr-sub-batch", type=int, default=8,
                    help="samples of the batch used for the JVP probes")
    ap.add_argument("--rollout-days", type=int, default=60)
    ap.add_argument("--rollout-patience", type=int, default=8)
    ap.add_argument("--out", default=str(paths.MODELS_DIR / "worldmodel_cr"),
                    help="checkpoint dir")
    args = ap.parse_args()

    pre = preprocess.load_preprocessed()
    X_train, y_train = pre["X_train"], pre["y_train"]

    # Load the base (load() rebuilds the module from the ckpt's params and
    # sets feature/target vars), then re-wrap its weights in the CR module.
    base_emu = WorldModelEmulator(dict(
        n_in=22, n_out=7, base_channels=64, tau=7, learning_rate=args.lr,
        variable_weights=list(DEFAULT_VARIABLE_WEIGHTS),
        pad_to=[16, 32], skip_connections=False,
        history_mask_prob=0.0, scheduled_sampling=0.0))
    base_emu.load(args.base_ckpt)
    tau = int(base_emu.model.tau)
    logger.info("base loaded: feature_vars=%s target_vars=%s",
                base_emu.feature_vars, base_emu.target_vars)

    cr_params = dict(base_emu.model_params,
                     learning_rate=args.lr,
                     history_mask_prob=0.0,
                     scheduled_sampling=0.0)
    module = WorldModelCRModule(
        lambda_comm=args.lambda_comm, lambda_norm=args.lambda_norm,
        cr_every=args.cr_every, cr_sub_batch=args.cr_sub_batch, **cr_params)
    module.load_state_dict(base_emu.model.state_dict(), strict=True)

    # Same split convention as fit()/SOFT: train 2015-2080, val from tau days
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

    train_ds = _WindowDataset(xs_tr, ys_tr, tau)
    val_ds = _WindowDataset(xs_val, ys_val, tau)
    logger.info("CR train windows %d, val windows %d (tau=%d, lambda_comm=%g, "
                "lambda_norm=%g, every %dth batch, %d probe samples)",
                len(train_ds), len(val_ds), tau,
                args.lambda_comm, args.lambda_norm, args.cr_every,
                args.cr_sub_batch)

    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                          num_workers=args.num_workers)
    val_dl = DataLoader(val_ds, batch_size=args.batch, shuffle=False,
                        num_workers=args.num_workers)

    # Rollout-aware selection, same as fit()/SOFT: pick the best ROLLER.
    # run_trainer keeps the passed callbacks FIRST, so the rollout checkpoint
    # is trainer.checkpoint_callback and the post-fit load uses the best roller.
    scen = "ssp370" if "ssp370" in xs_val else next(iter(xs_val))
    days = args.rollout_days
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
                  PlainRolloutCheckpoint(
                      monitor="val_rollout_rmse", mode="min",
                      save_top_k=1, save_last=False,
                      dirpath=str(out_dir),
                      filename="best-rollout-{epoch:02d}-{val_rollout_rmse:.4f}",
                      plain_path=str(out_dir / "best-rollout-plain.ckpt")),
                  EarlyStopping(monitor="val_rollout_rmse", mode="min",
                                patience=args.rollout_patience, min_delta=1e-4,
                                verbose=True, check_on_train_epoch_end=False),
              ])

    module = run_trainer(
        module,
        lambda ckpt: WorldModelCRModule.load_from_checkpoint(ckpt),
        train_dl, val_dl, tp)

    # Emulator-format save: strip the CR keys so WorldModelEmulator.load()
    # can rebuild a plain WorldModelModule around these weights.
    out_emu = WorldModelEmulator(
        {k: v for k, v in module.hparams.items() if k not in CR_KEYS})
    out_emu.model = module          # state_dict identical to the parent's
    out_emu.feature_vars = base_emu.feature_vars
    out_emu.target_vars = base_emu.target_vars
    out_dir.mkdir(parents=True, exist_ok=True)
    out_emu.save(out_dir / "worldmodel_cr.ckpt")
    _save_plain(module, out_dir / "best-rollout-plain.ckpt")

    logger.info("CR_DONE — checkpoints in %s; score with: "
                "python -m climx_project.holdout worldmodel --checkpoint %s",
                out_dir, out_dir / "best-rollout-plain.ckpt")


if __name__ == "__main__":
    main()
