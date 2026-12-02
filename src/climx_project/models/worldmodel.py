"""World-model emulator (Phase C): temporal conditioning + autoregressive rollout.

The proposal's Phase C: a tau-day window of past states as additional input —
realized with a ConvLSTM (Shi et al. 2015) at the encoder bottleneck — trained
with teacher forcing, rolled out autoregressively at inference, with a
stability analysis quantifying error accumulation.

Architecture (per day t):
    f_t (22 forcing ch) --[forcing encoder]--> f_feat            (2b, H/4, W/4)
    x_{t-tau..t-1}      --[state encoder, shared]--> tau frames  (2b, H/4, W/4)
    tau frames          --[ConvLSTM, hidden 2b]--> h              (2b, H/4, W/4)
    cat(up(h), up(f_feat)) --[decoder]--> x_t                    (7, H, W)

Training: teacher forcing — the window holds REAL states (x_train data), with
two optional regularizers that make the rollout behave:
  - history_mask_prob: fraction of windows replaced by a learned "missing
    history" prior. This is what inference sees during the spin-up (the first
    tau days of a rollout have no history), so the model must have seen it.
  - scheduled_sampling: fraction of batches whose window is a short rollout of
    the model's OWN predictions (anchored at the true oldest state), so the
    model trains against its own error distribution.

Inference (`predict`): sequential autoregressive rollout. The first tau days
use the learned missing-history prior (zero anomaly = climatology prior, since
the target space is stationarized anomalies); every following day consumes the
previous tau PREDICTED states. Encoded states are cached so each state is
encoded once, not tau times.

Targets live in the starter's SCALED-ANOMALY space, exactly like the U-Net, so
`evaluate()` (reversal, indices, shared tail) works unchanged. Stationarization
reversal is deterministic and additive, so anomaly-space RMSE per day equals
raw-space RMSE per day — `rollout_profile` is directly physical.
"""

import logging
import time
from pathlib import Path

import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn as nn
import xarray as xr
from torch.utils.data import DataLoader, Dataset

# Imported AFTER `import climx_project` (vendor sys.path activation).
from src.models.emulator import Emulator

from .train_utils import run_trainer
from .unet import DEFAULT_VARIABLE_WEIGHTS, TARGET_VARIABLE_ORDER, DoubleConv

logger = logging.getLogger(__name__)

# The 22 preprocessed forcing channels, in the order preprocess.py writes
# X_train.nc (5 GHG + 15 aerosol-split + 2 seasonal). Needed so a checkpoint
# loaded via from_checkpoint() can select X[self.feature_vars]; fit() warns if
# the actual files ever diverge from this contract.
FORCING_VARIABLE_ORDER = [
    "CO2_LBC", "N2O_LBC", "CH4_LBC", "CFC11eq_LBC", "CF2CL2_LBC",
    "BC_AX_positive", "BC_AX_negative", "BC_AX_zeros_mask",
    "BC_N_positive", "BC_N_negative", "BC_N_zeros_mask",
    "SO2_positive", "SO2_negative", "SO2_zeros_mask",
    "SO4_PR_positive", "SO4_PR_negative", "SO4_PR_zeros_mask",
    "OM_NI_positive", "OM_NI_negative", "OM_NI_zeros_mask",
    "sin_doy", "cos_doy",
]


def _pbar(iterable=None, *, desc=None, total=None):
    """Progress bar: tqdm.notebook widgets inside a notebook kernel; plain
    tqdm in a real terminal; DISABLED in notebook subprocesses and redirected
    logs, where \r-updated text bars would render as one line per refresh
    (same capture problem as Lightning's bars — see
    train_utils.is_real_terminal; the callers log progress lines instead)."""
    from tqdm.auto import tqdm
    from .train_utils import in_notebook_kernel, is_real_terminal

    disable = False
    if not in_notebook_kernel():
        disable = not is_real_terminal()
    return tqdm(iterable, desc=desc, total=total, disable=disable)


class ConvLSTMCell(nn.Module):
    """ConvLSTM cell (Shi et al. 2015), no peephole connections."""

    def __init__(self, in_channels: int, hidden_channels: int, kernel_size: int = 3):
        super().__init__()
        self.conv = nn.Conv2d(in_channels + hidden_channels, 4 * hidden_channels,
                              kernel_size, padding=kernel_size // 2)

    def forward(self, x, state):
        h, c = state
        gates = self.conv(torch.cat([x, h], dim=1))
        i, f, o, g = gates.chunk(4, dim=1)
        i, f, o = torch.sigmoid(i), torch.sigmoid(f), torch.sigmoid(o)
        g = torch.tanh(g)
        c = f * c + i * g
        h = o * torch.tanh(c)
        return h, (h, c)


class WorldModelModule(pl.LightningModule):
    """Temporal-conditioned encoder-decoder (world model) on one day's window."""

    def __init__(self, n_in=22, n_out=7, base_channels=64, tau=7,
                 variable_weights=None, learning_rate=1e-3, pad_to=(16, 32),
                 skip_connections=False, history_mask_prob=0.1,
                 scheduled_sampling=0.0, ss_warmup_epochs=3, ss_ramp_epochs=7):
        super().__init__()
        self.save_hyperparameters()
        b = base_channels
        self.base = b
        self.pad_h, self.pad_w = int(pad_to[0]), int(pad_to[1])
        self.tau = int(tau)
        self.history_mask_prob = float(history_mask_prob)
        self.scheduled_sampling = float(scheduled_sampling)
        self.ss_warmup_epochs = int(ss_warmup_epochs)
        self.ss_ramp_epochs = int(ss_ramp_epochs)
        self.skip = bool(skip_connections)
        self.variable_weights = (
            torch.tensor(variable_weights, dtype=torch.float32)
            if variable_weights is not None else torch.ones(n_out)
        )

        # Separate encoders: forcings and states live in different spaces
        # (stationarized forcings vs scaled anomalies). Skip features come
        # from the FORCING encoder only (deterministic driver); the state
        # path conditions purely through the ConvLSTM bottleneck.
        self.encf1 = DoubleConv(n_in, b)
        self.encf2 = DoubleConv(b, 2 * b)
        self.encs1 = DoubleConv(n_out, b)
        self.encs2 = DoubleConv(b, 2 * b)
        self.pool = nn.MaxPool2d(2)

        self.lstm = ConvLSTMCell(2 * b, 2 * b)

        # Learned prior for MISSING history (first tau days of a rollout).
        # Zero-initialized; trained by history_mask_prob windows.
        self.init_state = nn.Parameter(torch.zeros(2 * b, self.pad_h // 4, self.pad_w // 4))

        self.up1 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.up2 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        # Decoder input is cat(up(lstm_h), f_feat) = 4b, matching the U-Net's
        # dec1 input width; skip mode concatenates the forcing encoder's
        # features instead (same shapes as the U-Net's skips).
        if self.skip:
            self.dec1 = DoubleConv(4 * b + 2 * b, 2 * b)  # lstm_h + encf2
            self.dec2 = DoubleConv(2 * b + b, b)          # dec1 + encf1
        else:
            self.dec1 = DoubleConv(4 * b, 2 * b)
            self.dec2 = DoubleConv(2 * b, b)
        self.head = nn.Conv2d(b, n_out, 1)

    # ------------------------------------------------------------- helpers

    def _pad_sizes(self, h, w):
        pad_l = (self.pad_w - w) // 2
        pad_r = self.pad_w - w - pad_l
        pad_t = (self.pad_h - h) // 2
        pad_b = self.pad_h - h - pad_t
        return (pad_l, pad_r, pad_t, pad_b)

    def _pad(self, x):
        return nn.functional.pad(x, self._pad_sizes(x.shape[-2], x.shape[-1]))

    def _crop(self, x, h, w):
        return x[:, :, :h, :w]

    def _init_hidden(self, batch, device):
        z = torch.zeros(batch, 2 * self.base, self.pad_h // 4, self.pad_w // 4,
                        device=device)
        return z, torch.zeros_like(z)

    def encode_forcing(self, f_padded):
        """Forcing encoder -> (e1f, e2f, f_feat) on the padded grid."""
        e1f = self.encf1(f_padded)
        e2f = self.encf2(self.pool(e1f))
        return e1f, e2f, self.pool(e2f)

    def encode_state(self, x_padded):
        """State encoder -> bottleneck feature (2b, H/4, W/4)."""
        return self.pool(self.encs2(self.pool(self.encs1(x_padded))))

    def decode(self, h, e1f, e2f, f_feat):
        """Bottleneck hidden state + forcing features -> padded full-res fields.

        h and f_feat both live at (2b, H/4, W/4); both are upsampled before
        the concat so dec1 operates at H/2 and dec2 at H — the U-Net's exact
        decoder layout (dec1 input width 4b).
        """
        if self.skip:
            d1 = self.dec1(torch.cat([self.up1(h), e2f], dim=1))
            d2 = self.dec2(torch.cat([self.up2(d1), e1f], dim=1))
        else:
            d1 = self.dec1(torch.cat([self.up1(h), self.up1(f_feat)], dim=1))
            d2 = self.dec2(self.up2(d1))
        return self.head(d2)

    # ------------------------------------------------------------- forward

    def forward(self, f, history, mask=None):
        """One day: f (B, n_in, H, W), history (B, tau, n_out, H, W).

        `mask` (B, tau) bool marks history slots replaced by the learned
        missing-history prior (True = replace).
        """
        batch = f.shape[0]
        h_in, w_in = f.shape[-2:]
        f = self._pad(f)
        history = self._pad(history)
        e1f, e2f, f_feat = self.encode_forcing(f)

        if mask is None:
            mask = torch.zeros(batch, self.tau, dtype=torch.bool, device=f.device)
        h, c = self._init_hidden(batch, f.device)
        for k in range(self.tau):
            feat = self.encode_state(history[:, k])
            feat = torch.where(mask[:, k].view(batch, 1, 1, 1),
                               self.init_state.unsqueeze(0), feat)
            h, (h, c) = self.lstm(feat, (h, c))
        return self._crop(self.decode(h, e1f, e2f, f_feat), h_in, w_in)

    def _rollout_history(self, f, x0):
        """tau-step rollout of the model's OWN predictions, anchored at the true
        oldest state x0. Forcing features of day t are reused for every step
        (the batch carries no per-day forcing window; forcings vary slowly).

        Gradients flow through the rollout — this is scheduled sampling's
        honest form: the model trains against its own error distribution.
        """
        batch = f.shape[0]
        h_in, w_in = f.shape[-2:]
        f = self._pad(f)
        e1f, e2f, f_feat = self.encode_forcing(f)
        h, c = self._init_hidden(batch, f.device)
        x = self._pad(x0)
        states = []
        for _ in range(self.tau):
            feat = self.encode_state(x)
            h, (h, c) = self.lstm(feat, (h, c))
            x = self.decode(h, e1f, e2f, f_feat)
            states.append(self._crop(x, h_in, w_in))
        return torch.stack(states, dim=1)

    @torch.no_grad()
    def rollout_step(self, f, state_feats):
        """One inference day: f (1, n_in, H, W) unpadded; state_feats is a list
        of tau ENCODED state features (1, 2b, H/4, W/4), None for missing days
        (-> learned prior). Returns (pred (1, n_out, H, W), pred_feat)."""
        h_in, w_in = f.shape[-2:]
        f = self._pad(f)
        e1f, e2f, f_feat = self.encode_forcing(f)
        h, c = self._init_hidden(1, f.device)
        for feat in state_feats:
            if feat is None:
                feat = self.init_state.unsqueeze(0)
            h, (h, c) = self.lstm(feat, (h, c))
        out_p = self.decode(h, e1f, e2f, f_feat)
        pred_feat = self.encode_state(out_p)
        return self._crop(out_p, h_in, w_in), pred_feat

    # ------------------------------------------------------------- Lightning

    def _step(self, batch, split, mask=None):
        f, history, y = batch
        y_hat = self(f, history, mask=mask)
        weights = self.variable_weights.to(y_hat.device)
        loss = (weights.view(1, -1, 1, 1) * (y_hat - y) ** 2).mean()
        # sync_dist=True: under DDP each rank otherwise logs only its own
        # subset of the val batches, biasing early stopping and the best-ckpt
        # choice (no-op on a single device).
        self.log(f"{split}_loss", loss, prog_bar=True,
                 on_step=(split == "train"), on_epoch=True, sync_dist=True)
        return loss

    def _ss_probability(self):
        """Annealed scheduled sampling: 0 during warm-up, then a linear ramp
        to self.scheduled_sampling. The v0 failure was firing at full
        probability from epoch 0, when self-rollouts were garbage."""
        if not self.training or self.scheduled_sampling <= 0:
            return 0.0
        ep = self.current_epoch
        if ep < self.ss_warmup_epochs:
            return 0.0
        ramp = min(1.0, (ep - self.ss_warmup_epochs) / max(1, self.ss_ramp_epochs))
        return self.scheduled_sampling * ramp

    def training_step(self, batch, batch_idx):
        f, history, y = batch
        mask = None
        if self.history_mask_prob > 0:
            full = torch.rand(f.shape[0], device=f.device) < self.history_mask_prob
            mask = full.unsqueeze(1).expand(-1, self.tau)
        if torch.rand(1, device=f.device).item() < self._ss_probability():
            history = self._rollout_history(f, history[:, 0])
            mask = None
        return self._step((f, history, y), "train", mask=mask)

    def validation_step(self, batch, batch_idx):
        # Teacher-forced only: val_loss stays comparable with the U-Net's.
        return self._step(batch, "val")

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.hparams.learning_rate)
        # Same LR policy as UNetModule (see 564a050): constant-LR training
        # plateaus well above what the model can reach; halve the LR when
        # val_loss stalls for 4 epochs.
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=4, min_lr=1e-6)
        return {"optimizer": optimizer,
                "lr_scheduler": {"scheduler": scheduler,
                                 "monitor": "val_loss",
                                 "interval": "epoch",
                                 "frequency": 1}}


class RolloutMonitor(pl.Callback):
    """Per-epoch val ROLLOUT rmse: early stopping and best-checkpoint
    selection must watch what inference actually does (autoregressive
    self-feeding), not the teacher-forced val_loss. Runs a short rollout
    (default 60 days) warm-started from a REAL state on a fixed val window
    and logs val_rollout_rmse.

    Callback ORDER matters: the monitor must come BEFORE the checkpoint /
    early-stopping callbacks that read its metric. The worldmodel fit
    builds the window and prepends this callback to the list.
    """

    def __init__(self, X, y, init_state):
        self.X = torch.from_numpy(np.ascontiguousarray(
            np.asarray(X, dtype=np.float32)))
        self.y = torch.from_numpy(np.ascontiguousarray(
            np.asarray(y, dtype=np.float32)))
        self.init_state = init_state
        if len(self.y) < 10:
            raise ValueError("rollout monitor window too short (<10 days)")

    def on_validation_epoch_end(self, trainer, pl_module):
        device = next(pl_module.parameters()).device
        tau = pl_module.tau
        feat_cache: dict[int, torch.Tensor] = {}
        _seed_feat_cache(pl_module, self.init_state, tau, device, feat_cache)
        errs = []
        with torch.no_grad():
            for t in range(self.X.shape[0]):
                f = self.X[t:t + 1].to(device)
                feats = [feat_cache.get(t - tau + k) for k in range(tau)]
                pred, pred_feat = pl_module.rollout_step(f, feats)
                feat_cache[t] = pred_feat
                feat_cache.pop(t - tau, None)
                errs.append(((pred - self.y[t:t + 1].to(device))
                             .square().mean().sqrt().item()))
        rmse = float(np.mean(errs))
        pl_module.log("val_rollout_rmse", rmse, on_epoch=True, sync_dist=True)
        logger.info("epoch %d val_rollout_rmse %.4f",
                    pl_module.current_epoch, rmse)


class _WindowDataset(Dataset):
    """(f_t, history, y_t) windows over per-scenario in-memory arrays.

    xs[scen]: (T, F, H, W), ys[scen]: (T, 7, H, W) — same stationarized
    (scaled-anomaly) space. History is a VIEW into the per-scenario array
    (leading-dim slice, contiguous), so no tau-fold memory blow-up.
    """

    def __init__(self, xs: dict, ys: dict, tau: int):
        self.tau = int(tau)
        self.xs, self.ys = xs, ys
        self.samples = []
        for scen, xa in xs.items():
            t_len = xa.shape[0]
            assert ys[scen].shape[0] == t_len, f"{scen}: x/y day mismatch"
            self.samples.extend((scen, t) for t in range(self.tau, t_len))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        scen, t = self.samples[i]
        x = self.xs[scen]
        y = self.ys[scen]
        return (torch.from_numpy(x[t]),
                torch.from_numpy(y[t - self.tau:t]),
                torch.from_numpy(y[t]))


@torch.no_grad()
def generate_biased_states(model, f_arr, hist_arr, batch_size=256,
                           device=None) -> np.ndarray:
    """SOFT stage 1 (Nipping the Butterfly Effect in the Bud, arXiv:2607.21080):
    generate the model's OWN one-step teacher-forced states.

    yhat[t] = model(f_t, real history y[t-tau:t]) for every t in [tau, T).
    The frozen base model produces these "biased inputs" (stopgrad by
    construction — no_grad); the fine-tune stage then trains on windows whose
    LAST history slot is yhat[t-1] instead of the ground-truth y[t-1].

    f_arr: (T, F, H, W), hist_arr: (T, 7, H, W) numpy float32, both in the
    stationarized space. Returns (T, 7, H, W); entries [0:tau] are zeros.
    """
    if device is None:
        device = next(model.parameters()).device
    tau = int(model.tau)
    T = f_arr.shape[0]
    n_out = hist_arr.shape[1]
    out = np.zeros((T, n_out, *hist_arr.shape[2:]), dtype=np.float32)
    model.eval()
    idx = np.arange(tau, T)
    for s in range(0, len(idx), batch_size):
        chunk = idx[s:s + batch_size]
        f = torch.from_numpy(np.ascontiguousarray(f_arr[chunk])).to(device)
        hist = np.stack([hist_arr[c - tau:c] for c in chunk])
        hist = torch.from_numpy(np.ascontiguousarray(hist)).to(device)
        out[chunk] = model(f, hist).cpu().numpy()
    return out


class SoftWindowDataset(Dataset):
    """SOFT fine-tune windows: history = (tau-1) REAL states + the generated
    yhat[t-1] as the last slot. Sample t -> (f_t, hist', y_t).

    The biased last slot is exactly the one-step self-output the frozen base
    produced from the real window ending at t-1 — the paper's
    X̂_t = stopgrad[f_base(X_{t-dt})], mapped to the tau-window model.
    """

    def __init__(self, xs: dict, ys: dict, yhats: dict, tau: int):
        self.tau = int(tau)
        self.xs, self.ys, self.yhats = xs, ys, yhats
        self.samples = []
        for scen, xa in xs.items():
            t_len = xa.shape[0]
            # t needs yhat[t-1] (t-1 >= tau) and a full real prefix
            self.samples.extend((scen, t) for t in range(self.tau + 1, t_len))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        scen, t = self.samples[i]
        tau = self.tau
        x = self.xs[scen]
        y = self.ys[scen]
        hist = np.empty((tau, *y.shape[1:]), dtype=np.float32)
        hist[:tau - 1] = y[t - tau + 1:t]      # real states y[t-tau+1 .. t-1]
        hist[-1] = self.yhats[scen][t - 1]     # generated biased state
        return (torch.from_numpy(x[t]),
                torch.from_numpy(hist),
                torch.from_numpy(y[t]))


class WorldModelEmulator(Emulator):
    def __init__(self, model_params):
        self.model_params = dict(model_params)
        self.model = WorldModelModule(**self.model_params)
        self.feature_vars = None
        self.target_vars = None
        # Warm-start states: {first_year: (tau, 7, H, W) np array}. Real
        # physical initial conditions for rollouts (the scenarios all branch
        # from the same historical end state, so a training scenario's
        # 2015-01-01 state IS the test scenario's initial state).
        self.warm_start_states: dict = {}

    # ------------------------------------------------------------- training

    def fit(self, X_train, y_train, trainer_params=None, **kwargs):
        # Cache-based dispatch: pass the cache DIR instead of datasets and
        # the windowed cache path is used (full-res training, cluster).
        if isinstance(X_train, (str, Path)):
            return self._fit_cached(Path(X_train), trainer_params)
        self.feature_vars = list(X_train.data_vars)
        self.target_vars = list(y_train.data_vars)
        if self.feature_vars != FORCING_VARIABLE_ORDER:
            logger.warning(
                "X_train data_vars order differs from FORCING_VARIABLE_ORDER — "
                "checkpoint-loaded predict() would select the WRONG channels. "
                "Regenerate preprocessing or update the constant in "
                "models/worldmodel.py.")

        tp = dict(trainer_params or {})
        tau = int(self.model_params.get("tau", 7))
        max_days = int(tp.get("max_days", 0) or 0)

        # Same split convention as the starter's NN / the U-Net (projections
        # only, all scenarios); val starts at 2081 to avoid the starter's
        # overlapping 2080 year.
        if max_days > 0:
            n = int(X_train.sizes["time"])
            cut = max(tau + 2, int(n * 0.8))
            val_n = max(tau + 2, max_days // 4)
            logger.info("smoke split: %d days total, train %d / val %d "
                        "(max_days=%d, tau=%d)", n, cut, val_n, max_days, tau)
            X_tr_ds = X_train.isel(time=slice(0, min(cut, max_days)))
            y_tr_ds = y_train.isel(time=slice(0, min(cut, max_days)))
            X_val_ds = X_train.isel(time=slice(cut, cut + val_n))
            y_val_ds = y_train.isel(time=slice(cut, cut + val_n))
        else:
            # Val arrays start tau days BEFORE 2081 so every val window has
            # real history (no learned-prior confound in teacher-forced eval).
            import pandas as pd
            val_start = str((pd.Timestamp("2081-01-01")
                             - pd.Timedelta(days=tau)).date())
            X_tr_ds = X_train.sel(time=slice("2015-01-01", "2080-12-31"))
            y_tr_ds = y_train.sel(time=slice("2015-01-01", "2080-12-31"))
            X_val_ds = X_train.sel(time=slice(val_start, "2100-12-31"))
            y_val_ds = y_train.sel(time=slice(val_start, "2100-12-31"))

        logger.info("Loading world-model window arrays into memory ...")
        xs_tr = _to_numpy_per_scenario(X_tr_ds)
        ys_tr = _to_numpy_per_scenario(y_tr_ds)
        xs_val = _to_numpy_per_scenario(X_val_ds)
        ys_val = _to_numpy_per_scenario(y_val_ds)
        for scen in xs_tr:
            logger.info("%s: train days %d, val days %d",
                        scen, xs_tr[scen].shape[0], xs_val[scen].shape[0])

        train_ds = _WindowDataset(xs_tr, ys_tr, tau)
        val_ds = _WindowDataset(xs_val, ys_val, tau)
        logger.info("train windows %d, val windows %d (tau=%d)",
                    len(train_ds), len(val_ds), tau)
        if len(train_ds) == 0 or len(val_ds) == 0:
            raise RuntimeError("empty window dataset — need >= tau+1 days "
                               "per scenario (raise max_days or lower tau)")

        train_dl = DataLoader(train_ds, batch_size=int(tp.get("batch_size", 64)),
                              shuffle=True,
                              num_workers=int(tp.get("num_workers", 0)))
        val_dl = DataLoader(val_ds, batch_size=int(tp.get("batch_size", 64)),
                            shuffle=False,
                            num_workers=int(tp.get("num_workers", 0)))

        # Rollout-aware model selection: early stopping on teacher-forced
        # val_loss fires before scheduled sampling fully engages (anneal
        # reaches full strength around epoch 10; v1 stopped at epoch 7) and
        # picks the best TEACHER, not the best ROLLER. Monitor a short
        # warm-started val rollout instead. run_trainer keeps the passed
        # callbacks FIRST, so trainer.checkpoint_callback = the rollout
        # checkpoint and the post-fit load uses the best roller.
        if tp.get("rollout_monitor"):
            from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint

            scen = "ssp370" if "ssp370" in xs_val else next(iter(xs_val))
            days = int(tp.get("rollout_days", 60))
            n = min(days, xs_val[scen].shape[0] - tau)
            if n < 10:
                raise RuntimeError(f"rollout window too short ({n} days) — "
                                   "raise max_days or lower rollout_days")
            init = ys_val[scen][:tau]                  # REAL warm start
            logger.info("rollout monitor: %d days, scenario %s, warm start "
                        "from real state", n, scen)
            model_path = str(Path(tp.get("model_path", "results/models/worldmodel")))
            tp["callbacks"] = [
                RolloutMonitor(xs_val[scen][tau:tau + n],
                               ys_val[scen][tau:tau + n], init),
                ModelCheckpoint(monitor="val_rollout_rmse", mode="min",
                                save_top_k=1, save_last=False,
                                dirpath=model_path,
                                filename="best-rollout-{epoch:02d}-{val_rollout_rmse:.4f}"),
                EarlyStopping(monitor="val_rollout_rmse", mode="min",
                              patience=int(tp.get("rollout_patience", 8)),
                              min_delta=1e-4, verbose=True,
                              check_on_train_epoch_end=False),
            ]

        self.model = run_trainer(
            self.model,
            lambda ckpt: WorldModelModule.load_from_checkpoint(ckpt),
            train_dl, val_dl, tp)

    # ---------------------------------------------------- full-res cache fit

    def _fit_cached(self, cache_dir, trainer_params=None):
        """Full-res (192x288) fit from the fp16 scenario-pure cache.

        train = 2015..2080, val = 2081..2100 (windows always have real
        history — the cache holds real y everywhere). Model selection stays
        rollout-aware (RolloutMonitor on a 60-day warm-started window).
        """
        tp = dict(trainer_params or {})
        tau = int(self.model_params.get("tau", 7))
        scenarios = list(tp.get("scenarios", ["ssp126", "ssp370", "ssp585"]))
        max_days = int(tp.get("max_days", 0) or 0)
        step = int(tp.get("sample_step", 1))

        self.feature_vars = list(FORCING_VARIABLE_ORDER)
        self.target_vars = list(TARGET_VARIABLE_ORDER)

        cut = 24090  # (2081-2015)*365 — the shared val boundary
        tr_idx, val_idx = {}, {}
        for scen in scenarios:
            t_len = len(xr.open_zarr(sorted(
                (cache_dir / f"X_{scen}").glob("*.zarr"))[0]
                if (cache_dir / f"X_{scen}").is_dir()
                else sorted(cache_dir.glob(f"X_*_{scen}.zarr"))[0]).time)
            end = min(cut, t_len) if not max_days else min(max_days, t_len)
            tr_idx[scen] = np.arange(tau, end)
            if not max_days:
                val_idx[scen] = np.arange(cut, t_len)
        if max_days:
            for scen in scenarios:  # smoke: carve the val window off the tail
                t_len = len(tr_idx[scen]) + tau
                v0 = max(tau + 2, t_len - max_days // 4)
                val_idx[scen] = np.arange(v0, t_len)
                tr_idx[scen] = np.arange(tau, v0)

        train_ds = _CacheWindowDataset(cache_dir, scenarios, tr_idx, tau, step=step)
        val_ds = _CacheWindowDataset(cache_dir, scenarios, val_idx, tau)
        logger.info("full-res windows: train %d, val %d (tau=%d, step=%d)",
                    len(train_ds), len(val_ds), tau, step)
        if len(train_ds) == 0 or len(val_ds) == 0:
            raise RuntimeError("empty window dataset — need >= tau+1 days per "
                               "scenario (raise max_days or lower tau)")

        # Block-local batching (the U-Net's _BlockSampler): a random batch
        # otherwise touches ~24 different zarr blocks and thrashes the LRU
        # (~800 MB re-reads per batch from the shared disk — observed
        # ~2 s/step and ~20 min/epoch). Block-local batches touch one block.
        from .unet import _BlockSampler
        train_samples = [(scen, int(t)) for scen in scenarios
                         for t in tr_idx[scen][::step]]
        train_dl = DataLoader(train_ds, batch_size=int(tp.get("batch_size", 64)),
                              shuffle=False,
                              sampler=_BlockSampler(train_samples, 128),
                              num_workers=int(tp.get("num_workers", 2)),
                              persistent_workers=False)
        val_dl = DataLoader(val_ds, batch_size=int(tp.get("batch_size", 64)),
                            shuffle=False,
                            num_workers=int(tp.get("num_workers", 2)))

        if tp.get("rollout_monitor"):
            from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint

            scen = "ssp370" if "ssp370" in scenarios else scenarios[0]
            days = int(tp.get("rollout_days", 60))
            v0 = int(val_idx[scen][0])
            Xw, yw, init = _extract_cache_window(cache_dir, scen, v0, days, tau)
            logger.info("rollout monitor: %d days, scenario %s, warm start "
                        "from real state", days, scen)
            model_path = str(Path(tp.get("model_path", "results/models/worldmodel")))
            tp["callbacks"] = [
                RolloutMonitor(Xw, yw, init),
                ModelCheckpoint(monitor="val_rollout_rmse", mode="min",
                                save_top_k=1, save_last=False,
                                dirpath=model_path,
                                filename="best-rollout-{epoch:02d}-{val_rollout_rmse:.4f}"),
                EarlyStopping(monitor="val_rollout_rmse", mode="min",
                              patience=int(tp.get("rollout_patience", 8)),
                              min_delta=1e-4, verbose=True,
                              check_on_train_epoch_end=False),
            ]

        self.model = run_trainer(
            self.model,
            lambda ckpt: WorldModelModule.load_from_checkpoint(ckpt),
            train_dl, val_dl, tp)

    # ------------------------------------------- full-res streaming predict

    def _predict_fullres_stream(self, X, arr, device, init_state, n_time, tau,
                                time_chunk=256):
        """86-year autoregressive rollout streamed to a staged zarr (the
        U-Net's layout) so evaluate_pass1/reversal/indices run unchanged."""
        import tempfile
        from climx_project.cacheio import zarr_fp16_encoding

        stage_path = Path(tempfile.mkdtemp(prefix="pred_stage_wm_")) / "pred.zarr"
        stage_enc = zarr_fp16_encoding()
        feat_cache: dict[int, torch.Tensor] = {}
        if init_state is not None:
            _seed_feat_cache(self.model, init_state, tau, device, feat_cache)
        elif self.warm_start_states:
            year = int(X["time"].dt.year.values[0])
            init = self.warm_start_states.get(year)
            if init is not None:
                _seed_feat_cache(self.model, init, tau, device, feat_cache)
                logger.info("warm start from real state (year %d)", year)

        out_buf = np.empty((time_chunk, len(self.target_vars),
                            arr.shape[2], arr.shape[3]), dtype=np.float32)
        first = True
        written = 0
        t0 = time.time()
        with torch.no_grad():
            for t in range(n_time):
                if t % 500 == 0:
                    logger.info("rollout day %d/%d (%.1f min)",
                                t, n_time, (time.time() - t0) / 60)
                f = torch.from_numpy(arr[t]).unsqueeze(0).to(device)
                feats = [feat_cache.get(t - tau + k) for k in range(tau)]
                pred, pred_feat = self.model.rollout_step(f, feats)
                feat_cache[t] = pred_feat
                feat_cache.pop(t - tau, None)
                out_buf[t - written] = pred[0].cpu().numpy()
                if (t - written + 1) == time_chunk or t == n_time - 1:
                    n_done = t - written + 1
                    tcoord = X["time"].isel(time=slice(written, t + 1))
                    ds_chunk = xr.Dataset(
                        {v: (("time", "lat", "lon"), out_buf[:n_done, i])
                         for i, v in enumerate(self.target_vars)},
                        coords={"time": tcoord, "lat": X["lat"], "lon": X["lon"]},
                    ).chunk({"time": 128, "lat": -1, "lon": -1})
                    enc = {v: stage_enc for v in ds_chunk.data_vars}
                    if first:
                        ds_chunk.to_zarr(stage_path, mode="w", encoding=enc)
                        first = False
                    else:
                        ds_chunk.to_zarr(stage_path, mode="a", append_dim="time")
                    written = t + 1
                    del ds_chunk
        return xr.open_zarr(stage_path, chunks={"time": 365})

    # ------------------------------------------------------------- inference

    def predict(self, X, *, target_vars=None, init_state=None):
        """Autoregressive rollout over the full test period.

        Sequential: each day consumes the previous tau PREDICTED states. The
        initial tau days come from `init_state` (real physical warm start)
        when given, or from self.warm_start_states keyed by X's first year;
        otherwise the learned missing-history prior is used (zero anomaly =
        climatology prior). Encoded states are cached so each state is
        encoded once, not tau times. Returns an in-memory Dataset
        (lite-sized); the full-res port must stream to zarr like
        UNetEmulator.predict.
        """
        self.model.eval()
        if target_vars is not None:
            self.target_vars = target_vars
        if self.target_vars is None:
            raise RuntimeError("fit() must be called before predict().")

        if "forcing_scenario" in X.dims:
            if X.sizes["forcing_scenario"] != 1:
                raise ValueError("predict() expects a single scenario.")
            X = X.isel(forcing_scenario=0, drop=True)

        X = X[self.feature_vars]
        device = next(self.model.parameters()).device
        arr = (X.to_array(dim="feature")
               .transpose("feature", "time", "lat", "lon")
               .values.astype(np.float32))
        arr = np.ascontiguousarray(arr.transpose(1, 0, 2, 3))  # (T, F, H, W)
        n_time = arr.shape[0]
        tau = self.model.tau
        h_grid, w_grid = arr.shape[2], arr.shape[3]

        if h_grid == 192 and w_grid == 288:
            return self._predict_fullres_stream(X, arr, device, init_state, n_time, tau)

        if init_state is None and self.warm_start_states:
            year = int(X["time"].dt.year.values[0])
            init_state = self.warm_start_states.get(year)
            if init_state is not None:
                logger.info("warm start from real state (year %d)", year)

        out = np.empty((n_time, len(self.target_vars), h_grid, w_grid),
                       dtype=np.float32)
        feat_cache: dict[int, torch.Tensor] = {}
        if init_state is not None:
            _seed_feat_cache(self.model, init_state, tau, device, feat_cache)
        bar = _pbar(range(n_time), desc="rollout predict")
        with torch.no_grad():
            for t in bar:
                if bar.disable and t % 100 == 0:
                    logger.info("rollout day %d/%d", t, n_time)
                f = torch.from_numpy(arr[t]).unsqueeze(0).to(device)
                feats = [feat_cache.get(t - tau + k) for k in range(tau)]
                pred, pred_feat = self.model.rollout_step(f, feats)
                feat_cache[t] = pred_feat
                feat_cache.pop(t - tau, None)
                out[t] = pred[0].cpu().numpy()

        return xr.Dataset(
            {v: (("time", "lat", "lon"), out[:, i])
             for i, v in enumerate(self.target_vars)},
            coords={"time": X["time"], "lat": X["lat"], "lon": X["lon"]},
        )

    def rollout_profile(self, X, y, horizon_days=None, batch_days=256,
                        init_state=None):
        """Error-accumulation profile (the Phase C stability analysis).

        X: (T, F, H, W) numpy forcings; y: (T, 7, H, W) numpy targets, in the
        stationarized (scaled-anomaly) space. Returns
            {"days": 0..n-1, "one_step_rmse": [...], "rollout_rmse": [...]}
        per-day RMSE over all 7 variables, UNWEIGHTED. one_step_rmse is NaN
        for the first tau days (teacher forcing has no history there); the
        rollout starts from the missing-history prior, so its early days
        quantify the spin-up transient and the rest the long-horizon drift.
        Anomaly-space RMSE == raw-space daily RMSE (the reversal adds the
        same daily climatology to both sides).
        """
        tau = self.model.tau
        device = next(self.model.parameters()).device
        self.model.eval()
        n = len(y) if horizon_days is None else min(int(horizon_days), len(y))
        if X.shape[0] < n or y.shape[0] < n:
            raise ValueError(f"need >= {n} days in X ({X.shape[0]}) and y ({y.shape[0]})")

        one_step = np.full(n, np.nan, dtype=np.float32)
        with torch.no_grad():
            for t0 in _pbar(range(tau, n, batch_days), desc="teacher-forced"):
                t1 = min(n, t0 + batch_days)
                f = torch.from_numpy(X[t0:t1]).to(device)
                hist = torch.from_numpy(np.stack(
                    [y[t0 - tau + k: t1 - tau + k] for k in range(tau)],
                    axis=1)).to(device)
                y_true = torch.from_numpy(y[t0:t1]).to(device)
                err = (self.model(f, hist) - y_true).square().mean(dim=(1, 2, 3)).sqrt()
                one_step[t0:t1] = err.cpu().numpy()

            rollout = np.empty(n, dtype=np.float32)
            feat_cache: dict[int, torch.Tensor] = {}
            if init_state is not None:
                _seed_feat_cache(self.model, init_state, tau, device, feat_cache)
            bar = _pbar(range(n), desc="autoregressive")
            for t in bar:
                if bar.disable and t % 100 == 0:
                    logger.info("profile rollout day %d/%d", t, n)
                f = torch.from_numpy(X[t]).unsqueeze(0).to(device)
                feats = [feat_cache.get(t - tau + k) for k in range(tau)]
                pred, pred_feat = self.model.rollout_step(f, feats)
                feat_cache[t] = pred_feat
                feat_cache.pop(t - tau, None)
                y_true = torch.from_numpy(y[t]).unsqueeze(0).to(device)
                rollout[t] = (pred - y_true).square().mean().sqrt().item()

        return {"days": np.arange(n), "one_step_rmse": one_step,
                "rollout_rmse": rollout}

    @classmethod
    def from_checkpoint(cls, ckpt_path):
        """Build an emulator around a Lightning checkpoint (best-val weights).

        Lightning checkpoints don't carry the data-derived feature order, so
        feature_vars falls back to FORCING_VARIABLE_ORDER (the preprocessing
        contract, cross-checked by fit()).
        """
        module = WorldModelModule.load_from_checkpoint(str(ckpt_path))
        em = cls(dict(module.hparams))
        em.model = module
        em.feature_vars = list(FORCING_VARIABLE_ORDER)
        em.target_vars = list(TARGET_VARIABLE_ORDER)
        return em

    # ------------------------------------------------------------- persistence

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model_params": self.model_params,
            "model_state": self.model.state_dict(),
            "feature_vars": self.feature_vars,
            "target_vars": self.target_vars,
        }, path)

    def load(self, path):
        # weights_only=False: the dict holds model_params + feature/target
        # var lists, not just tensors (torch>=2.6 defaults weights_only=True).
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if "model_params" in ckpt:
            self.model_params = ckpt["model_params"]
            self.model = WorldModelModule(**self.model_params)
            self.model.load_state_dict(ckpt["model_state"])
            self.feature_vars = ckpt["feature_vars"]
            self.target_vars = ckpt["target_vars"]
        else:
            # Older/alternate saves: a bare state_dict. Build from the
            # params the emulator was constructed with and load the weights.
            logger.warning("%s has no 'model_params' — treating it as a bare "
                           "state_dict (feature/target vars stay as set)", path)
            self.model.load_state_dict(ckpt)


def _to_numpy_per_scenario(ds: xr.Dataset) -> dict:
    """xarray (forcing_scenario, time, lat, lon) -> {scen: (T, F, H, W) fp32}."""
    arr = (ds.to_array(dim="feature")
           .transpose("forcing_scenario", "time", "feature", "lat", "lon")
           .values.astype(np.float32))
    names = [str(s) for s in ds.forcing_scenario.values]
    return {names[i]: np.ascontiguousarray(arr[i]) for i in range(len(names))}


def _seed_feat_cache(model, init_state, tau, device, feat_cache):
    """Pre-encode a real (tau, 7, H, W) warm-start window into the rollout
    feature cache as days -tau..-1 — the rollout loop then consumes them
    like its own predictions, and the learned missing-prior is never used."""
    init = torch.from_numpy(np.ascontiguousarray(
        np.asarray(init_state, dtype=np.float32))).to(device)
    if init.shape[0] < tau:
        raise ValueError(f"warm-start state has {init.shape[0]} days, need tau={tau}")
    with torch.no_grad():
        for k in range(tau):
            frame = init[k:k + 1]                      # (1, 7, H, W)
            feat_cache[k - tau] = model.encode_state(model._pad(frame))


# ---------------------------------------------------------------------------
# Full-res (192x288) cache path — cluster. Mirrors the U-Net's _CacheDataset
# block-LRU streaming (unet.py) extended to tau-day windows.
# ---------------------------------------------------------------------------

class _CacheWindowDataset(Dataset):
    """Map-style (f_t, history, y_t) windows over the fp16 scenario-pure cache.

    Same block-LRU streaming as the U-Net's _CacheDataset: each zarr time-block
    is loaded once into an LRU buffer and its days served from memory. Windows
    may straddle a block boundary (day t-tau in the previous block); the LRU
    keeps several blocks so the straddle is served from memory too.
    """

    def __init__(self, cache_dir, scenarios, day_indices, tau, step=1,
                 block_days=128, cache_blocks=8):
        self.tau = int(tau)
        self.block_days = block_days
        self.cache = {}
        self.lru = []
        self.cache_blocks = cache_blocks
        self.x_paths, self.y_paths, self.time, self.groups = {}, {}, {}, {}
        import zarr
        for scen in scenarios:
            self.x_paths[scen] = sorted((cache_dir / f"X_{scen}").glob("*.zarr")) \
                if (cache_dir / f"X_{scen}").is_dir() \
                else sorted(cache_dir.glob(f"X_*_{scen}.zarr"))
            self.y_paths[scen] = sorted(cache_dir.glob(f"Y_*_{scen}.zarr")) or \
                sorted(cache_dir.glob(f"y_*_{scen}.zarr"))
            if not self.x_paths[scen] or not self.y_paths[scen]:
                raise FileNotFoundError(
                    f"No cache files for scenario {scen} under {cache_dir}")
            self.groups[scen] = {}
            for p in self.x_paths[scen] + self.y_paths[scen]:
                g = zarr.open_group(str(p), mode="r")
                var = next(k for k in g.array_keys() if g[k].ndim == 3)
                self.groups[scen][str(p)] = (g, var)
            self.time[scen] = xr.open_zarr(self.x_paths[scen][0]).time.values
        self.samples = [(scen, int(t)) for scen in scenarios
                        for t in day_indices[scen][::step]]

    def __len__(self):
        return len(self.samples)

    def _block(self, scen, block):
        key = (scen, block)
        if key in self.cache:
            return self.cache[key]
        t0 = block * self.block_days
        t1 = min(t0 + self.block_days, len(self.time[scen]))
        tsel = slice(t0, t1)

        def read_var(p):
            g, var = self.groups[scen][str(p)]
            arr = g[var][tsel].astype(np.float32)
            if arr.shape[0] == 0:
                raise RuntimeError(f"{Path(p).name}: empty read at time {tsel}")
            return arr

        x_block = np.stack([read_var(p) for p in self.x_paths[scen]], axis=1)
        y_block = np.stack([read_var(p) for p in self.y_paths[scen]], axis=1)
        self.cache[key] = (x_block, y_block)
        self.lru.append(key)
        while len(self.lru) > self.cache_blocks:
            self.cache.pop(self.lru.pop(0), None)
        return self.cache[key]

    def _day(self, scen, t):
        block = t // self.block_days
        x_block, y_block = self._block(scen, block)
        off = t - block * self.block_days
        return x_block[off], y_block[off]

    def __getitem__(self, i):
        scen, t = self.samples[i]
        f = self._day(scen, t)[0]
        hist = np.stack([self._day(scen, t - self.tau + k)[1]
                         for k in range(self.tau)])
        y = self._day(scen, t)[1]
        return (torch.from_numpy(f), torch.from_numpy(hist),
                torch.from_numpy(y))


def _extract_cache_window(cache_dir, scen, t0, n_days, tau):
    """(X, y, init) numpy arrays for a rollout-monitor window straight from
    the cache: X (n_days, F, H, W), y (n_days, 7, H, W), init (tau, 7, H, W)
    = the real state ending at t0."""
    ds = _CacheWindowDataset(cache_dir, [scen],
                             {scen: np.arange(t0, t0 + n_days)}, tau)
    xs, ys, hs = [], [], []
    for i in range(len(ds)):
        f, h, y = ds[i]
        xs.append(f.numpy()); ys.append(y.numpy()); hs.append(h.numpy()[-1])
    # init: real states t0-tau .. t0-1 (the first window's history)
    f0, h0, y0 = ds[0]
    init = h0.numpy()
    return (np.stack(xs), np.stack(ys), init)


