"""FOIL-lite U-Net: scenario-invariant risk penalty on the lite emulator.

Adapts FOIL ("Time-Series Forecasting for Out-of-Distribution Generalization
Using Invariant Learning", Liu et al., ICML 2024, arXiv:2406.09130) to the
ClimX emulators. FOIL is a model-agnostic invariant-learning wrapper with
three parts; ClimX lets us keep the powerful one and skip the fragile one:

  1. Label decomposing (IRN)      -> kept, behind `irn_loss` (default off).
  2. Environment inference (MTEI) -> NOT NEEDED: FOIL infers environments
     because TSF benchmarks lack labels. ClimX ships REAL environment labels —
     the three training scenarios (ssp126 / ssp370 / ssp585) — so the EM
     clustering, the multi-head regressors and the temporal-adjacency label
     propagation are all replaced by an integer per-sample scenario id.
  3. Invariant learning (MTIL)    -> kept: the loss adds FOIL's Eq. 10 third
     term, the variance of the per-environment risk,

         L = mean_e R_e + lambda_invariance * Var_e(R_e)

     which pushes the encoder toward features whose relationship to the
     targets is stable across forcing scenarios. That is exactly the failure
     mode this project needs to fix: the ERM-trained U-Net beats LPS locally
     (-0.4289 vs -0.4409) but LOSES to linear pattern scaling on the Kaggle
     leaderboard (-0.5437 vs -0.5424) because the test scenario (SSP2-4.5) is
     out of distribution. Invariance across training scenarios is the bet.

Mechanics: batch composition is scenario-stratified (a custom batch sampler
interleaves the three scenarios' shuffled sample lists), so every batch
carries all environments and the variance term is estimated per batch. The
validation loss stays the PLAIN weighted MSE — identical to the U-Net's
val_loss, so checkpoint selection, early stopping, and the holdout score
remain directly comparable with the unet baseline.

Data note: the lite arrays are stacked sample=("forcing_scenario", "time")
(scenario-major), and per-sample scenario tags are read from the stacked
MultiIndex — never assumed by position.

Everything else (architecture, forward, optimizer, predict, the whole shared
evaluate() tail) is inherited from models/unet.py unchanged.
"""

import logging
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .train_utils import run_trainer
from .unet import UNetEmulator, UNetModule

logger = logging.getLogger(__name__)

# Per-instance standardization floor: daily fields in anomaly space are small;
# a zero std (climatological day) must not blow up the normalized loss.
_IRN_EPS = 1e-4


class UNetInvariantModule(UNetModule):
    """UNetModule whose TRAIN loss adds the scenario-invariance penalty.

    Batches are (x, y, scen_id) triples; scen_id (B,) int64 marks the
    forcing scenario of each sample. The validation path reduces to the
    parent's plain weighted MSE (comparable val_loss) plus a logged
    val_risk_var diagnostic.
    """

    def __init__(self, lambda_invariance=0.1, irn_loss=False, **unet_kwargs):
        super().__init__(**unet_kwargs)
        # Second save_hyperparameters() call (Lightning's documented
        # inheritance pattern): merges the child-frame args (lambda_invariance,
        # irn_loss) with the parent's — load_from_checkpoint can then rebuild
        # the subclass with the full signature.
        self.save_hyperparameters()
        self.lambda_invariance = float(lambda_invariance)
        self.irn_loss = bool(irn_loss)

    # ------------------------------------------------------------- losses

    def _per_sample_risk(self, y_hat, y):
        """Weighted MSE per sample -> (B,). With weights summed identically
        this is exactly the parent's loss decomposed per sample:
        r.mean() == (w * (y_hat - y)**2).mean()."""
        weights = self.variable_weights.to(y_hat.device)
        se = weights.view(1, -1, 1, 1) * (y_hat - y) ** 2
        return se.mean(dim=(1, 2, 3))

    def _irn_risk(self, y_hat, y):
        """FOIL's Instance Residual Normalization surrogate loss (Eq. 3-4).

        The target is decomposed into a sufficiently-predictable part by
        standardizing BOTH prediction and truth per instance (per day, over
        variables x pixels) before the weighted MSE — residuals then have
        zero mean and bounded variance, absorbing instance-level offsets of
        unobserved variables. Applied on the TRAIN loss only (irn_loss=true);
        val stays plain so val_loss remains comparable across models.
        """
        def _norm(z):
            mu = z.mean(dim=(1, 2, 3), keepdim=True)
            sd = z.std(dim=(1, 2, 3), keepdim=True) + _IRN_EPS
            return (z - mu) / sd

        weights = self.variable_weights.to(y_hat.device)
        se = weights.view(1, -1, 1, 1) * (_norm(y_hat) - _norm(y)) ** 2
        return se.mean(dim=(1, 2, 3))

    @staticmethod
    def _scenario_risk(r, scen):
        """Scatter-mean of per-sample risks into per-scenario risks (R_e).

        Returns (R, counts) where R is ordered by sorted scenario id; empty
        scenarios are dropped (defensive — the stratified sampler makes this
        unreachable in practice)."""
        ids = scen.unique(sorted=True)
        R = torch.stack([r[scen == e].mean() for e in ids])
        counts = torch.stack([(scen == e).sum() for e in ids]).float()
        return R, counts

    # ------------------------------------------------------------- steps

    def _step(self, batch, split):
        x, y, scen = batch          # (B, C, H, W), (B, V, H, W), (B,)
        y_hat = self(x)
        r = self._irn_risk(y_hat, y) if (self.irn_loss and split == "train") \
            else self._per_sample_risk(y_hat, y)
        R, counts = self._scenario_risk(r, scen)

        if split == "train":
            risk_mean = R.mean()
            risk_var = R.var(unbiased=False)
            loss = risk_mean + self.lambda_invariance * risk_var
            self.log("train_risk_mean", risk_mean, prog_bar=False,
                     on_step=False, on_epoch=True, sync_dist=True)
            self.log("train_risk_var", risk_var, prog_bar=False,
                     on_step=False, on_epoch=True, sync_dist=True)
            self.log("train_invariance_penalty",
                     self.lambda_invariance * risk_var, prog_bar=False,
                     on_step=False, on_epoch=True, sync_dist=True)
        else:
            # val: PLAIN weighted MSE (r.mean() over the batch), identical in
            # scale and meaning to the unet baseline's val_loss. (No risk
            # variance here: val batches keep the scenario-major order, so
            # each batch is single-scenario and a batch-level Var_e is ~0
            # by construction.)
            loss = r.mean()

        # sync_dist=True: under DDP each rank otherwise logs only its own
        # subset of the val batches (same convention as the parent).
        self.log(f"{split}_loss", loss, prog_bar=True,
                 on_step=(split == "train"), on_epoch=True, sync_dist=True)
        return loss


class _StratifiedDataset(Dataset):
    """In-memory (x, y, scen_id) triples over pre-stacked arrays."""

    def __init__(self, x: np.ndarray, y: np.ndarray, scen: np.ndarray):
        assert x.shape[0] == y.shape[0] == len(scen)
        self.x = x
        self.y = y
        self.scen = scen.astype(np.int64)

    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, i):
        return (torch.from_numpy(self.x[i]),
                torch.from_numpy(self.y[i]),
                torch.tensor(self.scen[i], dtype=torch.long))


class _StratifiedBatchSampler(torch.utils.data.BatchSampler):
    """Yields batches with a balanced scenario mix (FOIL needs all
    environments in every batch — the variance term is otherwise estimated
    from one scenario and the penalty degenerates to noise).

    Round-robin over per-scenario SHUFFLED index lists: with S scenarios and
    batch size B, every batch carries floor(B/S) (±1) samples per scenario.
    Re-shuffles each epoch (seed + epoch), so shuffle=True semantics are
    preserved; pass NO batch_size/shuffle to the DataLoader — only this
    batch_sampler.

    CONTRACT (matters): the constructor follows the canonical BatchSampler
    signature `(sampler, batch_size, drop_last)` — Lightning refuses to
    inject its distributed sampler wrapper into a custom batch sampler that
    doesn't match that contract, and re-instantiates it with EXACTLY those
    three arguments (user-built DataLoaders don't carry Lightning's captured
    init args). So the scenario ids are NOT constructor state: they are
    resolved at iteration time from the wrapped sampler's dataset
    (`data_source.scen`, set by _StratifiedDataset) or directly
    (`sampler.scenario_ids`). The wrapped sampler is otherwise unused: this
    sampler builds its own scenario-interleaved order each epoch."""

    def __init__(self, sampler, batch_size: int, drop_last: bool = False,
                 seed: int = 42):
        super().__init__(sampler, batch_size, drop_last)
        self.seed = int(seed)
        self._epoch = 0

    @property
    def scen(self) -> np.ndarray:
        """Per-sample scenario ids, resolved from the wrapped sampler."""
        s = self.sampler
        scen = getattr(s, "scenario_ids", None)
        if scen is None:
            scen = getattr(getattr(s, "data_source", None), "scen", None)
        if scen is None:
            raise ValueError(
                "_StratifiedBatchSampler needs a sampler whose data_source "
                "exposes `.scen` (use _StratifiedDataset) or one exposing "
                "`.scenario_ids` directly")
        return np.asarray(scen)

    def __iter__(self):
        scen = self.scen
        groups = [np.where(scen == e)[0] for e in np.unique(scen)]
        if len(groups) < 2:
            raise ValueError(
                f"scenario-stratified training needs >= 2 scenarios, got {len(groups)}")
        rng = np.random.default_rng(self.seed + self._epoch)
        self._epoch += 1
        # Fresh shuffled copy of each scenario's index list, then round-robin:
        # a flat interleaved order sliced into balanced batches (all full
        # except possibly the last).
        pools = [list(rng.permutation(g)) for g in groups]
        order = []
        while any(pools):
            for p in pools:
                if p:
                    order.append(p.pop())
        batches = [order[i:i + self.batch_size]
                   for i in range(0, len(order), self.batch_size)]
        if self.drop_last and len(batches[-1]) < self.batch_size:
            batches = batches[:-1]
        for b in batches:
            yield np.asarray(b)


class UNetInvariantEmulator(UNetEmulator):
    """UNetEmulator whose fit() threads per-sample scenario ids into the
    batches and trains with the stratified sampler. predict()/save()/the
    shared evaluate() tail are inherited unchanged (the module has no extra
    parameters, so checkpoints stay load-compatible with UNetModule)."""

    def __init__(self, model_params):
        self.model_params = dict(model_params)
        self.model = UNetInvariantModule(**self.model_params)
        self.feature_vars = None
        self.target_vars = None

    def fit(self, X_train, y_train, trainer_params=None, **kwargs):
        # Lite-scale experiment: the invariant machinery is written against
        # the in-memory arrays path (the fp16 cache path has no scenario
        # MultiIndex to read; port it before trying full-res).
        if isinstance(X_train, (str, Path)):
            raise NotImplementedError(
                "UNetInvariantEmulator.fit from a cache dir is not implemented; "
                "pass the preprocessed lite datasets.")
        self.feature_vars = list(X_train.data_vars)
        self.target_vars = list(y_train.data_vars)

        tp = dict(trainer_params or {})

        # Same optional branches as the parent fit() (module must be rebuilt
        # so the extra tensors are registered before fit) — with the
        # invariant module class.
        if tp.get("metric_weights"):
            from .. import metrics_weighting

            w = metrics_weighting.compute_metric_weights_for_fit(
                y_train, self.target_vars)
            model_path = Path(tp.get("model_path", "results/models/unet_invariant"))
            model_path.mkdir(parents=True, exist_ok=True)
            np.save(model_path / "metric_weights.npy", w)
            self.model_params = dict(self.model_params, cell_weights=w)
            self.model = UNetInvariantModule(**self.model_params)

        if self.model_params.get("forcing_head") or self.model_params.get("scalar_head"):
            const = [i for i, v in enumerate(self.feature_vars)
                     if X_train[v].ndim == 2]
            logger.info("scalar conditioning: channels %s",
                        [self.feature_vars[i] for i in const])
            self.model_params = dict(self.model_params, scalar_channels=const)
            self.model = UNetInvariantModule(**self.model_params)

        # Split conventions identical to UNetEmulator.fit (2015-2080 train /
        # 2081-2100 val; fraction-based smoke split).
        X_tr = X_train.sel(time=slice("2015-01-01", "2080-12-31"))
        y_tr = y_train.sel(time=slice("2015-01-01", "2080-12-31"))
        X_val = X_train.sel(time=slice("2081-01-01", "2100-12-31"))
        y_val = y_train.sel(time=slice("2081-01-01", "2100-12-31"))

        max_days = int(tp.get("max_days", 0) or 0)
        if max_days > 0:
            n = int(X_train.sizes["time"])
            cut = max(1, int(n * 0.8))
            logger.info("smoke split: %d days total, train %d / val %d (max_days=%d)",
                        n, cut, n - cut, max_days)
            X_tr = X_train.isel(time=slice(0, cut))
            y_tr = y_train.isel(time=slice(0, cut))
            X_val = X_train.isel(time=slice(cut, None))
            y_val = y_train.isel(time=slice(cut, None))
            X_tr = X_tr.isel(time=slice(0, max_days))
            y_tr = y_tr.isel(time=slice(0, max_days))
            X_val = X_val.isel(time=slice(0, max(1, max_days // 4)))
            y_val = y_val.isel(time=slice(0, max(1, max_days // 4)))

        def to_numpy_with_scen(ds):
            """(sample, feature, lat, lon) fp32 array + per-sample scenario ids.

            The scenario tag comes from the stacked MultiIndex — never from
            sample position (the stack order is an xarray implementation
            detail we choose not to rely on). Works for X (22 forcings) and
            y (7 targets) alike: the data_vars are the feature dim."""
            stacked = ds.stack(sample=("forcing_scenario", "time"))
            scen_names = np.asarray([
                str(s) for s in
                stacked.indexes["sample"].get_level_values("forcing_scenario")])
            codes = {name: i for i, name in enumerate(sorted(set(scen_names)))}
            scen = np.asarray([codes[s] for s in scen_names], dtype=np.int64)
            arr = (stacked.to_array(dim="feature")
                   .transpose("feature", "sample", "lat", "lon")
                   .values.astype(np.float32))
            return arr.transpose(1, 0, 2, 3), scen

        logger.info("Loading FOIL-lite U-Net training arrays into memory ...")
        x_tr, scen_tr = to_numpy_with_scen(X_tr)
        y_tr, scen_y_tr = to_numpy_with_scen(y_tr)
        x_val, scen_val = to_numpy_with_scen(X_val)
        y_val, scen_y_val = to_numpy_with_scen(y_val)
        logger.info("train %s, val %s | scenarios per split: train %s, val %s",
                    x_tr.shape, x_val.shape,
                    np.bincount(scen_tr).tolist(), np.bincount(scen_val).tolist())

        # Sanity: the x and y sample axes must carry the SAME scenario
        # sequence (both stacked scenario-major from time-aligned datasets).
        if not np.array_equal(scen_tr, scen_y_tr):
            raise RuntimeError("x/y scenario tag mismatch — datasets drifted")

        train_ds = _StratifiedDataset(x_tr, y_tr, scen_tr)
        val_ds = _StratifiedDataset(x_val, y_val, scen_val)
        batch_size = int(tp.get("batch_size", 64))
        train_dl = DataLoader(
            train_ds,
            batch_sampler=_StratifiedBatchSampler(
                torch.utils.data.SequentialSampler(train_ds),
                batch_size, seed=42),
            num_workers=int(tp.get("num_workers", 0)))
        # Custom batch sampler: opt out of Lightning's distributed sampler
        # injection (single-device run — nothing to distribute, semantics
        # unchanged). With injection enabled the CombinedLoader machinery
        # around the re-instantiated sampler hit
        # "RuntimeError: Please call `iter(combined_loader)` first." on the
        # cluster GPU run. If a future error persists here, rerun with
        # HYDRA_FULL_ERROR=1 for the full traceback.
        tp.setdefault("use_distributed_sampler", False)
        val_dl = DataLoader(val_ds, batch_size=batch_size,
                            shuffle=False,
                            num_workers=int(tp.get("num_workers", 0)))

        self._train(train_dl, val_dl, tp)

    def _train(self, train_dl, val_dl, tp):
        """Same shared trainer plumbing; checkpoints must reload as the
        SUBCLASS (lambda_invariance / irn_loss live in its hparams)."""
        self.model = run_trainer(
            self.model,
            lambda ckpt: UNetInvariantModule.load_from_checkpoint(ckpt),
            train_dl, val_dl, tp)

    def load(self, path):
        import torch

        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if "model_params" in ckpt:
            self.model_params = ckpt["model_params"]
            self.model = UNetInvariantModule(**self.model_params)
            self.model.load_state_dict(ckpt["model_state"])
            self.feature_vars = ckpt["feature_vars"]
            self.target_vars = ckpt["target_vars"]
        else:
            logger.warning("%s has no 'model_params' — treating it as a bare "
                           "state_dict (feature/target vars stay as set)", path)
            self.model.load_state_dict(ckpt)

    @classmethod
    def from_checkpoint(cls, ckpt_path, *, feature_vars, target_vars=None):
        from .unet import TARGET_VARIABLE_ORDER

        module = UNetInvariantModule.load_from_checkpoint(str(ckpt_path))
        em = cls(dict(module.hparams))
        em.model = module
        em.feature_vars = list(feature_vars)
        em.target_vars = list(target_vars or TARGET_VARIABLE_ORDER)
        return em
