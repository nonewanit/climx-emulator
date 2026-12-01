"""FOIL-lite U-Net runner: scenario-invariant risk penalty (Phase: papers).

Same shape as runners/unet.py: construct -> fit -> shared tail. The model
lives in models/unet_invariant.py (FOIL, arXiv:2406.09130, adapted to the
three training scenarios as environments). The shared evaluate() tail —
reversal, indices, holdout scoring, submission — works unchanged.

Comparison targets (results/scores.md): unet lite -0.4289 (same backbone,
ERM) and lps -0.4409 local / -0.5424 LB (linear pattern scaling). Adoption
gate: local nNSE >= +0.01 over the unet baseline.
"""

import logging
from pathlib import Path

from .. import monitoring, paths
from ..models.unet_invariant import UNetInvariantEmulator
from . import base

logger = logging.getLogger(__name__)


def run(cfg, dataset, X_train, y_train, metadata, X_test) -> dict:
    base.set_seed(cfg.experiment.seed)

    model_params = dict(cfg.experiment.model.model_params)
    emulator = UNetInvariantEmulator(model_params)

    trainer_params = dict(cfg.experiment.trainer)
    model_dir = Path(cfg.experiment.get("model_dir")
                     or str(paths.MODELS_DIR / "unet_invariant"))
    if not model_dir.is_absolute():
        # Hydra chdirs into the per-run dir; anchor relative overrides to the
        # repo root (see runners/worldmodel.py).
        model_dir = paths.PROJECT_ROOT / model_dir
    trainer_params["model_path"] = str(model_dir)

    wandb_logger = monitoring.build_logger(getattr(cfg.experiment, "logger", None))
    if wandb_logger is not None:
        trainer_params["logger"] = wandb_logger

    emulator.fit(X_train, y_train, trainer_params=trainer_params)
    emulator.save(model_dir / "unet_invariant.ckpt")

    record = bool(cfg.experiment.get("record", True))
    result = base.run_experiment(emulator, "unet_invariant", dataset, X_train,
                                 y_train, metadata, X_test, record=record)

    monitoring.log_scalar(wandb_logger, "local_nNSE", result["local_nNSE"])
    monitoring.finish(wandb_logger)
    return result
